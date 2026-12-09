/**
 * @file main.cpp
 * @brief Maquina de Estados Finitos (FSM), Hardware Watchdog (`esp_task_wdt`),
 *        sincronizacion Mutex FreeRTOS, dosis hidraulica volumetrica adaptativa
 *        por area/profundidad, adaptacion multi-cultivo y pausa antifungica nocturna.
 */

#include "config.h"
#include "system_types.h"
#include <Arduino.h>
#include <esp_task_wdt.h>
#include <cmath>

static AgronomicConfig   g_config{};
static SensorReading     g_last_reading{};
static TinyMLPrediction  g_last_pred{};
static SystemFSMState    g_fsm_state = SystemFSMState::BOOT_RECOVERY;
static SemaphoreHandle_t g_state_mutex = nullptr;

static uint32_t g_last_sample_ms = 0;
static uint32_t g_last_tick_ms   = 0;

static uint32_t computeOptimalPulseSec(bool deep_pulse) {
    float area = fmaxf(0.2f, g_config.bed_area_m2);
    float depth = fmaxf(5.0f, g_config.root_depth_cm);
    float flow = fmaxf(0.2f, g_config.drip_flow_l_min);

    float wetted_vol_l = WETTED_STRIP_FRAC * 10.0f * area * depth;
    float pct_per_liter = (100.0f * DRIP_EFFICIENCY) / wetted_vol_l;

    float target_pct = deep_pulse
        ? fminf(g_config.soil_opt_max - 3.0f, g_config.soil_opt_min + 0.55f * (g_config.soil_opt_max - g_config.soil_opt_min))
        : fminf(g_config.soil_opt_max - 5.0f, g_config.soil_opt_min + 0.30f * (g_config.soil_opt_max - g_config.soil_opt_min));

    float baseline = fminf(g_last_reading.soil_moisture_pct, g_last_pred.predicted_soil_60m);
    float deficit = fmaxf(deep_pulse ? 7.5f : 3.5f, target_pct - baseline);
    deficit = fminf(deficit, fmaxf(2.0f, FIELD_CAPACITY_PCT - g_last_reading.soil_moisture_pct));

    float liters_req = deficit / fmaxf(0.05f, pct_per_liter);
    uint32_t sec = static_cast<uint32_t>(lroundf((liters_req / flow) * 60.0f));
    if (sec < 15UL) sec = 15UL;
    if (sec > g_config.max_irrigation_sec) sec = g_config.max_irrigation_sec;
    return sec;
}

static void handleSerialCommands() {
    if (!Serial.available()) return;
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toUpperCase();

    if (g_state_mutex) xSemaphoreTake(g_state_mutex, portMAX_DELAY);
    uint32_t now = StorageRTC::getEpochNow();

    if (cmd == "FAULT_SOIL") {
        SensorManager::injectFault(true, false);
        Serial.println("[SIM] Fallo de sensor de suelo INYECTADO.");
    } else if (cmd == "CLEAR_FLT") {
        SensorManager::injectFault(false, false);
        Serial.println("[SIM] Fallos de sensores LIMPIADOS.");
    } else if (cmd == "MANUAL") {
        if (g_config.mode != OperatingMode::MAINTENANCE) {
            ActuatorCtrl::startIrrigation(30, "SERIAL_MANUAL", g_config, now);
        } else {
            Serial.println("[SIM] Bloqueado: sistema en MODO MANTENIMIENTO.");
        }
    } else if (cmd == "ESTOP") {
        ActuatorCtrl::triggerEmergencyStop(now);
        g_fsm_state = SystemFSMState::EMERGENCY_STOP;
    } else if (cmd == "RESET_ESTOP") {
        ActuatorCtrl::clearEmergencyStop();
        g_fsm_state = SystemFSMState::IDLE_MONITORING;
    } else if (cmd == "STATUS") {
        ActuatorStatus act = ActuatorCtrl::getStatus();
        Serial.printf(
            "[STATUS] FSM=%u | Suelo=%.1f%% | Pred+60m=%.1f%% | Dec=%u | Lat=%luus | Valvula=%s | L=%.2f\n",
            static_cast<unsigned>(g_fsm_state),
            g_last_reading.soil_moisture_pct,
            g_last_pred.predicted_soil_60m,
            static_cast<unsigned>(g_last_pred.decision),
            static_cast<unsigned long>(g_last_pred.latency_us),
            act.valve_open ? "ABIERTA" : "CERRADA",
            act.total_liters_applied
        );
    }
    if (g_state_mutex) xSemaphoreGive(g_state_mutex);
}

static void evaluatePredictivePolicy(uint32_t now_epoch) {
    if (g_config.mode != OperatingMode::AUTO_TINYML) return;

    ActuatorStatus act = ActuatorCtrl::getStatus();
    if (act.valve_open || act.emergency_stopped) return;

    uint32_t elapsed_since_irr_min = (act.last_irrigation_epoch > 0 && now_epoch > act.last_irrigation_epoch)
        ? (now_epoch - act.last_irrigation_epoch) / 60UL
        : 999UL;
    if (elapsed_since_irr_min < COOLDOWN_MIN) return;

    // Adaptacion multi-cultivo real basada en umbrales NVS + pronostico fisico +60m
    bool is_default_cilantro = (fabsf(g_config.soil_opt_min - 55.0f) <= 1.5f) &&
                               (fabsf(g_config.soil_critical - 42.0f) <= 1.5f);

    bool need_deep = (g_last_reading.soil_moisture_pct < g_config.soil_critical) ||
                     (g_last_pred.predicted_soil_60m < (g_config.soil_critical + 2.0f)) ||
                     (is_default_cilantro && g_last_pred.decision == IrrigationClass::DEEP_IRRIGATION);

    bool need_prev = !need_deep && (
                     (g_last_pred.predicted_soil_60m < g_config.soil_opt_min) ||
                     (is_default_cilantro && g_last_pred.decision == IrrigationClass::PREVENTIVE_SHORT &&
                      g_last_pred.predicted_soil_60m < (g_config.soil_opt_min + 1.0f)));

    if (need_deep) {
        uint32_t sec = computeOptimalPulseSec(true);
        ActuatorCtrl::startIrrigation(sec, "TINYML_DEEP", g_config, now_epoch);
        g_fsm_state = SystemFSMState::IRRIGATING;
        return;
    }

    if (need_prev) {
        // Histeresis superior
        if (g_last_reading.soil_moisture_pct > (g_config.soil_opt_min + g_config.hysteresis_pct)) {
            return;
        }
        // Proteccion fitosanitaria nocturna contra Pythium/Fusarium
        if (g_last_reading.evapotranspiration_idx < NIGHT_ET_FUNGAL_LIMIT &&
            g_last_reading.soil_moisture_pct >= (g_config.soil_critical + 7.0f)) {
            Serial.println("[AGRO] Pausa nocturna antifungica: baja ET y humedad segura.");
            return;
        }
        uint32_t sec = computeOptimalPulseSec(false);
        ActuatorCtrl::startIrrigation(sec, "TINYML_PREVENTIVE", g_config, now_epoch);
        g_fsm_state = SystemFSMState::IRRIGATING;
    }
}

void setup() {
    Serial.begin(115200);
    delay(300);
    Serial.println("\n============================================================");
    Serial.println("  SISTEMA PREDICTIVO DE RIEGO TINYML v2 - INVERNADERO CCS   ");
    Serial.println("  100% Edge Local | Dosis Adaptativa | Blindaje Industrial  ");
    Serial.println("============================================================");

    g_state_mutex = xSemaphoreCreateMutex();
    g_fsm_state = SystemFSMState::BOOT_RECOVERY;

    // 1. Actuadores cerrados en el primer milisegundo de arranque
    ActuatorCtrl::begin();

    // 2. Hardware Watchdog Timer (si el MCU se bloquea, reinicia a valvula CERRADA)
    esp_task_wdt_init(HW_WDT_TIMEOUT_S, true);
    esp_task_wdt_add(nullptr);

    // 3. Restaurar configuracion NVS y estado acumulado
    StorageRTC::begin();
    StorageRTC::loadConfig(g_config);
    float saved_liters = 0.0f;
    uint32_t saved_last_epoch = 0;
    StorageRTC::loadRuntimeState(saved_liters, saved_last_epoch);
    ActuatorCtrl::restoreTotalLiters(saved_liters, saved_last_epoch);

    // 4. Inicializar sensores y motor TinyML INT8
    SensorManager::begin();
    if (!TinyMLEngine::begin()) {
        Serial.println("[MAIN] Fallo critico TinyML -> Activando FAIL_SAFE.");
        g_fsm_state = SystemFSMState::FAIL_SAFE;
    } else {
        g_fsm_state = SystemFSMState::IDLE_MONITORING;
    }

    // 5. Servidor REST local blindado
    LocalAPI::begin(&g_config, &g_last_reading, &g_last_pred, &g_fsm_state, g_state_mutex);
    StorageRTC::appendAuditLog(StorageRTC::getEpochNow(), "SYSTEM_BOOT", "Sistema v2 listo en modo local", 0.0f);
}

void loop() {
    esp_task_wdt_reset();
    handleSerialCommands();

    uint32_t now_ms = millis();
    uint32_t now_epoch = StorageRTC::getEpochNow();

    if (now_ms - g_last_tick_ms >= CONTROL_TICK_MS) {
        g_last_tick_ms = now_ms;
        if (g_state_mutex) xSemaphoreTake(g_state_mutex, portMAX_DELAY);

        ActuatorCtrl::update(g_config, now_epoch);
        ActuatorStatus act = ActuatorCtrl::getStatus();
        if (act.emergency_stopped) {
            g_fsm_state = SystemFSMState::EMERGENCY_STOP;
        } else if (act.valve_open) {
            g_fsm_state = SystemFSMState::IRRIGATING;
        } else if (g_fsm_state == SystemFSMState::IRRIGATING) {
            g_fsm_state = SystemFSMState::IDLE_MONITORING;
        }

        if (g_state_mutex) xSemaphoreGive(g_state_mutex);
    }

    if (now_ms - g_last_sample_ms >= SAMPLE_INTERVAL_MS) {
        g_last_sample_ms = now_ms;
        if (g_state_mutex) xSemaphoreTake(g_state_mutex, portMAX_DELAY);

        ActuatorStatus act_pre = ActuatorCtrl::getStatus();
        float mins_since = (act_pre.last_irrigation_epoch > 0 && now_epoch > act_pre.last_irrigation_epoch)
            ? static_cast<float>(now_epoch - act_pre.last_irrigation_epoch) / 60.0f
            : 180.0f;

        g_last_reading = SensorManager::readSynchronized(g_config, now_epoch, mins_since <= 15.0f);

        if (!g_last_reading.valid) {
            if (SensorManager::consecutiveFaultCount() >= MAX_CONSECUTIVE_FAULTS) {
                ActuatorCtrl::stopIrrigation("SENSOR_FAIL_SAFE", now_epoch);
                g_fsm_state = SystemFSMState::FAIL_SAFE;
                StorageRTC::appendAuditLog(now_epoch, "SENSOR_FAULT", "Modo seguro activado por fallo de sensor", 0.0f);
                Serial.println("[MAIN] FAIL_SAFE activo: valvula cerrada por fallo sostenido de sensores.");
            }
            if (g_state_mutex) xSemaphoreGive(g_state_mutex);
            return;
        }

        if (g_fsm_state == SystemFSMState::FAIL_SAFE && !ActuatorCtrl::getStatus().emergency_stopped) {
            g_fsm_state = SystemFSMState::IDLE_MONITORING;
            StorageRTC::appendAuditLog(now_epoch, "SENSOR_RECOVERED", "Sensores estables; saliendo de FAIL_SAFE", 0.0f);
        }

        StorageRTC::appendTelemetryRow(g_last_reading, mins_since);

        if (TinyMLEngine::pushReading(g_last_reading, mins_since)) {
            g_fsm_state = SystemFSMState::TINYML_INFER;
            g_last_pred = TinyMLEngine::runInference();
            if (g_last_pred.valid) {
                Serial.printf(
                    "[TINYML] Suelo=%.1f%% | T=%.1fC | HR=%.1f%% -> Pred+60m=%.1f%% | Clase=%u | Lat=%lu us\n",
                    g_last_reading.soil_moisture_pct,
                    g_last_reading.air_temp_c,
                    g_last_reading.air_humidity_pct,
                    g_last_pred.predicted_soil_60m,
                    static_cast<unsigned>(g_last_pred.decision),
                    static_cast<unsigned long>(g_last_pred.latency_us)
                );
                evaluatePredictivePolicy(now_epoch);
            }
            if (!ActuatorCtrl::getStatus().valve_open && !ActuatorCtrl::getStatus().emergency_stopped) {
                g_fsm_state = SystemFSMState::IDLE_MONITORING;
            }
        }

        if (g_state_mutex) xSemaphoreGive(g_state_mutex);
    }
}
