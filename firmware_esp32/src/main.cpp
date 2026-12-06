/**
 * @file main.cpp
 * @brief Maquina de Estados Finitos (FSM) y bucle de tiempo real del controlador
 *        predictivo de riego TinyML en ESP32 (100 % local / offline-first).
 *
 * Comandos Serial disponibles en SIMULATION_MODE:
 *   STATUS     -> Imprime telemetria y prediccion TinyML actual
 *   FAULT_SOIL -> Inyecta desconexion de sensor de suelo (activa FAIL_SAFE)
 *   CLEAR_FLT  -> Limpia fallo simulado de sensores
 *   MANUAL     -> Dispara pulso manual de 30 s
 *   ESTOP      -> Activa parada de emergencia
 *   RESET_ESTOP-> Libera parada de emergencia
 */

#include "config.h"
#include "system_types.h"
#include <Arduino.h>

static AgronomicConfig  g_config{};
static SensorReading    g_last_reading{};
static TinyMLPrediction g_last_pred{};
static SystemFSMState   g_fsm_state = SystemFSMState::BOOT_RECOVERY;

static uint32_t g_last_sample_ms = 0;
static uint32_t g_last_tick_ms   = 0;

static void handleSerialCommands() {
    if (!Serial.available()) return;
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toUpperCase();

    uint32_t now = StorageRTC::getEpochNow();
    if (cmd == "FAULT_SOIL") {
        SensorManager::injectFault(true, false);
        Serial.println("[SIM] Fallo de sensor de suelo INYECTADO.");
    } else if (cmd == "CLEAR_FLT") {
        SensorManager::injectFault(false, false);
        Serial.println("[SIM] Fallos de sensores LIMPIADOS.");
    } else if (cmd == "MANUAL") {
        ActuatorCtrl::startIrrigation(30, "SERIAL_MANUAL", g_config, now);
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
}

static void evaluatePredictivePolicy(uint32_t now_epoch) {
    if (g_config.mode != OperatingMode::AUTO_TINYML) return;

    ActuatorStatus act = ActuatorCtrl::getStatus();
    if (act.valve_open || act.emergency_stopped) return;

    // Respetar tiempo minimo de espera (cooldown) para evitar sobre-riego
    uint32_t elapsed_since_irr_min = (act.last_irrigation_epoch > 0 && now_epoch > act.last_irrigation_epoch)
        ? (now_epoch - act.last_irrigation_epoch) / 60UL
        : 999UL;
    if (elapsed_since_irr_min < COOLDOWN_MIN) return;

    // Histeresis de seguridad: no regar si la humedad actual supera opt_min + histeresis
    if (g_last_reading.soil_moisture_pct > (g_config.soil_opt_min + g_config.hysteresis_pct)) {
        return;
    }

    if (g_last_pred.decision == IrrigationClass::DEEP_IRRIGATION ||
        g_last_pred.predicted_soil_60m < g_config.soil_critical + 2.0f) {
        ActuatorCtrl::startIrrigation(DEEP_PULSE_S, "TINYML_DEEP", g_config, now_epoch);
        g_fsm_state = SystemFSMState::IRRIGATING;
    } else if (g_last_pred.decision == IrrigationClass::PREVENTIVE_SHORT &&
               g_last_pred.predicted_soil_60m < g_config.soil_opt_min) {
        ActuatorCtrl::startIrrigation(SHORT_PULSE_S, "TINYML_PREVENTIVE", g_config, now_epoch);
        g_fsm_state = SystemFSMState::IRRIGATING;
    }
}

void setup() {
    Serial.begin(115200);
    delay(300);
    Serial.println("\n============================================================");
    Serial.println("  SISTEMA PREDICTIVO DE RIEGO TINYML - INVERNADERO CARACAS  ");
    Serial.println("  Cultivo: Cilantro (Coriandrum sativum) | 100% Edge Local  ");
    Serial.println("============================================================");

    g_fsm_state = SystemFSMState::BOOT_RECOVERY;

    // 1. Inicializar actuadores en estado seguro cerrado antes que nada
    ActuatorCtrl::begin();

    // 2. Recuperar configuracion agronomica y estado acumulado desde NVS/LittleFS
    StorageRTC::begin();
    StorageRTC::loadConfig(g_config);
    float saved_liters = 0.0f;
    uint32_t saved_last_epoch = 0;
    StorageRTC::loadRuntimeState(saved_liters, saved_last_epoch);
    ActuatorCtrl::restoreTotalLiters(saved_liters, saved_last_epoch);

    // 3. Inicializar sensores y motor TinyML INT8
    SensorManager::begin();
    if (!TinyMLEngine::begin()) {
        Serial.println("[MAIN] Fallo critico al iniciar TinyML -> Activando FAIL_SAFE.");
        g_fsm_state = SystemFSMState::FAIL_SAFE;
    } else {
        g_fsm_state = SystemFSMState::IDLE_MONITORING;
    }

    // 4. Iniciar API REST local en Wi-Fi Access Point offline
    LocalAPI::begin(&g_config, &g_last_reading, &g_last_pred, &g_fsm_state);

    StorageRTC::appendAuditLog(StorageRTC::getEpochNow(), "SYSTEM_BOOT", "Sistema listo en modo local", 0.0f);
}

void loop() {
    handleSerialCommands();

    uint32_t now_ms = millis();
    uint32_t now_epoch = StorageRTC::getEpochNow();

    // 1. Ciclo rapido de control y watchdog de actuador (cada 500 ms)
    if (now_ms - g_last_tick_ms >= CONTROL_TICK_MS) {
        g_last_tick_ms = now_ms;
        ActuatorCtrl::update(g_config, now_epoch);

        ActuatorStatus act = ActuatorCtrl::getStatus();
        if (act.emergency_stopped) {
            g_fsm_state = SystemFSMState::EMERGENCY_STOP;
        } else if (act.valve_open) {
            g_fsm_state = SystemFSMState::IRRIGATING;
        } else if (g_fsm_state == SystemFSMState::IRRIGATING) {
            g_fsm_state = SystemFSMState::IDLE_MONITORING;
        }
    }

    // 2. Ciclo de muestreo sincronizado e inferencia TinyML
    if (now_ms - g_last_sample_ms >= SAMPLE_INTERVAL_MS) {
        g_last_sample_ms = now_ms;

        g_last_reading = SensorManager::readSynchronized(g_config, now_epoch);

        // Verificar integridad de sensores (Fail-Safe obligatorio)
        if (!g_last_reading.valid) {
            if (SensorManager::consecutiveFaultCount() >= MAX_CONSECUTIVE_FAULTS) {
                ActuatorCtrl::stopIrrigation("SENSOR_FAIL_SAFE", now_epoch);
                g_fsm_state = SystemFSMState::FAIL_SAFE;
                StorageRTC::appendAuditLog(now_epoch, "SENSOR_FAULT", "Modo seguro activado por fallo de sensor", 0.0f);
                Serial.println("[MAIN] FAIL_SAFE activo: valvula cerrada por fallo sostenido de sensores.");
            }
            return;
        }

        // Si venia de FAIL_SAFE y los sensores se recuperaron, retornar a monitoreo
        if (g_fsm_state == SystemFSMState::FAIL_SAFE && !ActuatorCtrl::getStatus().emergency_stopped) {
            g_fsm_state = SystemFSMState::IDLE_MONITORING;
            StorageRTC::appendAuditLog(now_epoch, "SENSOR_RECOVERED", "Sensores estables; saliendo de FAIL_SAFE", 0.0f);
        }

        ActuatorStatus act = ActuatorCtrl::getStatus();
        float mins_since = (act.last_irrigation_epoch > 0 && now_epoch > act.last_irrigation_epoch)
            ? static_cast<float>(now_epoch - act.last_irrigation_epoch) / 60.0f
            : 180.0f;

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
    }
}
