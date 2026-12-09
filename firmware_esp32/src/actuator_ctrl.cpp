/**
 * @file actuator_ctrl.cpp
 * @brief Control seguro de electrovalvula/bomba con watchdog anti-inundacion,
 *        histeresis, modo manual temporizado, parada de emergencia y aforo de litros.
 */

#include "config.h"
#include "system_types.h"
#include <cstring>

namespace ActuatorCtrl {

namespace {
ActuatorStatus g_status{};
uint32_t g_open_start_ms = 0;
uint32_t g_last_tick_ms  = 0;

void writeRelayPin(bool open) {
    bool level = RELAY_ACTIVE_HIGH ? open : !open;
    digitalWrite(PIN_VALVE_RELAY, level ? HIGH : LOW);
    digitalWrite(PIN_LED_STATUS, open ? HIGH : LOW);
}
} // namespace

void begin() {
    pinMode(PIN_VALVE_RELAY, OUTPUT);
    pinMode(PIN_LED_STATUS, OUTPUT);
    writeRelayPin(false);

    memset(&g_status, 0, sizeof(g_status));
    snprintf(g_status.reason, sizeof(g_status.reason), "%s", "INIT_SAFE_CLOSED");
    Serial.println("[ACTUATOR] Electrovalvula inicializada en estado CERRADO seguro.");
}

void restoreTotalLiters(float liters, uint32_t last_epoch) {
    g_status.total_liters_applied = liters;
    g_status.last_irrigation_epoch = last_epoch;
}

void startIrrigation(uint32_t duration_sec, const char* reason, const AgronomicConfig& cfg, uint32_t now_epoch) {
    if (g_status.emergency_stopped) {
        Serial.println("[ACTUATOR] Bloqueado por PARADA DE EMERGENCIA.");
        return;
    }

    // Watchdog anti-inundacion: limitar duracion al maximo configurado
    uint32_t clamped_sec = duration_sec;
    if (clamped_sec == 0) return;
    if (clamped_sec > cfg.max_irrigation_sec) {
        clamped_sec = cfg.max_irrigation_sec;
        Serial.printf("[ACTUATOR] Watchdog acoto duracion a %lu s.\n",
                      static_cast<unsigned long>(clamped_sec));
    }

    g_status.valve_open = true;
    g_status.active_duration_sec = 0;
    g_status.target_duration_sec = clamped_sec;
    g_status.session_liters = 0.0f;
    g_status.last_irrigation_epoch = now_epoch;
    strncpy(g_status.reason, reason, sizeof(g_status.reason) - 1);
    g_status.reason[sizeof(g_status.reason) - 1] = '\0';

    g_open_start_ms = millis();
    g_last_tick_ms = g_open_start_ms;
    writeRelayPin(true);

    Serial.printf("[ACTUATOR] Valvula ABIERTA (%lu s) - Motivo: %s\n",
                  static_cast<unsigned long>(clamped_sec), g_status.reason);
}

void stopIrrigation(const char* reason, uint32_t now_epoch) {
    if (!g_status.valve_open) return;

    writeRelayPin(false);
    g_status.valve_open = false;

    float applied = g_status.session_liters;
    g_status.total_liters_applied += applied;

    StorageRTC::appendAuditLog(now_epoch, "IRRIGATION_END", reason, applied);
    StorageRTC::saveRuntimeState(g_status.total_liters_applied, g_status.last_irrigation_epoch, false);

    Serial.printf("[ACTUATOR] Valvula CERRADA (%s) - Volumen aplicado: %.2f L\n", reason, applied);
    g_status.active_duration_sec = 0;
    g_status.target_duration_sec = 0;
    g_status.session_liters = 0.0f;
    snprintf(g_status.reason, sizeof(g_status.reason), "%s", reason);
}

void triggerEmergencyStop(uint32_t now_epoch) {
    g_status.emergency_stopped = true;
    writeRelayPin(false);
    if (g_status.valve_open) {
        stopIrrigation("EMERGENCY_STOP", now_epoch);
    }
    StorageRTC::appendAuditLog(now_epoch, "EMERGENCY_STOP", "Parada de emergencia activada", 0.0f);
    Serial.println("[ACTUATOR] !!! PARADA DE EMERGENCIA ACTIVADA !!!");
}

void clearEmergencyStop() {
    g_status.emergency_stopped = false;
    strncpy(g_status.reason, "EMERGENCY_CLEARED", sizeof(g_status.reason) - 1);
    Serial.println("[ACTUATOR] Parada de emergencia liberada.");
}

void update(const AgronomicConfig& cfg, uint32_t now_epoch) {
    if (!g_status.valve_open) return;

    uint32_t now_ms = millis();
    uint32_t elapsed_sec = (now_ms - g_open_start_ms) / 1000UL;
    uint32_t dt_ms = now_ms - g_last_tick_ms;
    g_last_tick_ms = now_ms;

    g_status.active_duration_sec = elapsed_sec;
    g_status.session_liters += (cfg.drip_flow_l_min / 60000.0f) * static_cast<float>(dt_ms);

    // Watchdog de tiempo maximo de riego (anti-inundacion)
    if (elapsed_sec >= g_status.target_duration_sec || elapsed_sec >= cfg.max_irrigation_sec) {
        stopIrrigation("TARGET_OR_WATCHDOG_REACHED", now_epoch);
    }
}

ActuatorStatus getStatus() {
    return g_status;
}

} // namespace ActuatorCtrl
