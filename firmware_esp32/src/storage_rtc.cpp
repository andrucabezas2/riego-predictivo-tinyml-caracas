/**
 * @file storage_rtc.cpp
 * @brief Persistencia no volatil en NVS (Preferences) y LittleFS para recuperacion
 *        inmediata tras cortes electricos, bitacora CSV auditada y reloj DS3231 RTC.
 */

#include "config.h"
#include "system_types.h"
#include <Preferences.h>
#include <LittleFS.h>
#include <Wire.h>
#include <cstring>

#if !SIMULATION_MODE
#include <RTClib.h>
static RTC_DS3231 g_rtc;
#endif

namespace StorageRTC {

namespace {
Preferences g_prefs;
bool g_fs_ok  = false;
bool g_rtc_ok = false;
uint32_t g_fallback_boot_epoch = 1735689600UL; // 2025-01-01 00:00:00 UTC

constexpr char AUDIT_LOG_PATH[] = "/audit_log.csv";
} // namespace

void begin() {
    g_fs_ok = LittleFS.begin(true);
    if (!g_fs_ok) {
        Serial.println("[STORAGE] ADVERTENCIA: Fallo al montar LittleFS.");
    } else if (!LittleFS.exists(AUDIT_LOG_PATH)) {
        File f = LittleFS.open(AUDIT_LOG_PATH, FILE_WRITE);
        if (f) {
            f.println("epoch_utc,event_type,detail,liters");
            f.close();
        }
    }

#if !SIMULATION_MODE
    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
    g_rtc_ok = g_rtc.begin();
    if (g_rtc_ok && g_rtc.lostPower()) {
        Serial.println("[RTC] DS3231 perdio bateria, ajustando a fecha de compilacion.");
        g_rtc.adjust(DateTime(F(__DATE__), F(__TIME__)));
    }
#else
    g_rtc_ok = true;
#endif

    // Verificar si el apagado anterior fue abrupto (corte electrico)
    g_prefs.begin("irr_state", false);
    bool unclean_shutdown = g_prefs.getBool("power_flag", false);
    if (unclean_shutdown) {
        appendAuditLog(getEpochNow(), "POWER_RECOVERY", "Recuperacion automatica tras corte electrico", 0.0f);
        Serial.println("[STORAGE] Corte electrico detectado en reinicio anterior. Estado restaurado.");
    }
    g_prefs.putBool("power_flag", true);
    g_prefs.end();
}

uint32_t getEpochNow() {
#if !SIMULATION_MODE
    if (g_rtc_ok) {
        return g_rtc.now().unixtime();
    }
#endif
    return g_fallback_boot_epoch + (millis() / 1000UL);
}

bool isRtcHealthy() {
    return g_rtc_ok;
}

void loadConfig(AgronomicConfig& cfg) {
    g_prefs.begin("irr_cfg", true);
    String crop = g_prefs.getString("crop", "Cilantro (Coriandrum sativum)");
    strncpy(cfg.crop_name, crop.c_str(), sizeof(cfg.crop_name) - 1);
    cfg.crop_name[sizeof(cfg.crop_name) - 1] = '\0';

    cfg.soil_opt_min       = g_prefs.getFloat("opt_min", DEFAULT_SOIL_OPT_MIN);
    cfg.soil_opt_max       = g_prefs.getFloat("opt_max", DEFAULT_SOIL_OPT_MAX);
    cfg.soil_critical      = g_prefs.getFloat("critical", DEFAULT_SOIL_CRITICAL);
    cfg.hysteresis_pct     = g_prefs.getFloat("hyst", DEFAULT_HYSTERESIS);
    cfg.drip_flow_l_min    = g_prefs.getFloat("flow", DEFAULT_FLOW_L_MIN);
    cfg.max_irrigation_sec = g_prefs.getULong("max_s", DEFAULT_MAX_IRR_S);
    cfg.adc_dry            = g_prefs.getInt("adc_dry", DEFAULT_ADC_DRY);
    cfg.adc_wet            = g_prefs.getInt("adc_wet", DEFAULT_ADC_WET);
    cfg.mode               = static_cast<OperatingMode>(g_prefs.getUChar("mode", 0));
    g_prefs.end();

    Serial.printf("[STORAGE] Configuracion cargada -> Cultivo: %s | Opt: %.1f-%.1f%% | Crit: %.1f%%\n",
                  cfg.crop_name, cfg.soil_opt_min, cfg.soil_opt_max, cfg.soil_critical);
}

void saveConfig(const AgronomicConfig& cfg) {
    g_prefs.begin("irr_cfg", false);
    g_prefs.putString("crop", cfg.crop_name);
    g_prefs.putFloat("opt_min", cfg.soil_opt_min);
    g_prefs.putFloat("opt_max", cfg.soil_opt_max);
    g_prefs.putFloat("critical", cfg.soil_critical);
    g_prefs.putFloat("hyst", cfg.hysteresis_pct);
    g_prefs.putFloat("flow", cfg.drip_flow_l_min);
    g_prefs.putULong("max_s", cfg.max_irrigation_sec);
    g_prefs.putInt("adc_dry", cfg.adc_dry);
    g_prefs.putInt("adc_wet", cfg.adc_wet);
    g_prefs.putUChar("mode", static_cast<uint8_t>(cfg.mode));
    g_prefs.end();

    appendAuditLog(getEpochNow(), "CONFIG_UPDATED", "Parametros agronomicos persistidos en NVS", 0.0f);
    Serial.println("[STORAGE] Configuracion guardada en NVS.");
}

void saveRuntimeState(float total_liters, uint32_t last_irr_epoch, bool power_loss_flag) {
    g_prefs.begin("irr_state", false);
    g_prefs.putFloat("tot_liters", total_liters);
    g_prefs.putULong("last_irr", last_irr_epoch);
    g_prefs.putBool("power_flag", power_loss_flag);
    g_prefs.end();
}

void loadRuntimeState(float& total_liters, uint32_t& last_irr_epoch) {
    g_prefs.begin("irr_state", true);
    total_liters = g_prefs.getFloat("tot_liters", 0.0f);
    last_irr_epoch = g_prefs.getULong("last_irr", 0UL);
    g_prefs.end();
}

void appendAuditLog(uint32_t epoch, const char* event_type, const char* detail, float liters) {
    if (!g_fs_ok) return;
    File f = LittleFS.open(AUDIT_LOG_PATH, FILE_APPEND);
    if (!f) return;
    f.printf("%lu,%s,\"%s\",%.3f\n",
             static_cast<unsigned long>(epoch), event_type, detail, liters);
    f.close();
}

String readRecentLogsJson(size_t max_lines) {
    if (!g_fs_ok || !LittleFS.exists(AUDIT_LOG_PATH)) {
        return "[]";
    }
    File f = LittleFS.open(AUDIT_LOG_PATH, FILE_READ);
    if (!f) return "[]";

    // Leer lineas (saltar encabezado)
    String lines[60];
    size_t cap = (max_lines > 60) ? 60 : max_lines;
    size_t count = 0;
    bool first = true;
    while (f.available()) {
        String line = f.readStringUntil('\n');
        line.trim();
        if (first) {
            first = false;
            continue;
        }
        if (line.length() > 0) {
            lines[count % cap] = line;
            count++;
        }
    }
    f.close();

    String json = "[";
    size_t total = (count < cap) ? count : cap;
    size_t start = (count < cap) ? 0 : (count % cap);
    for (size_t i = 0; i < total; ++i) {
        if (i > 0) json += ",";
        json += "\"" + lines[(start + i) % cap] + "\"";
    }
    json += "]";
    return json;
}

} // namespace StorageRTC
