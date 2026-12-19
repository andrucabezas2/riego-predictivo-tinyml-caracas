/**
 * @file storage_rtc.cpp
 * @brief Persistencia no volatil en NVS (Preferences) y LittleFS con rotacion
 *        automatica de bitacora (128 KB) para proteger la memoria Flash del ESP32,
 *        recuperacion tras cortes electricos y reloj DS3231 RTC sincronizado.
 */

#include "config.h"
#include "system_types.h"
#include <Preferences.h>
#include <LittleFS.h>
#include <Wire.h>
#include <cstdio>
#include <cstring>
#include <ctime>

#if !SIMULATION_MODE
#include <RTClib.h>
static RTC_DS3231 g_rtc;
#endif

namespace StorageRTC {

namespace {
Preferences g_prefs;
bool g_fs_ok  = false;
bool g_rtc_ok = false;
uint32_t g_fallback_boot_epoch = 1735732800UL; // 2025-01-01 12:00:00 VET local

constexpr char AUDIT_LOG_PATH[]    = "/audit_log.csv";
constexpr char AUDIT_BAK_PATH[]    = "/audit_log.bak";
constexpr char TELEMETRY_PATH[]    = "/telemetry.csv";
constexpr char TELEMETRY_BAK[]     = "/telemetry.bak";
constexpr size_t MAX_TELEMETRY_BYTES = 256 * 1024;

void initLogHeader() {
    File f = LittleFS.open(AUDIT_LOG_PATH, FILE_WRITE);
    if (f) {
        f.println("epoch_local,event_type,detail,liters");
        f.close();
    }
}

void initTelemetryHeader() {
    File f = LittleFS.open(TELEMETRY_PATH, FILE_WRITE);
    if (f) {
        f.println("timestamp,soil_moisture_pct,air_temp_c,air_humidity_pct,evapotranspiration_idx,time_since_last_irrigation_min");
        f.close();
    }
}
} // namespace

void begin() {
    g_fs_ok = LittleFS.begin(true);
    if (!g_fs_ok) {
        Serial.println("[STORAGE] ADVERTENCIA: Fallo al montar LittleFS.");
    } else {
        if (!LittleFS.exists(AUDIT_LOG_PATH)) initLogHeader();
        if (!LittleFS.exists(TELEMETRY_PATH)) initTelemetryHeader();
    }

#if !SIMULATION_MODE
    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
    g_rtc_ok = g_rtc.begin();
    if (g_rtc_ok && g_rtc.lostPower()) {
        Serial.println("[RTC] DS3231 perdio bateria, ajustando a hora local Caracas.");
        g_rtc.adjust(DateTime(F(__DATE__), F(__TIME__)));
    }
#else
    g_rtc_ok = true;
#endif

    g_prefs.begin("irr_state", false);
    bool unclean_shutdown = g_prefs.getBool("power_flag", false);
    if (unclean_shutdown) {
        appendAuditLog(getEpochNow(), "POWER_RECOVERY", "Recuperacion automatica tras corte electrico", 0.0f);
        Serial.println("[STORAGE] Corte electrico detectado en reinicio previo. Estado NVS restaurado.");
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
    snprintf(cfg.crop_name, sizeof(cfg.crop_name), "%s", crop.c_str());

    cfg.soil_opt_min       = g_prefs.getFloat("opt_min", DEFAULT_SOIL_OPT_MIN);
    cfg.soil_opt_max       = g_prefs.getFloat("opt_max", DEFAULT_SOIL_OPT_MAX);
    cfg.soil_critical      = g_prefs.getFloat("critical", DEFAULT_SOIL_CRITICAL);
    cfg.hysteresis_pct     = g_prefs.getFloat("hyst", DEFAULT_HYSTERESIS);
    cfg.drip_flow_l_min    = g_prefs.getFloat("flow", DEFAULT_FLOW_L_MIN);
    cfg.bed_area_m2        = g_prefs.getFloat("area_m2", DEFAULT_BED_AREA_M2);
    cfg.root_depth_cm      = g_prefs.getFloat("depth_cm", DEFAULT_ROOT_DEPTH_CM);
    cfg.max_irrigation_sec = g_prefs.getULong("max_s", DEFAULT_MAX_IRR_S);
    cfg.adc_dry            = g_prefs.getInt("adc_dry", DEFAULT_ADC_DRY);
    cfg.adc_wet            = g_prefs.getInt("adc_wet", DEFAULT_ADC_WET);
    cfg.mode               = static_cast<OperatingMode>(g_prefs.getUChar("mode", 0));
    g_prefs.end();

    Serial.printf("[STORAGE] Config NVS -> Cultivo: %s | Opt: %.1f-%.1f%% | Cama: %.1f m2\n",
                  cfg.crop_name, cfg.soil_opt_min, cfg.soil_opt_max, cfg.bed_area_m2);
}

void saveConfig(const AgronomicConfig& cfg) {
    g_prefs.begin("irr_cfg", false);
    g_prefs.putString("crop", cfg.crop_name);
    g_prefs.putFloat("opt_min", cfg.soil_opt_min);
    g_prefs.putFloat("opt_max", cfg.soil_opt_max);
    g_prefs.putFloat("critical", cfg.soil_critical);
    g_prefs.putFloat("hyst", cfg.hysteresis_pct);
    g_prefs.putFloat("flow", cfg.drip_flow_l_min);
    g_prefs.putFloat("area_m2", cfg.bed_area_m2);
    g_prefs.putFloat("depth_cm", cfg.root_depth_cm);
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

    // Rotacion automatica al superar 128 KB para evitar saturar LittleFS
    if (LittleFS.exists(AUDIT_LOG_PATH)) {
        File chk = LittleFS.open(AUDIT_LOG_PATH, FILE_READ);
        if (chk) {
            size_t sz = chk.size();
            chk.close();
            if (sz >= MAX_AUDIT_LOG_BYTES) {
                if (LittleFS.exists(AUDIT_BAK_PATH)) {
                    LittleFS.remove(AUDIT_BAK_PATH);
                }
                LittleFS.rename(AUDIT_LOG_PATH, AUDIT_BAK_PATH);
                initLogHeader();
                Serial.println("[STORAGE] Bitacora LittleFS rotada a /audit_log.bak (128 KB).");
            }
        }
    }

    File f = LittleFS.open(AUDIT_LOG_PATH, FILE_APPEND);
    if (!f) return;
    // Sanitizar comillas o caracteres de formula CSV iniciales
    char safe_detail[96];
    const char* prefix = (detail && (detail[0] == '=' || detail[0] == '+' || detail[0] == '-' || detail[0] == '@')) ? "'" : "";
    snprintf(safe_detail, sizeof(safe_detail), "%s%s", prefix, detail ? detail : "");
    for (size_t i = 0; safe_detail[i] != '\0'; ++i) {
        if (safe_detail[i] == '"') safe_detail[i] = '\'';
    }

    f.printf("%lu,%s,\"%s\",%.3f\n",
             static_cast<unsigned long>(epoch), event_type, safe_detail, liters);
    f.close();
}

void appendTelemetryRow(const SensorReading& r, float time_since_irr_min) {
    if (!g_fs_ok || !r.valid) return;

    if (LittleFS.exists(TELEMETRY_PATH)) {
        File chk = LittleFS.open(TELEMETRY_PATH, FILE_READ);
        if (chk) {
            size_t sz = chk.size();
            chk.close();
            if (sz >= MAX_TELEMETRY_BYTES) {
                if (LittleFS.exists(TELEMETRY_BAK)) LittleFS.remove(TELEMETRY_BAK);
                LittleFS.rename(TELEMETRY_PATH, TELEMETRY_BAK);
                initTelemetryHeader();
            }
        }
    }

    File f = LittleFS.open(TELEMETRY_PATH, FILE_APPEND);
    if (!f) return;
    f.printf("%lu,%.2f,%.2f,%.2f,%.3f,%.1f\n",
             static_cast<unsigned long>(r.epoch_utc),
             r.soil_moisture_pct,
             r.air_temp_c,
             r.air_humidity_pct,
             r.evapotranspiration_idx,
             time_since_irr_min);
    f.close();
}

void formatIsoTimestamp(uint32_t epoch, char* out_buf, size_t out_len) {
    time_t raw = static_cast<time_t>(epoch);
    struct tm ti{};
    gmtime_r(&raw, &ti);
    snprintf(out_buf, out_len, "%04d-%02d-%02dT%02d:%02d:%02d",
             ti.tm_year + 1900, ti.tm_mon + 1, ti.tm_mday,
             ti.tm_hour, ti.tm_min, ti.tm_sec);
}

String readRecentLogsJson(size_t max_lines) {
    if (!g_fs_ok || !LittleFS.exists(AUDIT_LOG_PATH)) {
        return "{\"items\":[]}";
    }
    File f = LittleFS.open(AUDIT_LOG_PATH, FILE_READ);
    if (!f) return "{\"items\":[]}";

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

    JsonDocument doc;
    JsonArray arr = doc["items"].to<JsonArray>();
    size_t total = (count < cap) ? count : cap;
    size_t start = (count < cap) ? 0 : (count % cap);
    // Orden descendente (mas recientes primero, igual que FastAPI)
    for (size_t k = 0; k < total; ++k) {
        size_t idx = (start + total - 1 - k) % cap;
        const String& ln = lines[idx];
        int c1 = ln.indexOf(',');
        int c2 = (c1 > 0) ? ln.indexOf(',', c1 + 1) : -1;
        int cLast = ln.lastIndexOf(',');
        if (c1 <= 0 || c2 <= c1 || cLast <= c2) continue;

        uint32_t ep = static_cast<uint32_t>(ln.substring(0, c1).toInt());
        String ev = ln.substring(c1 + 1, c2);
        String det = ln.substring(c2 + 1, cLast);
        det.trim();
        if (det.startsWith("\"") && det.endsWith("\"") && det.length() >= 2) {
            det = det.substring(1, det.length() - 1);
        }
        float lit = ln.substring(cLast + 1).toFloat();

        char iso[24];
        formatIsoTimestamp(ep, iso, sizeof(iso));
        JsonObject item = arr.add<JsonObject>();
        item["id"]             = static_cast<int>(total - k);
        item["timestamp"]      = iso;
        item["event_type"]     = ev;
        item["actor"]          = "esp32";
        item["detail"]         = det;
        item["liters_applied"] = lit;
    }

    String out;
    serializeJson(doc, out);
    return out;
}

String readTelemetryHistoryJson(size_t max_lines) {
    if (!g_fs_ok || !LittleFS.exists(TELEMETRY_PATH)) {
        return "{\"items\":[]}";
    }
    File f = LittleFS.open(TELEMETRY_PATH, FILE_READ);
    if (!f) return "{\"items\":[]}";

    String lines[48];
    size_t cap = (max_lines > 48) ? 48 : max_lines;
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

    JsonDocument doc;
    JsonArray arr = doc["items"].to<JsonArray>();
    size_t total = (count < cap) ? count : cap;
    size_t start = (count < cap) ? 0 : (count % cap);
    for (size_t i = 0; i < total; ++i) {
        const String& ln = lines[(start + i) % cap];
        int p1 = ln.indexOf(',');
        int p2 = (p1 > 0) ? ln.indexOf(',', p1 + 1) : -1;
        int p3 = (p2 > 0) ? ln.indexOf(',', p2 + 1) : -1;
        int p4 = (p3 > 0) ? ln.indexOf(',', p3 + 1) : -1;
        int p5 = (p4 > 0) ? ln.indexOf(',', p4 + 1) : -1;
        if (p1 <= 0 || p2 <= p1 || p3 <= p2 || p4 <= p3 || p5 <= p4) continue;

        uint32_t ep = static_cast<uint32_t>(ln.substring(0, p1).toInt());
        float soil = ln.substring(p1 + 1, p2).toFloat();
        float temp = ln.substring(p2 + 1, p3).toFloat();
        float hum  = ln.substring(p3 + 1, p4).toFloat();
        float et   = ln.substring(p4 + 1, p5).toFloat();
        float mins = ln.substring(p5 + 1).toFloat();

        char iso[24];
        formatIsoTimestamp(ep, iso, sizeof(iso));
        JsonObject item = arr.add<JsonObject>();
        item["timestamp"]          = iso;
        item["soil_moisture_pct"]  = soil;
        item["predicted_soil_60m"] = fmaxf(15.0f, soil - 0.85f * et);
        item["air_temp_c"]         = temp;
        item["air_humidity_pct"]   = hum;
        item["et_idx"]             = et;
        item["valve_open"]         = (mins <= 15.0f) ? 1 : 0;
    }

    String out;
    serializeJson(doc, out);
    return out;
}

} // namespace StorageRTC
