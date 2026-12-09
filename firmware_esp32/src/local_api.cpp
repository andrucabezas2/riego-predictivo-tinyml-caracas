/**
 * @file local_api.cpp
 * @brief API REST local embebida en el ESP32 (Wi-Fi Access Point 100 % offline).
 *        Incluye sincronizacion Thread-Safe con Mutex FreeRTOS, autenticacion
 *        local por roles (PIN Operador / Agronomo), validacion fisica estricta
 *        y rutas unificadas con la PWA (`app.py`).
 */

#include "config.h"
#include "system_types.h"
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <ArduinoJson.h>
#include <cstdio>
#include <cstring>

namespace LocalAPI {

namespace {
AsyncWebServer    g_server(LOCAL_API_PORT);
AgronomicConfig*  g_cfg   = nullptr;
SensorReading*    g_read  = nullptr;
TinyMLPrediction* g_pred  = nullptr;
SystemFSMState*   g_state = nullptr;
SemaphoreHandle_t g_mutex = nullptr;

class ScopedMutex {
public:
    explicit ScopedMutex(SemaphoreHandle_t m) : m_(m), locked_(false) {
        if (m_ && xSemaphoreTake(m_, pdMS_TO_TICKS(100)) == pdTRUE) {
            locked_ = true;
        }
    }
    ~ScopedMutex() {
        if (locked_ && m_) xSemaphoreGive(m_);
    }
    bool ok() const { return locked_ || (m_ == nullptr); }
private:
    SemaphoreHandle_t m_;
    bool locked_;
};

enum class AuthRole : uint8_t { NONE = 0, OPERATOR = 1, ADMIN = 2 };

AuthRole checkRequestRole(AsyncWebServerRequest* req) {
    String pin;
    if (req->hasHeader("X-Local-Pin")) {
        pin = req->getHeader("X-Local-Pin")->value();
    } else if (req->hasHeader("Authorization")) {
        pin = req->getHeader("Authorization")->value();
        pin.replace("Bearer ", "");
    }
    pin.trim();
    if (pin == LOCAL_ADMIN_PIN)    return AuthRole::ADMIN;
    if (pin == LOCAL_OPERATOR_PIN) return AuthRole::OPERATOR;
    return AuthRole::NONE;
}

const char* fsmStateName(SystemFSMState s) {
    switch (s) {
        case SystemFSMState::BOOT_RECOVERY:   return "BOOT_RECOVERY";
        case SystemFSMState::IDLE_MONITORING: return "IDLE_MONITORING";
        case SystemFSMState::TINYML_INFER:    return "TINYML_INFER";
        case SystemFSMState::IRRIGATING:      return "IRRIGATING";
        case SystemFSMState::FAIL_SAFE:       return "FAIL_SAFE";
        case SystemFSMState::EMERGENCY_STOP:  return "EMERGENCY_STOP";
        default:                              return "UNKNOWN";
    }
}

const char* modeName(OperatingMode m) {
    switch (m) {
        case OperatingMode::AUTO_TINYML: return "AUTO_TINYML";
        case OperatingMode::MANUAL:      return "MANUAL";
        case OperatingMode::MAINTENANCE: return "MAINTENANCE";
        default:                         return "UNKNOWN";
    }
}

void handleConfigUpdate(AsyncWebServerRequest* req, uint8_t* data, size_t len) {
    if (checkRequestRole(req) != AuthRole::ADMIN) {
        req->send(403, "application/json", "{\"detail\":\"Requiere PIN de Agronomo\"}");
        return;
    }
    ScopedMutex lock(g_mutex);
    if (!lock.ok() || !g_cfg) {
        req->send(503, "application/json", "{\"detail\":\"Controlador ocupado\"}");
        return;
    }

    JsonDocument doc;
    if (deserializeJson(doc, data, len) != DeserializationError::Ok) {
        req->send(400, "application/json", "{\"detail\":\"JSON invalido\"}");
        return;
    }

    float opt_min = doc["soil_opt_min"] | g_cfg->soil_opt_min;
    float opt_max = doc["soil_opt_max"] | g_cfg->soil_opt_max;
    float crit    = doc["soil_critical"] | g_cfg->soil_critical;
    int adc_dry   = doc["adc_dry"] | g_cfg->adc_dry;
    int adc_wet   = doc["adc_wet"] | g_cfg->adc_wet;

    if (!(crit < opt_min && opt_min < opt_max)) {
        req->send(422, "application/json", "{\"detail\":\"Umbrales invalidos: critico < opt_min < opt_max\"}");
        return;
    }
    if (adc_dry < adc_wet + MIN_ADC_CALIB_SPAN) {
        req->send(422, "application/json", "{\"detail\":\"Calibracion ADC invalida (seco >= humedo + 200)\"}");
        return;
    }

    if (doc["crop_name"].is<const char*>()) {
        snprintf(g_cfg->crop_name, sizeof(g_cfg->crop_name), "%s", doc["crop_name"].as<const char*>());
    }
    g_cfg->soil_opt_min = opt_min;
    g_cfg->soil_opt_max = opt_max;
    g_cfg->soil_critical = crit;
    if (doc["drip_flow_l_min"].is<float>())    g_cfg->drip_flow_l_min    = fmaxf(0.2f, doc["drip_flow_l_min"]);
    if (doc["bed_area_m2"].is<float>())        g_cfg->bed_area_m2        = fmaxf(0.2f, doc["bed_area_m2"]);
    if (doc["root_depth_cm"].is<float>())      g_cfg->root_depth_cm      = fmaxf(5.0f, doc["root_depth_cm"]);
    if (doc["max_irrigation_sec"].is<uint32_t>()) g_cfg->max_irrigation_sec = doc["max_irrigation_sec"];
    g_cfg->adc_dry = adc_dry;
    g_cfg->adc_wet = adc_wet;

    StorageRTC::saveConfig(*g_cfg);
    req->send(200, "application/json", "{\"status\":\"config_saved_nvs\"}");
}
} // namespace

void begin(AgronomicConfig* cfg_ptr, SensorReading* last_reading_ptr,
           TinyMLPrediction* last_pred_ptr, SystemFSMState* fsm_state_ptr,
           SemaphoreHandle_t state_mutex) {
    g_cfg   = cfg_ptr;
    g_read  = last_reading_ptr;
    g_pred  = last_pred_ptr;
    g_state = fsm_state_ptr;
    g_mutex = state_mutex;

    WiFi.mode(WIFI_AP);
    WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS);
    Serial.printf("[API] Wi-Fi AP local activo -> SSID: %s | IP: %s\n",
                  WIFI_AP_SSID, WiFi.softAPIP().toString().c_str());

    // GET /api/status -> Telemetria sincronizada thread-safe
    g_server.on("/api/status", HTTP_GET, [](AsyncWebServerRequest* req) {
        ScopedMutex lock(g_mutex);
        if (!lock.ok()) {
            req->send(503, "application/json", "{\"detail\":\"Ocupado\"}");
            return;
        }
        JsonDocument doc;
        ActuatorStatus act = ActuatorCtrl::getStatus();

        doc["epoch_utc"]    = g_read ? g_read->epoch_utc : StorageRTC::getEpochNow();
        doc["fsm_state"]    = g_state ? fsmStateName(*g_state) : "UNKNOWN";
        doc["mode"]         = g_cfg ? modeName(g_cfg->mode) : "UNKNOWN";
        doc["offline_mode"] = true;
        doc["rtc_ok"]       = StorageRTC::isRtcHealthy();
        doc["arena_bytes"]  = TinyMLEngine::arenaUsedBytes();

        JsonObject sens = doc["sensors"].to<JsonObject>();
        if (g_read) {
            sens["soil_moisture_pct"]     = g_read->soil_moisture_pct;
            sens["air_temp_c"]            = g_read->air_temp_c;
            sens["air_humidity_pct"]      = g_read->air_humidity_pct;
            sens["evapotranspiration_idx"]= g_read->evapotranspiration_idx;
            sens["raw_soil_adc"]          = g_read->raw_soil_adc;
            sens["soil_sensor_ok"]        = g_read->soil_sensor_ok;
        }

        JsonObject ml = doc["tinyml"].to<JsonObject>();
        if (g_pred && g_pred->valid) {
            ml["predicted_soil_60m"] = g_pred->predicted_soil_60m;
            ml["decision"]           = static_cast<int>(g_pred->decision);
            ml["latency_us"]         = g_pred->latency_us;
            ml["valid"]              = true;
        } else {
            ml["valid"] = false;
        }

        JsonObject valve = doc["actuator"].to<JsonObject>();
        valve["valve_open"]           = act.valve_open;
        valve["emergency_stopped"]    = act.emergency_stopped;
        valve["active_duration_sec"]  = act.active_duration_sec;
        valve["remaining_sec"]        = (act.valve_open && act.target_duration_sec > act.active_duration_sec)
                                        ? (act.target_duration_sec - act.active_duration_sec) : 0;
        valve["target_duration_sec"]  = act.target_duration_sec;
        valve["total_liters_applied"] = act.total_liters_applied;
        valve["reason"]               = act.reason;

        String payload;
        serializeJson(doc, payload);
        req->send(200, "application/json", payload);
    });

    // POST /api/control/irrigate -> Riego manual autenticado (Operador o Agronomo)
    g_server.on(
        "/api/control/irrigate", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            if (checkRequestRole(req) == AuthRole::NONE) {
                req->send(401, "application/json", "{\"detail\":\"Autenticacion PIN requerida\"}");
                return;
            }
            ScopedMutex lock(g_mutex);
            if (!lock.ok() || !g_cfg) {
                req->send(503, "application/json", "{\"detail\":\"Ocupado\"}");
                return;
            }
            if (g_cfg->mode == OperatingMode::MAINTENANCE) {
                req->send(409, "application/json", "{\"detail\":\"Bloqueado por Modo Mantenimiento\"}");
                return;
            }
            if (g_state && *g_state == SystemFSMState::FAIL_SAFE) {
                req->send(409, "application/json", "{\"detail\":\"Bloqueado por FAIL_SAFE de sensor\"}");
                return;
            }
            JsonDocument doc;
            if (deserializeJson(doc, data, len) != DeserializationError::Ok) {
                req->send(400, "application/json", "{\"detail\":\"JSON invalido\"}");
                return;
            }
            uint32_t sec = doc["duration_sec"] | 30;
            ActuatorCtrl::startIrrigation(sec, "MANUAL_OVERRIDE", *g_cfg, StorageRTC::getEpochNow());
            req->send(200, "application/json", "{\"status\":\"ok\"}");
        }
    );

    // POST /api/control/stop -> Cierre manual
    g_server.on("/api/control/stop", HTTP_POST, [](AsyncWebServerRequest* req) {
        if (checkRequestRole(req) == AuthRole::NONE) {
            req->send(401, "application/json", "{\"detail\":\"Autenticacion PIN requerida\"}");
            return;
        }
        ScopedMutex lock(g_mutex);
        ActuatorCtrl::stopIrrigation("MANUAL_STOP", StorageRTC::getEpochNow());
        req->send(200, "application/json", "{\"status\":\"stopped\"}");
    });

    // POST /api/control/emergency-stop -> Parada de emergencia
    g_server.on(
        "/api/control/emergency-stop", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            if (checkRequestRole(req) == AuthRole::NONE) {
                req->send(401, "application/json", "{\"detail\":\"Autenticacion PIN requerida\"}");
                return;
            }
            ScopedMutex lock(g_mutex);
            JsonDocument doc;
            bool active = true;
            if (deserializeJson(doc, data, len) == DeserializationError::Ok && doc["active"].is<bool>()) {
                active = doc["active"];
            }
            if (active) {
                ActuatorCtrl::triggerEmergencyStop(StorageRTC::getEpochNow());
                if (g_state) *g_state = SystemFSMState::EMERGENCY_STOP;
            } else {
                ActuatorCtrl::clearEmergencyStop();
                if (g_state) *g_state = SystemFSMState::IDLE_MONITORING;
            }
            req->send(200, "application/json", "{\"status\":\"ok\"}");
        }
    );

    // POST /api/control/mode -> Cambio de modo (Solo Agronomo)
    g_server.on(
        "/api/control/mode", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            if (checkRequestRole(req) != AuthRole::ADMIN) {
                req->send(403, "application/json", "{\"detail\":\"Requiere rol Agronomo\"}");
                return;
            }
            ScopedMutex lock(g_mutex);
            if (!lock.ok() || !g_cfg) return;
            JsonDocument doc;
            if (deserializeJson(doc, data, len) != DeserializationError::Ok) {
                req->send(400, "application/json", "{\"detail\":\"JSON invalido\"}");
                return;
            }
            const char* m = doc["mode"] | "";
            if (strcmp(m, "AUTO_TINYML") == 0)      g_cfg->mode = OperatingMode::AUTO_TINYML;
            else if (strcmp(m, "MANUAL") == 0)      g_cfg->mode = OperatingMode::MANUAL;
            else if (strcmp(m, "MAINTENANCE") == 0) g_cfg->mode = OperatingMode::MAINTENANCE;
            else {
                req->send(400, "application/json", "{\"detail\":\"Modo invalido\"}");
                return;
            }
            StorageRTC::saveConfig(*g_cfg);
            req->send(200, "application/json", "{\"status\":\"mode_updated\"}");
        }
    );

    // GET, PUT y POST /api/config -> Parametros agronomicos persistentes en NVS
    g_server.on("/api/config", HTTP_GET, [](AsyncWebServerRequest* req) {
        ScopedMutex lock(g_mutex);
        if (!lock.ok() || !g_cfg) {
            req->send(500, "application/json", "{\"detail\":\"Config no disponible\"}");
            return;
        }
        JsonDocument doc;
        doc["crop_name"]          = g_cfg->crop_name;
        doc["soil_opt_min"]       = g_cfg->soil_opt_min;
        doc["soil_opt_max"]       = g_cfg->soil_opt_max;
        doc["soil_critical"]      = g_cfg->soil_critical;
        doc["hysteresis_pct"]     = g_cfg->hysteresis_pct;
        doc["drip_flow_l_min"]    = g_cfg->drip_flow_l_min;
        doc["bed_area_m2"]        = g_cfg->bed_area_m2;
        doc["root_depth_cm"]      = g_cfg->root_depth_cm;
        doc["max_irrigation_sec"] = g_cfg->max_irrigation_sec;
        doc["adc_dry"]            = g_cfg->adc_dry;
        doc["adc_wet"]            = g_cfg->adc_wet;
        doc["mode"]               = modeName(g_cfg->mode);
        String payload;
        serializeJson(doc, payload);
        req->send(200, "application/json", payload);
    });

    g_server.on(
        "/api/config", HTTP_PUT,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            handleConfigUpdate(req, data, len);
        }
    );
    g_server.on(
        "/api/config", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            handleConfigUpdate(req, data, len);
        }
    );

    g_server.on("/api/logs", HTTP_GET, [](AsyncWebServerRequest* req) {
        ScopedMutex lock(g_mutex);
        req->send(200, "application/json", StorageRTC::readRecentLogsJson(40));
    });

    g_server.begin();
    Serial.println("[API] Servidor REST local blindado activo en puerto 80.");
}

} // namespace LocalAPI
