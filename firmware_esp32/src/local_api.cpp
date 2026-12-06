/**
 * @file local_api.cpp
 * @brief API REST local embebida en el ESP32 (Wi-Fi Access Point 100 % offline).
 *        Permite monitoreo en tiempo real, riego manual temporizado, parada de
 *        emergencia y actualizacion persistente de umbrales agronomicos en NVS.
 */

#include "config.h"
#include "system_types.h"
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <ArduinoJson.h>
#include <cstring>

namespace LocalAPI {

namespace {
AsyncWebServer g_server(LOCAL_API_PORT);
AgronomicConfig*  g_cfg   = nullptr;
SensorReading*    g_read  = nullptr;
TinyMLPrediction* g_pred  = nullptr;
SystemFSMState*   g_state = nullptr;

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
} // namespace

void begin(AgronomicConfig* cfg_ptr, SensorReading* last_reading_ptr,
           TinyMLPrediction* last_pred_ptr, SystemFSMState* fsm_state_ptr) {
    g_cfg = cfg_ptr;
    g_read = last_reading_ptr;
    g_pred = last_pred_ptr;
    g_state = fsm_state_ptr;

    // Iniciar red local Wi-Fi Access Point 100 % autonoma (sin salida a internet)
    WiFi.mode(WIFI_AP);
    WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS);
    Serial.printf("[API] Wi-Fi AP local activo -> SSID: %s | IP: %s\n",
                  WIFI_AP_SSID, WiFi.softAPIP().toString().c_str());

    // GET /api/status -> Telemetria sincronizada + prediccion TinyML + actuador
    g_server.on("/api/status", HTTP_GET, [](AsyncWebServerRequest* req) {
        JsonDocument doc;
        ActuatorStatus act = ActuatorCtrl::getStatus();

        doc["epoch_utc"] = g_read ? g_read->epoch_utc : StorageRTC::getEpochNow();
        doc["fsm_state"] = g_state ? fsmStateName(*g_state) : "UNKNOWN";
        doc["mode"]      = g_cfg ? modeName(g_cfg->mode) : "UNKNOWN";
        doc["rtc_ok"]    = StorageRTC::isRtcHealthy();
        doc["arena_bytes"] = TinyMLEngine::arenaUsedBytes();

        JsonObject sens = doc["sensors"].to<JsonObject>();
        if (g_read) {
            sens["soil_moisture_pct"] = g_read->soil_moisture_pct;
            sens["air_temp_c"]        = g_read->air_temp_c;
            sens["air_humidity_pct"]  = g_read->air_humidity_pct;
            sens["et_idx"]            = g_read->evapotranspiration_idx;
            sens["raw_soil_adc"]      = g_read->raw_soil_adc;
            sens["valid"]             = g_read->valid;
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
        valve["target_duration_sec"]  = act.target_duration_sec;
        valve["total_liters_applied"] = act.total_liters_applied;
        valve["reason"]               = act.reason;

        String payload;
        serializeJson(doc, payload);
        req->send(200, "application/json", payload);
    });

    // POST /api/control -> Riego manual temporizado o cambio de modo
    g_server.on(
        "/api/control", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            JsonDocument doc;
            if (deserializeJson(doc, data, len) != DeserializationError::Ok) {
                req->send(400, "application/json", "{\"error\":\"JSON invalido\"}");
                return;
            }
            const char* action = doc["action"] | "";
            uint32_t now = StorageRTC::getEpochNow();

            if (strcmp(action, "manual_irrigate") == 0 && g_cfg) {
                uint32_t sec = doc["duration_sec"] | 30;
                ActuatorCtrl::startIrrigation(sec, "MANUAL_API", *g_cfg, now);
                req->send(200, "application/json", "{\"status\":\"irrigation_started\"}");
            } else if (strcmp(action, "stop") == 0) {
                ActuatorCtrl::stopIrrigation("MANUAL_STOP_API", now);
                req->send(200, "application/json", "{\"status\":\"irrigation_stopped\"}");
            } else if (strcmp(action, "set_mode") == 0 && g_cfg) {
                int m = doc["mode"] | 0;
                if (m >= 0 && m <= 2) {
                    g_cfg->mode = static_cast<OperatingMode>(m);
                    StorageRTC::saveConfig(*g_cfg);
                    req->send(200, "application/json", "{\"status\":\"mode_updated\"}");
                } else {
                    req->send(400, "application/json", "{\"error\":\"Modo invalido\"}");
                }
            } else {
                req->send(400, "application/json", "{\"error\":\"Accion desconocida\"}");
            }
        }
    );

    // POST /api/emergency-stop -> Parada de emergencia inmediata o liberacion
    g_server.on("/api/emergency-stop", HTTP_POST, [](AsyncWebServerRequest* req) {
        if (req->hasParam("clear") && req->getParam("clear")->value() == "1") {
            ActuatorCtrl::clearEmergencyStop();
            req->send(200, "application/json", "{\"status\":\"emergency_cleared\"}");
        } else {
            ActuatorCtrl::triggerEmergencyStop(StorageRTC::getEpochNow());
            req->send(200, "application/json", "{\"status\":\"emergency_stopped\"}");
        }
    });

    // GET /api/config y POST /api/config -> Parametros agronomicos persistentes en NVS
    g_server.on("/api/config", HTTP_GET, [](AsyncWebServerRequest* req) {
        if (!g_cfg) {
            req->send(500, "application/json", "{\"error\":\"Config no disponible\"}");
            return;
        }
        JsonDocument doc;
        doc["crop_name"]          = g_cfg->crop_name;
        doc["soil_opt_min"]       = g_cfg->soil_opt_min;
        doc["soil_opt_max"]       = g_cfg->soil_opt_max;
        doc["soil_critical"]      = g_cfg->soil_critical;
        doc["hysteresis_pct"]     = g_cfg->hysteresis_pct;
        doc["drip_flow_l_min"]    = g_cfg->drip_flow_l_min;
        doc["max_irrigation_sec"] = g_cfg->max_irrigation_sec;
        doc["adc_dry"]            = g_cfg->adc_dry;
        doc["adc_wet"]            = g_cfg->adc_wet;
        String payload;
        serializeJson(doc, payload);
        req->send(200, "application/json", payload);
    });

    g_server.on(
        "/api/config", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            if (!g_cfg) {
                req->send(500, "application/json", "{\"error\":\"Config no disponible\"}");
                return;
            }
            JsonDocument doc;
            if (deserializeJson(doc, data, len) != DeserializationError::Ok) {
                req->send(400, "application/json", "{\"error\":\"JSON invalido\"}");
                return;
            }
            if (doc["crop_name"].is<const char*>()) {
                strncpy(g_cfg->crop_name, doc["crop_name"], sizeof(g_cfg->crop_name) - 1);
            }
            if (doc["soil_opt_min"].is<float>())       g_cfg->soil_opt_min       = doc["soil_opt_min"];
            if (doc["soil_opt_max"].is<float>())       g_cfg->soil_opt_max       = doc["soil_opt_max"];
            if (doc["soil_critical"].is<float>())      g_cfg->soil_critical      = doc["soil_critical"];
            if (doc["drip_flow_l_min"].is<float>())    g_cfg->drip_flow_l_min    = doc["drip_flow_l_min"];
            if (doc["max_irrigation_sec"].is<uint32_t>()) g_cfg->max_irrigation_sec = doc["max_irrigation_sec"];
            if (doc["adc_dry"].is<int>())              g_cfg->adc_dry            = doc["adc_dry"];
            if (doc["adc_wet"].is<int>())              g_cfg->adc_wet            = doc["adc_wet"];

            StorageRTC::saveConfig(*g_cfg);
            req->send(200, "application/json", "{\"status\":\"config_saved_nvs\"}");
        }
    );

    // GET /api/logs -> Bitacora de auditoria en LittleFS
    g_server.on("/api/logs", HTTP_GET, [](AsyncWebServerRequest* req) {
        req->send(200, "application/json", StorageRTC::readRecentLogsJson(40));
    });

    g_server.begin();
    Serial.println("[API] Servidor REST local iniciado en puerto 80.");
}

} // namespace LocalAPI
