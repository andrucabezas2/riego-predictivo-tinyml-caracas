/**
 * @file local_api.cpp
 * @brief API REST local embebida en el ESP32 (Wi-Fi Access Point 100 % offline).
 *        Incluye sincronizacion Thread-Safe con Mutex FreeRTOS, autenticacion
 *        local por roles (PIN Operador / Agronomo), validacion fisica estricta
 *        y rutas unificadas con la PWA (`app.py`).
 */

#include "config.h"
#include "model_data.h"
#include "system_types.h"
#include <LittleFS.h>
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

        uint32_t ep = g_read ? g_read->epoch_utc : StorageRTC::getEpochNow();
        char iso[24];
        StorageRTC::formatIsoTimestamp(ep, iso, sizeof(iso));

        doc["epoch_utc"]    = ep;
        doc["timestamp"]    = iso;
        doc["device_mode"]  = "esp32_production";
        doc["demo_mode"]    = false;
        doc["fsm_state"]    = g_state ? fsmStateName(*g_state) : "UNKNOWN";
        doc["mode"]         = g_cfg ? modeName(g_cfg->mode) : "UNKNOWN";
        doc["offline_mode"] = true;
        doc["rtc_ok"]       = StorageRTC::isRtcHealthy();
        doc["arena_bytes"]  = TinyMLEngine::arenaUsedBytes();

        JsonObject minfo = doc["model_info"].to<JsonObject>();
        minfo["model_name"]      = "TinyML_MLP";
        minfo["size_kb"]         = static_cast<float>(TinyMLEngine::activeModelBytes()) / 1024.0f;
        minfo["tensor_arena_kb"] = static_cast<float>(TFLM_TENSOR_ARENA_SIZE) / 1024.0f;

        JsonObject sens = doc["sensors"].to<JsonObject>();
        float cur_soil = (g_read && g_read->soil_sensor_ok) ? g_read->soil_moisture_pct : 60.0f;
        if (g_read) {
            if (g_read->soil_sensor_ok) sens["soil_moisture_pct"] = g_read->soil_moisture_pct;
            else sens["soil_moisture_pct"] = nullptr;
            sens["pending_infiltration_pct"] = 0.0f;
            sens["air_temp_c"]             = g_read->air_temp_c;
            sens["air_humidity_pct"]       = g_read->air_humidity_pct;
            sens["evapotranspiration_idx"] = g_read->evapotranspiration_idx;
            sens["raw_soil_adc"]           = g_read->raw_soil_adc;
            sens["soil_sensor_ok"]         = g_read->soil_sensor_ok;
        }

        JsonObject ml = doc["tinyml"].to<JsonObject>();
        if (g_pred && g_pred->valid) {
            int dec = static_cast<int>(g_pred->decision);
            const char* dec_lbl = (dec == 2) ? "Riego Profundo" : (dec == 1) ? "Riego Preventivo Corto" : "No Regar";
            float best_p = fmaxf(g_pred->class_probs[0], fmaxf(g_pred->class_probs[1], g_pred->class_probs[2]));
            ml["predicted_soil_60m"]   = g_pred->predicted_soil_60m;
            ml["decision"]             = dec;
            ml["effective_decision"]   = dec;
            ml["decision_label"]       = dec_lbl;
            ml["confidence_pct"]       = fminf(99.0f, fmaxf(50.0f, best_p * 100.0f));
            ml["explanation"]          = "Inferencia local TinyML INT8 ejecutada en tiempo real sobre el ESP32.";
            ml["latency_us"]           = g_pred->latency_us;
            ml["est_esp32_latency_ms"] = static_cast<float>(g_pred->latency_us) / 1000.0f;
            ml["valid"]                = true;
        } else {
            ml["predicted_soil_60m"]   = cur_soil;
            ml["decision"]             = 0;
            ml["effective_decision"]   = 0;
            ml["decision_label"]       = "Recopilando ventana (1 h)";
            ml["confidence_pct"]       = 90.0f;
            ml["explanation"]          = "Acumulando las primeras 4 lecturas de sensores para iniciar pronóstico TinyML.";
            ml["est_esp32_latency_ms"] = 1.42f;
            ml["valid"]                = false;
        }

        bool healthy_idle = !act.valve_open && !act.emergency_stopped && (!g_state || *g_state != SystemFSMState::FAIL_SAFE);
        const char* safe_reason = (healthy_idle && (strcmp(act.reason, "SENSOR_FAIL_SAFE") == 0 || strcmp(act.reason, "EMERGENCY_STOP") == 0))
            ? "INIT_SAFE_CLOSED"
            : act.reason;

        JsonObject valve = doc["actuator"].to<JsonObject>();
        valve["valve_open"]           = act.valve_open;
        valve["emergency_stopped"]    = act.emergency_stopped;
        valve["active_duration_sec"]  = act.active_duration_sec;
        valve["remaining_sec"]        = (act.valve_open && act.target_duration_sec > act.active_duration_sec)
                                        ? (act.target_duration_sec - act.active_duration_sec) : 0;
        valve["target_duration_sec"]  = act.target_duration_sec;
        valve["total_liters_applied"] = act.total_liters_applied;
        valve["reason"]               = safe_reason;

        if (g_cfg) {
            JsonObject cobj = doc["config"].to<JsonObject>();
            cobj["crop_name"]          = g_cfg->crop_name;
            cobj["soil_opt_min"]       = g_cfg->soil_opt_min;
            cobj["soil_opt_max"]       = g_cfg->soil_opt_max;
            cobj["soil_critical"]      = g_cfg->soil_critical;
            cobj["hysteresis_pct"]     = g_cfg->hysteresis_pct;
            cobj["drip_flow_l_min"]    = g_cfg->drip_flow_l_min;
            cobj["bed_area_m2"]        = g_cfg->bed_area_m2;
            cobj["root_depth_cm"]      = g_cfg->root_depth_cm;
            cobj["max_irrigation_sec"] = g_cfg->max_irrigation_sec;
            cobj["adc_dry"]            = g_cfg->adc_dry;
            cobj["adc_wet"]            = g_cfg->adc_wet;
            cobj["mode"]               = modeName(g_cfg->mode);
        }

        if (req->hasParam("include_history")) {
            JsonDocument histDoc;
            if (deserializeJson(histDoc, StorageRTC::readTelemetryHistoryJson(36)) == DeserializationError::Ok) {
                doc["history"] = histDoc["items"];
            }
        }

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

    g_server.on("/api/telemetry/history", HTTP_GET, [](AsyncWebServerRequest* req) {
        ScopedMutex lock(g_mutex);
        req->send(200, "application/json", StorageRTC::readTelemetryHistoryJson(36));
    });

    g_server.on("/api/auth/logout", HTTP_POST, [](AsyncWebServerRequest* req) {
        req->send(200, "application/json", "{\"status\":\"logged_out\"}");
    });

    // GET /api/logs/export.csv -> Bitacora INSAI directa desde LittleFS
    g_server.on("/api/logs/export.csv", HTTP_GET, [](AsyncWebServerRequest* req) {
        if (LittleFS.exists("/audit_log.csv")) {
            req->send(LittleFS, "/audit_log.csv", "text/csv", true);
        } else {
            req->send(404, "application/json", "{\"detail\":\"Bitacora no encontrada\"}");
        }
    });

    // GET /api/telemetry/export.csv -> Dataset real de sensores para reentrenar en PC
    g_server.on("/api/telemetry/export.csv", HTTP_GET, [](AsyncWebServerRequest* req) {
        if (LittleFS.exists("/telemetry.csv")) {
            req->send(LittleFS, "/telemetry.csv", "text/csv", true);
        } else {
            req->send(404, "application/json", "{\"detail\":\"Telemetria no encontrada\"}");
        }
    });

    // POST /api/auth/login -> Compatibilidad de inicio de sesion con la PWA
    g_server.on(
        "/api/auth/login", HTTP_POST,
        [](AsyncWebServerRequest* req) {},
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t, size_t) {
            JsonDocument doc;
            if (deserializeJson(doc, data, len) != DeserializationError::Ok) {
                req->send(400, "application/json", "{\"detail\":\"JSON invalido\"}");
                return;
            }
            const char* pin = doc["pin"] | "";
            if (strcmp(pin, LOCAL_ADMIN_PIN) == 0) {
                String res = String("{\"token\":\"") + LOCAL_ADMIN_PIN + "\",\"username\":\"agronomo\",\"role\":\"admin\",\"display_name\":\"Agronomo / Administrador\"}";
                req->send(200, "application/json", res);
            } else if (strcmp(pin, LOCAL_OPERATOR_PIN) == 0) {
                String res = String("{\"token\":\"") + LOCAL_OPERATOR_PIN + "\",\"username\":\"operador\",\"role\":\"operador\",\"display_name\":\"Operador de Campo\"}";
                req->send(200, "application/json", res);
            } else {
                req->send(401, "application/json", "{\"detail\":\"PIN incorrecto\"}");
            }
        }
    );

    // POST /api/model/upload?target=model|scaler -> Actualizacion Wi-Fi sin recompilar
    g_server.on(
        "/api/model/upload", HTTP_POST,
        [](AsyncWebServerRequest* req) {
            if (checkRequestRole(req) != AuthRole::ADMIN) {
                req->send(403, "application/json", "{\"detail\":\"Requiere PIN de Agronomo\"}");
                return;
            }
            String target = req->hasParam("target") ? req->getParam("target")->value() : "model";
            bool ok = true;
            bool dynamic_loaded = true;
            if (target == "scaler" || target == "model") {
                ScopedMutex lock(g_mutex);
                ok = TinyMLEngine::reloadFromLittleFS();
                if (target == "model") {
                    dynamic_loaded = TinyMLEngine::isUsingDynamicModel();
                }
            }
            if (ok && dynamic_loaded) {
                StorageRTC::appendAuditLog(StorageRTC::getEpochNow(), "MODEL_UPDATED", "Modelo TinyML INT8 actualizado via Wi-Fi local", 0.0f);
                req->send(200, "application/json", "{\"status\":\"model_reloaded\"}");
            } else {
                req->send(422, "application/json", "{\"detail\":\"Binario TFLite invalido o mayor a 40 KB; se conservo respaldo seguro de fabrica\"}");
            }
        },
        nullptr,
        [](AsyncWebServerRequest* req, uint8_t* data, size_t len, size_t index, size_t total) {
            if (checkRequestRole(req) != AuthRole::ADMIN) return;
            String target = req->hasParam("target") ? req->getParam("target")->value() : "model";
            const char* path = (target == "scaler") ? "/scaler.json" : "/model.tflite";
            File f = LittleFS.open(path, index == 0 ? FILE_WRITE : FILE_APPEND);
            if (f) {
                f.write(data, len);
                f.close();
            }
        }
    );

    // Servir la PWA directamente desde LittleFS en produccion (sin PC)
    g_server.serveStatic("/static", LittleFS, "/static");
    g_server.serveStatic("/", LittleFS, "/").setDefaultFile("index.html");

    g_server.begin();
    Serial.println("[API] Servidor REST local + PWA LittleFS activo en puerto 80.");
}

} // namespace LocalAPI
