/**
 * @file tinyml_engine.cpp
 * @brief Motor de inferencia local Edge AI basado en TensorFlow Lite Micro (INT8).
 *        Gestiona la ventana deslizante de 4 lecturas, normalizacion Z-score
 *        exacta (scaler_params.h), cuantizacion INT8, Invoke() y latencia en us.
 */

#include "config.h"
#include "model_data.h"
#include "scaler_params.h"
#include "system_types.h"
#include <ArduinoJson.h>
#include <LittleFS.h>
#include <cmath>
#include <new>

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace TinyMLEngine {

namespace {
alignas(16) uint8_t g_tensor_arena[TFLM_TENSOR_ARENA_SIZE];
alignas(16) uint8_t g_dynamic_model_buf[40 * 1024];
size_t              g_dynamic_model_len = 0;
bool                g_using_dynamic_model = false;

// Parametros de normalizacion dinamicos (por defecto los de fabrica en scaler_params.h)
float g_feat_mean[TINYML_NUM_FEATURES];
float g_feat_std[TINYML_NUM_FEATURES];
float g_y_mean = TARGET_REG_MEAN;
float g_y_std  = TARGET_REG_STD;

// Buffer circular de ventana deslizante (4 pasos x 7 caracteristicas)
float g_window[TINYML_WINDOW_SIZE][TINYML_NUM_FEATURES];
int   g_window_filled = 0;
bool  g_ready = false;

alignas(16) uint8_t g_interpreter_storage[sizeof(tflite::MicroInterpreter)];

tflite::MicroErrorReporter g_micro_error_reporter;
tflite::AllOpsResolver     g_resolver;
const tflite::Model*       g_model       = nullptr;
tflite::MicroInterpreter*  g_interpreter = nullptr;
TfLiteTensor*              g_input       = nullptr;
TfLiteTensor*              g_output_reg  = nullptr;
TfLiteTensor*              g_output_cls  = nullptr;

void loadDefaultScaler() {
    for (int i = 0; i < TINYML_NUM_FEATURES; ++i) {
        g_feat_mean[i] = FEATURE_MEAN[i];
        g_feat_std[i]  = FEATURE_STD[i];
    }
    g_y_mean = TARGET_REG_MEAN;
    g_y_std  = TARGET_REG_STD;
}

bool tryLoadScalerFromLittleFS() {
    if (!LittleFS.exists("/scaler.json")) return false;
    File f = LittleFS.open("/scaler.json", FILE_READ);
    if (!f) return false;
    JsonDocument doc;
    DeserializationError err = deserializeJson(doc, f);
    f.close();
    if (err || !doc["mean"].is<JsonArray>() || !doc["std"].is<JsonArray>()) return false;
    if (doc["mean"].size() != TINYML_NUM_FEATURES || doc["std"].size() != TINYML_NUM_FEATURES) return false;
    for (int i = 0; i < TINYML_NUM_FEATURES; ++i) {
        g_feat_mean[i] = doc["mean"][i].as<float>();
        g_feat_std[i]  = fmaxf(1e-6f, doc["std"][i].as<float>());
    }
    g_y_mean = doc["y_reg_mean"] | TARGET_REG_MEAN;
    g_y_std  = fmaxf(1e-3f, doc["y_reg_std"] | TARGET_REG_STD);
    Serial.println("[TINYML] Escalador Z-Score cargado dinamicamente desde /scaler.json.");
    return true;
}

bool initInterpreterFromBuffer(const uint8_t* model_ptr, size_t model_len, const char* source_label) {
    const tflite::Model* candidate = tflite::GetModel(model_ptr);
    if (!candidate || candidate->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("[TINYML] ERROR: Esquema TFLM incompatible en %s.\n", source_label);
        return false;
    }
    g_model = candidate;
    g_interpreter = new (g_interpreter_storage) tflite::MicroInterpreter(
        g_model, g_resolver, g_tensor_arena, TFLM_TENSOR_ARENA_SIZE, &g_micro_error_reporter
    );
    if (g_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("[TINYML] ERROR: AllocateTensors() fallo.");
        return false;
    }
    g_input = g_interpreter->input(0);
    g_output_reg = nullptr;
    g_output_cls = nullptr;
    for (size_t i = 0; i < g_interpreter->outputs_size(); ++i) {
        TfLiteTensor* out = g_interpreter->output(i);
        int last_dim = out->dims->data[out->dims->size - 1];
        if (last_dim == 1) g_output_reg = out;
        else if (last_dim == TINYML_NUM_CLASSES) g_output_cls = out;
    }
    if (!g_input || !g_output_reg || !g_output_cls) {
        Serial.println("[TINYML] ERROR: Tensores de entrada/salida no encontrados.");
        return false;
    }
    g_ready = true;
    g_window_filled = 0;
    Serial.printf("[TINYML] Modelo INT8 cargado desde %s (%u bytes, %u bytes Arena).\n",
                  source_label, static_cast<unsigned int>(model_len),
                  static_cast<unsigned int>(g_interpreter->arena_used_bytes()));
    return true;
}

int8_t quantizeFloatToInt8(float val, float scale, int32_t zero_point) {
    int32_t q = static_cast<int32_t>(lroundf(val / scale)) + zero_point;
    if (q < -128) q = -128;
    if (q > 127)  q = 127;
    return static_cast<int8_t>(q);
}

float dequantizeInt8ToFloat(int8_t q, float scale, int32_t zero_point) {
    return (static_cast<float>(q) - static_cast<float>(zero_point)) * scale;
}
} // namespace

bool reloadFromLittleFS() {
    g_using_dynamic_model = false;
    loadDefaultScaler();
    tryLoadScalerFromLittleFS();
    if (LittleFS.exists("/model.tflite")) {
        File f = LittleFS.open("/model.tflite", FILE_READ);
        if (f && f.size() > 100 && f.size() <= sizeof(g_dynamic_model_buf)) {
            g_dynamic_model_len = f.read(g_dynamic_model_buf, f.size());
            f.close();
            if (initInterpreterFromBuffer(g_dynamic_model_buf, g_dynamic_model_len, "/model.tflite (LittleFS)")) {
                g_using_dynamic_model = true;
                return true;
            }
        } else if (f) {
            f.close();
        }
        // Si el archivo subido es invalido o excede 40 KB, limpiarlo y restaurar modelo de fabrica
        LittleFS.remove("/model.tflite");
        g_dynamic_model_len = 0;
    }
    loadDefaultScaler();
    return initInterpreterFromBuffer(g_tinyml_model_data, g_tinyml_model_data_len, "model_data.h (Fabrica)");
}

bool isUsingDynamicModel() {
    return g_using_dynamic_model;
}

size_t activeModelBytes() {
    return g_using_dynamic_model ? g_dynamic_model_len : g_tinyml_model_data_len;
}

bool begin() {
    return reloadFromLittleFS();
}

bool pushReading(const SensorReading& r, float time_since_irr_min) {
    if (!r.valid) return false;

    // Desplazar ventana FIFO
    if (g_window_filled == TINYML_WINDOW_SIZE) {
        for (int t = 0; t < TINYML_WINDOW_SIZE - 1; ++t) {
            for (int f = 0; f < TINYML_NUM_FEATURES; ++f) {
                g_window[t][f] = g_window[t + 1][f];
            }
        }
    }
    int slot = (g_window_filled < TINYML_WINDOW_SIZE) ? g_window_filled++ : (TINYML_WINDOW_SIZE - 1);

    float hour_local = epochToLocalHourCaracas(r.epoch_utc);
    float h_sin = sinf(2.0f * PI * hour_local / 24.0f);
    float h_cos = cosf(2.0f * PI * hour_local / 24.0f);

    float raw_vec[TINYML_NUM_FEATURES] = {
        r.soil_moisture_pct,
        r.air_temp_c,
        r.air_humidity_pct,
        r.evapotranspiration_idx,
        fminf(2880.0f, fmaxf(0.0f, time_since_irr_min)),
        h_sin,
        h_cos
    };

    for (int f = 0; f < TINYML_NUM_FEATURES; ++f) {
        g_window[slot][f] = (raw_vec[f] - g_feat_mean[f]) / g_feat_std[f];
    }
    return isWindowReady();
}

bool isWindowReady() {
    return g_ready && (g_window_filled >= TINYML_WINDOW_SIZE);
}

size_t arenaUsedBytes() {
    return g_interpreter ? g_interpreter->arena_used_bytes() : 0;
}

TinyMLPrediction runInference() {
    TinyMLPrediction pred{};
    pred.valid = false;
    if (!isWindowReady()) return pred;

    const float in_scale = g_input->params.scale;
    const int32_t in_zp  = g_input->params.zero_point;

    // Llenar tensor de entrada cuantizado INT8 (shape: 1 x 4 x 7)
    int idx = 0;
    for (int t = 0; t < TINYML_WINDOW_SIZE; ++t) {
        for (int f = 0; f < TINYML_NUM_FEATURES; ++f) {
            if (g_input->type == kTfLiteInt8) {
                g_input->data.int8[idx++] = quantizeFloatToInt8(g_window[t][f], in_scale, in_zp);
            } else {
                g_input->data.f[idx++] = g_window[t][f];
            }
        }
    }

    uint32_t t0_us = micros();
    TfLiteStatus status = g_interpreter->Invoke();
    pred.latency_us = micros() - t0_us;

    if (status != kTfLiteOk) {
        Serial.println("[TINYML] ERROR: Invoke() fallo durante inferencia.");
        return pred;
    }

    // Descuantizar cabeza de regresion (+60 min)
    float reg_norm = (g_output_reg->type == kTfLiteInt8)
        ? dequantizeInt8ToFloat(g_output_reg->data.int8[0], g_output_reg->params.scale, g_output_reg->params.zero_point)
        : g_output_reg->data.f[0];
    pred.predicted_soil_60m = fmaxf(15.0f, fminf(90.0f, (reg_norm * g_y_std) + g_y_mean));

    // Descuantizar cabeza de clasificacion (3 clases)
    int best_cls = 0;
    float best_prob = -1e9f;
    for (int c = 0; c < TINYML_NUM_CLASSES; ++c) {
        float prob = (g_output_cls->type == kTfLiteInt8)
            ? dequantizeInt8ToFloat(g_output_cls->data.int8[c], g_output_cls->params.scale, g_output_cls->params.zero_point)
            : g_output_cls->data.f[c];
        pred.class_probs[c] = prob;
        if (prob > best_prob) {
            best_prob = prob;
            best_cls = c;
        }
    }

    pred.decision = static_cast<IrrigationClass>(best_cls);
    pred.valid = true;
    return pred;
}

} // namespace TinyMLEngine
