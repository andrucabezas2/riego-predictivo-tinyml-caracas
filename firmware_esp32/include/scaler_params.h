#ifndef SCALER_PARAMS_H
#define SCALER_PARAMS_H

// ============================================================================
// Parametros de Normalizacion Z-Score (Generado por ml_pipeline/02_eda_preprocess.py)
// Garantiza transformacion matematica identica entre Python y ESP32 (C++17)
// ============================================================================

constexpr int TINYML_WINDOW_SIZE = 4;
constexpr int TINYML_NUM_FEATURES = 7;
constexpr int TINYML_INPUT_SIZE = TINYML_WINDOW_SIZE * TINYML_NUM_FEATURES;
constexpr int TINYML_NUM_CLASSES = 3;

// Indices de caracteristicas por paso temporal:
// 0: soil_moisture_pct
// 1: air_temp_c
// 2: air_humidity_pct
// 3: evapotranspiration_idx
// 4: time_since_last_irrigation_min
// 5: hour_sin
// 6: hour_cos

static const float FEATURE_MEAN[TINYML_NUM_FEATURES] = {
    57.365173f, 25.591501f, 73.431763f, 0.622521f, 452.666260f, 0.000016f, -0.000494f
};

static const float FEATURE_STD[TINYML_NUM_FEATURES] = {
    6.686391f, 4.484194f, 12.114762f, 0.437575f, 332.124390f, 0.707279f, 0.706944f
};

// Parametros para desnormalizar la salida de regresion (humedad proyectada a +60 min)
constexpr float TARGET_REG_MEAN = 55.290611f;
constexpr float TARGET_REG_STD  = 6.561868f;

inline float normalize_feature(float raw_value, int feature_idx) {
    return (raw_value - FEATURE_MEAN[feature_idx]) / FEATURE_STD[feature_idx];
}

inline float denormalize_moisture_pred(float norm_value) {
    return (norm_value * TARGET_REG_STD) + TARGET_REG_MEAN;
}

#endif // SCALER_PARAMS_H
