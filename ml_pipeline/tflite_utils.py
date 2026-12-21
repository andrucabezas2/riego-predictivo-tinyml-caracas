"""
tflite_utils.py
===============
Nucleo compartido y ligero del pipeline TinyML (principio DRY):
  - Contrato unico de ventana temporal (`WINDOW_SIZE`, `FEATURE_COLS`, `PHYSICAL_BOUNDS`).
  - Limpieza causal de series temporales (`parse_sensor_timestamps`, `clean_sensor_series`)
    y generacion de ventanas deslizantes (`build_sliding_windows`).
  - Constructores de arquitecturas multitarea Keras (`build_mlp_model`, `build_cnn1d_model`,
    `build_lstm_model`).
  - Conversion post-entrenamiento a TFLite Float32 e INT8 (`convert_keras_to_tflite`),
    inferencia/metricas unificadas (`run_tflite_predictions`, `compute_tflite_metrics`)
    y exportacion de headers C++17 para ESP32 (`export_scaler_header`, `export_model_c_header`).
"""

from __future__ import annotations

from datetime import timedelta, timezone
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ml_pipeline.agronomy_physics import (
    CausalSensorFilter,
    compute_et_index,
    compute_solar_norm,
)

CARACAS_TZ = timezone(timedelta(hours=-4))
WINDOW_SIZE = 4  # 4 lecturas * 15 min = 1 hora de historial

FEATURE_COLS = [
    "soil_moisture_pct",
    "air_temp_c",
    "air_humidity_pct",
    "evapotranspiration_idx",
    "time_since_last_irrigation_min",
    "hour_sin",
    "hour_cos",
]

PHYSICAL_BOUNDS = {
    "soil_moisture_pct": (5.0, 98.0),
    "air_temp_c": (10.0, 48.0),
    "air_humidity_pct": (15.0, 100.0),
    "evapotranspiration_idx": (0.0, 2.5),
}


# ----------------------------------------------------------------------
# 1. Parseo de Fechas, Filtrado Causal y Ventanas Deslizantes
# ----------------------------------------------------------------------
def parse_sensor_timestamps(ts_col: pd.Series) -> pd.Series:
    """
    Normaliza timestamps provenientes de CSV, SQLite o ESP32 (ISO-8601 con/sin zona
    horaria o enteros Unix en segundos/milisegundos) a datetime64 local sin tz.
    """
    if pd.api.types.is_datetime64_any_dtype(ts_col):
        return ts_col.dt.tz_convert(CARACAS_TZ).dt.tz_localize(None) if ts_col.dt.tz is not None else ts_col

    numeric = pd.to_numeric(ts_col, errors="coerce")
    if len(numeric) > 0 and numeric.notna().all():
        unit = "ms" if float(numeric.median()) > 1e11 else "s"
        return pd.to_datetime(numeric, unit=unit)

    parsed = pd.to_datetime(ts_col, format="mixed")
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        return pd.to_datetime(ts_col, format="mixed", utc=True).dt.tz_convert(CARACAS_TZ).dt.tz_localize(None)
    if parsed.dt.tz is not None:
        return parsed.dt.tz_convert(CARACAS_TZ).dt.tz_localize(None)
    return parsed


def _derive_minutes_since_irrigation(df: pd.DataFrame) -> np.ndarray:
    """Obtiene o reconstruye causalmente los minutos desde el ultimo riego."""
    if "time_since_last_irrigation_min" in df.columns:
        series = pd.to_numeric(df["time_since_last_irrigation_min"], errors="coerce").fillna(90.0)
        return series.to_numpy(dtype=np.float64)
    if "valve_open" in df.columns:
        vals = np.zeros(len(df), dtype=np.float64)
        mins = 90.0
        for idx, v_open in enumerate(df["valve_open"].to_numpy()):
            mins = 0.0 if bool(v_open) else min(2880.0, mins + 15.0)
            vals[idx] = mins
        return vals
    return np.full(len(df), 90.0, dtype=np.float64)


def clean_sensor_series(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica filtrado 100 % CAUSAL (sin muestras futuras t+1) identico al ejecutado
    en tiempo real por el ESP32 y el emulador:
      1. Descarte de valores fuera de rango fisico.
      2. Rechazo causal Hampel (mediana de anillo pasado ventana=3) + Kalman 1D.
      3. Recalculo causal de evapotranspiracion (ET_idx) sobre senales limpias.
    """
    df = df_raw.copy()
    df["timestamp"] = parse_sensor_timestamps(df["timestamp"])

    soil_filter = CausalSensorFilter(
        low_bound=PHYSICAL_BOUNDS["soil_moisture_pct"][0],
        high_bound=PHYSICAL_BOUNDS["soil_moisture_pct"][1],
        spike_threshold=6.5,
        q=0.08,
        r=0.45,
    )
    temp_filter = CausalSensorFilter(
        low_bound=PHYSICAL_BOUNDS["air_temp_c"][0],
        high_bound=PHYSICAL_BOUNDS["air_temp_c"][1],
        spike_threshold=4.5,
        q=0.06,
        r=0.35,
    )
    hum_filter = CausalSensorFilter(
        low_bound=PHYSICAL_BOUNDS["air_humidity_pct"][0],
        high_bound=PHYSICAL_BOUNDS["air_humidity_pct"][1],
        spike_threshold=7.0,
        q=0.10,
        r=0.55,
    )

    raw_soil = pd.to_numeric(df["soil_moisture_pct"], errors="coerce").to_numpy(dtype=np.float64)
    raw_temp = pd.to_numeric(df["air_temp_c"], errors="coerce").to_numpy(dtype=np.float64)
    raw_hum = pd.to_numeric(df["air_humidity_pct"], errors="coerce").to_numpy(dtype=np.float64)
    t_since = _derive_minutes_since_irrigation(df)
    df["time_since_last_irrigation_min"] = np.round(t_since, 1)

    clean_soil = np.zeros_like(raw_soil)
    clean_temp = np.zeros_like(raw_temp)
    clean_hum = np.zeros_like(raw_hum)

    defaults = (64.0, 25.0, 70.0)
    for i in range(len(df)):
        just_irrigated = t_since[i] <= 15.0
        s_val, s_ok = soil_filter.update(raw_soil[i], allow_step_jump=just_irrigated)
        t_val, t_ok = temp_filter.update(raw_temp[i], allow_step_jump=False)
        h_val, h_ok = hum_filter.update(raw_hum[i], allow_step_jump=False)

        clean_soil[i] = s_val if s_ok else (clean_soil[i - 1] if i > 0 else defaults[0])
        clean_temp[i] = t_val if t_ok else (clean_temp[i - 1] if i > 0 else defaults[1])
        clean_hum[i] = h_val if h_ok else (clean_hum[i - 1] if i > 0 else defaults[2])

    df["soil_moisture_pct"] = np.round(clean_soil, 3)
    df["air_temp_c"] = np.round(clean_temp, 3)
    df["air_humidity_pct"] = np.round(clean_hum, 3)

    hour_float = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    if "evapotranspiration_idx" in df.columns:
        et_raw = pd.to_numeric(df["evapotranspiration_idx"], errors="coerce").to_numpy(dtype=np.float64)
    elif "et_idx" in df.columns:
        et_raw = pd.to_numeric(df["et_idx"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        et_raw = np.full(len(df), np.nan, dtype=np.float64)

    solar_est = compute_solar_norm(hour_float.to_numpy(), cloud_cover=0.25)
    et_fallback = compute_et_index(clean_temp, clean_hum, solar_est)
    invalid_et = (
        np.isnan(et_raw)
        | (et_raw < PHYSICAL_BOUNDS["evapotranspiration_idx"][0])
        | (et_raw > PHYSICAL_BOUNDS["evapotranspiration_idx"][1])
    )
    df["evapotranspiration_idx"] = np.round(np.where(invalid_et, et_fallback, et_raw), 4)
    df["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)
    return df


def build_sliding_windows(
    df: pd.DataFrame, window_size: int = WINDOW_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construye tensores 3D de ventanas deslizantes:
      X: (N, window_size, num_features)
      y_reg: (N,) -> predicted_soil_moisture_60m
      y_cls: (N,) -> irrigation_needed (0, 1, 2)
    Si existe columna `timestamp`, descarta ventanas que crucen cortes electricos
    o huecos temporales largos (> 25 min promedio por paso).
    """
    if len(df) < window_size:
        empty_x = np.zeros((0, window_size, len(FEATURE_COLS)), dtype=np.float32)
        return empty_x, np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    features = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_reg_all = df["predicted_soil_moisture_60m"].to_numpy(dtype=np.float32)
    y_cls_all = df["irrigation_needed"].to_numpy(dtype=np.int32)

    n_candidates = len(df) - window_size + 1
    valid_mask = np.ones(n_candidates, dtype=bool)
    if "timestamp" in df.columns and n_candidates > 0:
        ts = parse_sensor_timestamps(df["timestamp"]).reset_index(drop=True)
        spans = (ts.iloc[window_size - 1 :].to_numpy() - ts.iloc[:n_candidates].to_numpy())
        max_span = np.timedelta64(25 * max(1, window_size - 1), "m")
        valid_mask = (spans >= np.timedelta64(0, "m")) & (spans <= max_span)

    valid_indices = np.flatnonzero(valid_mask)
    n_samples = len(valid_indices)
    X = np.zeros((n_samples, window_size, len(FEATURE_COLS)), dtype=np.float32)
    y_reg = np.zeros(n_samples, dtype=np.float32)
    y_cls = np.zeros(n_samples, dtype=np.int32)

    for out_idx, i in enumerate(valid_indices):
        X[out_idx] = features[i : i + window_size]
        y_reg[out_idx] = y_reg_all[i + window_size - 1]
        y_cls[out_idx] = y_cls_all[i + window_size - 1]

    return X, y_reg, y_cls


# ----------------------------------------------------------------------
# 2. Arquitecturas Multitarea Keras para TinyML
# ----------------------------------------------------------------------
def build_mlp_model(input_shape: tuple[int, int]) -> keras.Model:
    """Arquitectura MLP compacta 100 % compatible con TFLM INT8 (< 15 KB)."""
    inputs = keras.Input(shape=input_shape, name="sensor_window")
    x = layers.Flatten(name="flatten")(inputs)
    x = layers.Dense(32, activation="relu", name="dense_1")(x)
    x = layers.Dense(20, activation="relu", name="dense_2")(x)

    reg_out = layers.Dense(1, activation="linear", name="moisture_pred")(x)
    cls_out = layers.Dense(3, activation="softmax", name="irrigation_cls")(x)
    return keras.Model(inputs=inputs, outputs=[reg_out, cls_out], name="TinyML_MLP")


def build_cnn1d_model(input_shape: tuple[int, int]) -> keras.Model:
    """Arquitectura 1D-CNN compacta para patrones temporales de 4 pasos."""
    inputs = keras.Input(shape=input_shape, name="sensor_window")
    x = layers.Conv1D(16, kernel_size=2, activation="relu", padding="valid", name="conv1d_1")(inputs)
    x = layers.Conv1D(16, kernel_size=2, activation="relu", padding="valid", name="conv1d_2")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(16, activation="relu", name="dense_1")(x)

    reg_out = layers.Dense(1, activation="linear", name="moisture_pred")(x)
    cls_out = layers.Dense(3, activation="softmax", name="irrigation_cls")(x)
    return keras.Model(inputs=inputs, outputs=[reg_out, cls_out], name="TinyML_Conv1D")


def build_lstm_model(input_shape: tuple[int, int]) -> keras.Model:
    """Arquitectura LSTM compacta de referencia academica."""
    inputs = keras.Input(shape=input_shape, name="sensor_window")
    x = layers.LSTM(16, name="lstm_1")(inputs)
    x = layers.Dense(16, activation="relu", name="dense_1")(x)

    reg_out = layers.Dense(1, activation="linear", name="moisture_pred")(x)
    cls_out = layers.Dense(3, activation="softmax", name="irrigation_cls")(x)
    return keras.Model(inputs=inputs, outputs=[reg_out, cls_out], name="TinyML_LSTM")


# ----------------------------------------------------------------------
# 3. Cuantizacion TFLite INT8, Inferencia Unificada y Exportadores C++17
# ----------------------------------------------------------------------
def convert_keras_to_tflite(
    model: keras.Model, X_train_calib: np.ndarray, num_calib_samples: int = 400
) -> tuple[bytes, bytes]:
    """Convierte un modelo Keras a (tflite_fp32_bytes, tflite_int8_bytes) con calibracion real."""
    tflite_fp32 = tf.lite.TFLiteConverter.from_keras_model(model).convert()

    n_calib = min(num_calib_samples, len(X_train_calib))
    indices = np.linspace(0, len(X_train_calib) - 1, n_calib, dtype=int)

    def representative_dataset():
        for idx in indices:
            yield [X_train_calib[idx : idx + 1].astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    tflite_int8 = conv_int8.convert()
    return tflite_fp32, tflite_int8


def run_tflite_predictions(
    model_source: Path | bytes,
    X_eval: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Ejecuta inferencia muestra a muestra en TFLite (FP32 o INT8) desde ruta o bytes.
    Retorna (preds_reg, preds_cls, avg_latency_ms).
    """
    if isinstance(model_source, (bytes, bytearray)):
        interpreter = tf.lite.Interpreter(model_content=bytes(model_source))
    else:
        interpreter = tf.lite.Interpreter(model_path=str(model_source))
    interpreter.allocate_tensors()

    in_det = interpreter.get_input_details()[0]
    out_dets = interpreter.get_output_details()
    reg_det = next(d for d in out_dets if d["shape"][-1] == 1)
    cls_det = next(d for d in out_dets if d["shape"][-1] == 3)

    in_scale, in_zp = in_det["quantization"]
    reg_scale, reg_zp = reg_det["quantization"]
    cls_scale, cls_zp = cls_det["quantization"]

    preds_reg = np.zeros(len(X_eval), dtype=np.float32)
    preds_cls = np.zeros(len(X_eval), dtype=np.int32)

    t0 = time.perf_counter()
    for i in range(len(X_eval)):
        sample = X_eval[i : i + 1].astype(np.float32)
        if in_det["dtype"] == np.int8:
            q_in = np.clip(np.round(sample / in_scale + in_zp), -128, 127).astype(np.int8)
            interpreter.set_tensor(in_det["index"], q_in)
        else:
            interpreter.set_tensor(in_det["index"], sample)

        interpreter.invoke()

        raw_reg = interpreter.get_tensor(reg_det["index"])[0][0]
        raw_cls = interpreter.get_tensor(cls_det["index"])[0]

        reg_norm = (float(raw_reg) - reg_zp) * reg_scale if reg_det["dtype"] == np.int8 else float(raw_reg)
        cls_probs = (
            (raw_cls.astype(np.float32) - cls_zp) * cls_scale
            if cls_det["dtype"] == np.int8
            else raw_cls.astype(np.float32)
        )
        preds_reg[i] = reg_norm * y_reg_std + y_reg_mean
        preds_cls[i] = int(np.argmax(cls_probs))

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_eval))
    return preds_reg, preds_cls, elapsed_ms


def evaluate_tflite_bytes(
    tflite_bytes: bytes,
    X_eval: np.ndarray,
    y_reg_eval: np.ndarray,
    y_cls_eval: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
) -> dict[str, Any]:
    """Evalua un binario TFLite y retorna todas las metricas de regresion y clasificacion."""
    preds_reg, preds_cls, elapsed_ms = run_tflite_predictions(
        tflite_bytes, X_eval, y_reg_mean, y_reg_std
    )
    per_cls_recall = recall_score(
        y_cls_eval, preds_cls, labels=[0, 1, 2], average=None, zero_division=1
    )
    return {
        "size_bytes": len(tflite_bytes),
        "size_kb": round(len(tflite_bytes) / 1024.0, 2),
        "rmse_pct": round(float(np.sqrt(mean_squared_error(y_reg_eval, preds_reg))), 4),
        "mae_pct": round(float(mean_absolute_error(y_reg_eval, preds_reg)), 4),
        "r2": round(float(r2_score(y_reg_eval, preds_reg)), 4),
        "accuracy": round(float(accuracy_score(y_cls_eval, preds_cls)), 4),
        "f1_macro": round(float(f1_score(y_cls_eval, preds_cls, average="macro", zero_division=0)), 4),
        "recall_cls1": round(float(per_cls_recall[1]), 4),
        "recall_cls2": round(float(per_cls_recall[2]), 4),
        "support_cls2": int(np.sum(y_cls_eval == 2)),
        "test_samples": int(len(X_eval)),
        "host_latency_ms": round(elapsed_ms, 4),
    }


def export_scaler_header(
    mean: np.ndarray,
    std: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
    output_path: Path,
) -> None:
    """Exporta parametros exactos de escalado Z-score en C++17 para ESP32 (`scaler_params.h`)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mean_str = ", ".join(f"{v:.6f}f" for v in mean)
    std_str = ", ".join(f"{v:.6f}f" for v in std)

    header = f"""#ifndef SCALER_PARAMS_H
#define SCALER_PARAMS_H

// ============================================================================
// Parametros de Normalizacion Z-Score (Generado por ml_pipeline)
// Garantiza transformacion matematica identica entre Python y ESP32 (C++17)
// ============================================================================

constexpr int TINYML_WINDOW_SIZE = {WINDOW_SIZE};
constexpr int TINYML_NUM_FEATURES = {len(FEATURE_COLS)};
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

static const float FEATURE_MEAN[TINYML_NUM_FEATURES] = {{
    {mean_str}
}};

static const float FEATURE_STD[TINYML_NUM_FEATURES] = {{
    {std_str}
}};

// Parametros para desnormalizar la salida de regresion (humedad proyectada a +60 min)
constexpr float TARGET_REG_MEAN = {y_reg_mean:.6f}f;
constexpr float TARGET_REG_STD  = {y_reg_std:.6f}f;

inline float normalize_feature(float raw_value, int feature_idx) {{
    return (raw_value - FEATURE_MEAN[feature_idx]) / FEATURE_STD[feature_idx];
}}

inline float denormalize_moisture_pred(float norm_value) {{
    return (norm_value * TARGET_REG_STD) + TARGET_REG_MEAN;
}}

#endif // SCALER_PARAMS_H
"""
    output_path.write_text(header, encoding="utf-8")


def export_model_c_header(
    tflite_bytes: bytes, output_path: Path, model_name: str = "TinyML_MLP"
) -> None:
    """Convierte el binario .tflite en `firmware_esp32/include/model_data.h`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hex_lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[i : i + 12]
        hex_lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk))
    array_body = ",\n".join(hex_lines)

    header = f"""#ifndef MODEL_DATA_H
#define MODEL_DATA_H

// ============================================================================
// Modelo TinyML Cuantizado INT8 ({model_name})
// Generado automaticamente por ml_pipeline
// Tamano en Flash: {len(tflite_bytes)} bytes ({len(tflite_bytes) / 1024.0:.2f} KB)
// ============================================================================

#include <cstdint>

alignas(16) const unsigned char g_tinyml_model_data[] = {{
{array_body}
}};

const unsigned int g_tinyml_model_data_len = {len(tflite_bytes)};

#endif // MODEL_DATA_H
"""
    output_path.write_text(header, encoding="utf-8")
