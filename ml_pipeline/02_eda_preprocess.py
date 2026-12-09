"""
02_eda_preprocess.py
====================
Limpieza de señales de sensores, ingenieria de caracteristicas, generacion de
ventanas deslizantes (4 lecturas = 1 hora de historial) y exportacion de
parametros de escalado exactos a `firmware_esp32/include/scaler_params.h`.

Rutinas de limpieza implementadas:
1. Descarte de lecturas fuera de rango fisico (clamping/NaN).
2. Filtro de mediana movil (ventana = 5) para suprimir picos espureos EMI/ADC.
3. Interpolacion lineal acotada (maximo 4 pasos) + rellenado de bordes.
4. Codificacion ciclica de la hora del dia (sin/cos).
5. Division cronologica (70 % train / 15 % val / 15 % test) sin fuga temporal.
6. Estandarizacion Z-score ajustada exclusivamente sobre el conjunto de entrenamiento.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.agronomy_physics import (
    CausalSensorFilter,
    compute_et_index,
    compute_solar_norm,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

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

# Rangos fisicos validos para el microclima del invernadero en Caracas
PHYSICAL_BOUNDS = {
    "soil_moisture_pct": (5.0, 98.0),
    "air_temp_c": (10.0, 48.0),
    "air_humidity_pct": (15.0, 100.0),
    "evapotranspiration_idx": (0.0, 2.5),
}


def clean_sensor_series(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica filtrado 100 % CAUSAL (sin muestras futuras t+1) identico al ejecutado
    en tiempo real por el ESP32 y el emulador:
      1. Descarte de valores fuera de rango fisico.
      2. Rechazo causal de picos espureos contra mediana de historial pasado + Kalman 1D.
      3. Recalculo causal de evapotranspiracion (ET_idx) sobre senales limpias.
    """
    df = df_raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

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

    raw_soil = df["soil_moisture_pct"].to_numpy(dtype=np.float64)
    raw_temp = df["air_temp_c"].to_numpy(dtype=np.float64)
    raw_hum = df["air_humidity_pct"].to_numpy(dtype=np.float64)
    t_since = df["time_since_last_irrigation_min"].to_numpy(dtype=np.float64)

    clean_soil = np.zeros_like(raw_soil)
    clean_temp = np.zeros_like(raw_temp)
    clean_hum = np.zeros_like(raw_hum)

    # Semillas iniciales seguras si la muestra 0 fuera NaN
    defaults = (64.0, 25.0, 70.0)
    for i in range(len(df)):
        # Permitir escalon positivo si hubo riego en este paso o el inmediatamente anterior (si hubo NaN en t=0)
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
    # Reconstruir ET_idx causalmente donde faltaba o habia pico termico
    et_raw = df["evapotranspiration_idx"].to_numpy(dtype=np.float64)
    solar_est = compute_solar_norm(hour_float.to_numpy(), cloud_cover=0.25)
    et_fallback = compute_et_index(clean_temp, clean_hum, solar_est)
    invalid_et = (
        np.isnan(et_raw)
        | (et_raw < PHYSICAL_BOUNDS["evapotranspiration_idx"][0])
        | (et_raw > PHYSICAL_BOUNDS["evapotranspiration_idx"][1])
    )
    et_clean = np.where(invalid_et, et_fallback, et_raw)
    df["evapotranspiration_idx"] = np.round(et_clean, 4)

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
    """
    features = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_reg_all = df["predicted_soil_moisture_60m"].to_numpy(dtype=np.float32)
    y_cls_all = df["irrigation_needed"].to_numpy(dtype=np.int32)

    n_samples = len(df) - window_size + 1
    X = np.zeros((n_samples, window_size, len(FEATURE_COLS)), dtype=np.float32)
    y_reg = np.zeros(n_samples, dtype=np.float32)
    y_cls = np.zeros(n_samples, dtype=np.int32)

    for i in range(n_samples):
        X[i] = features[i : i + window_size]
        y_reg[i] = y_reg_all[i + window_size - 1]
        y_cls[i] = y_cls_all[i + window_size - 1]

    return X, y_reg, y_cls


def export_scaler_header(
    mean: np.ndarray,
    std: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
    output_path: Path,
) -> None:
    """Exporta parametros exactos de escalado Z-score en C++17 para ESP32."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mean_str = ", ".join(f"{v:.6f}f" for v in mean)
    std_str = ", ".join(f"{v:.6f}f" for v in std)

    header = f"""#ifndef SCALER_PARAMS_H
#define SCALER_PARAMS_H

// ============================================================================
// Parametros de Normalizacion Z-Score (Generado por ml_pipeline/02_eda_preprocess.py)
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
    logger.info("Header C++ de escalado exportado en: %s", output_path)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "caracas_cilantro_raw.csv"
    truth_path = project_root / "data" / "raw" / "caracas_cilantro_ground_truth.csv"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(raw_path)
    df_truth = pd.read_csv(truth_path)

    logger.info("Aplicando limpieza de senales y filtro de mediana movil...")
    df_clean = clean_sensor_series(df_raw)

    # Evaluar mejora de limpieza contra ground truth
    raw_valid = df_raw["soil_moisture_pct"].notna()
    rmse_raw = float(
        np.sqrt(
            np.mean(
                (df_raw.loc[raw_valid, "soil_moisture_pct"] - df_truth.loc[raw_valid, "soil_moisture_pct"]) ** 2
            )
        )
    )
    rmse_clean = float(
        np.sqrt(np.mean((df_clean["soil_moisture_pct"] - df_truth["soil_moisture_pct"]) ** 2))
    )
    logger.info(
        "RMSE humedad suelo vs ground truth -> Crudo: %.3f %% | Limpio: %.3f %% (reduccion %.1f %%)",
        rmse_raw,
        rmse_clean,
        100.0 * (1.0 - rmse_clean / rmse_raw),
    )

    clean_csv_path = proc_dir / "caracas_cilantro_clean.csv"
    df_clean.to_csv(clean_csv_path, index=False)

    # Ventanas deslizantes
    X, y_reg, y_cls = build_sliding_windows(df_clean, WINDOW_SIZE)

    # Division cronologica 70% / 15% / 15%
    n_total = len(X)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    X_train_raw, y_reg_train, y_cls_train = X[:n_train], y_reg[:n_train], y_cls[:n_train]
    X_val_raw, y_reg_val, y_cls_val = (
        X[n_train : n_train + n_val],
        y_reg[n_train : n_train + n_val],
        y_cls[n_train : n_train + n_val],
    )
    X_test_raw, y_reg_test, y_cls_test = (
        X[n_train + n_val :],
        y_reg[n_train + n_val :],
        y_cls[n_train + n_val :],
    )

    # Ajustar Z-score solo en entrenamiento
    flat_train = X_train_raw.reshape(-1, len(FEATURE_COLS))
    mean = flat_train.mean(axis=0).astype(np.float32)
    std = np.where(flat_train.std(axis=0) < 1e-6, 1.0, flat_train.std(axis=0)).astype(np.float32)

    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    y_reg_mean = float(y_reg_train.mean())
    y_reg_std = float(y_reg_train.std())

    # Guardar tensores procesados
    npz_path = proc_dir / "dataset_windowed.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_reg_train=y_reg_train,
        y_cls_train=y_cls_train,
        X_val=X_val,
        y_reg_val=y_reg_val,
        y_cls_val=y_cls_val,
        X_test=X_test,
        y_reg_test=y_reg_test,
        y_cls_test=y_cls_test,
        mean=mean,
        std=std,
        y_reg_mean=np.array([y_reg_mean], dtype=np.float32),
        y_reg_std=np.array([y_reg_std], dtype=np.float32),
        feature_cols=np.array(FEATURE_COLS),
    )

    # Guardar metadatos JSON para el backend Python y simulador
    scaler_json = {
        "window_size": WINDOW_SIZE,
        "feature_cols": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "y_reg_mean": y_reg_mean,
        "y_reg_std": y_reg_std,
        "cleaning_rmse_raw": rmse_raw,
        "cleaning_rmse_clean": rmse_clean,
        "splits": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
    }
    (proc_dir / "scaler_params.json").write_text(json.dumps(scaler_json, indent=2), encoding="utf-8")

    # Exportar header C++ para ESP32
    header_path = project_root / "firmware_esp32" / "include" / "scaler_params.h"
    export_scaler_header(mean, std, y_reg_mean, y_reg_std, header_path)

    logger.info(
        "Preprocesamiento completado. Shapes -> Train: %s, Val: %s, Test: %s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )


if __name__ == "__main__":
    main()
