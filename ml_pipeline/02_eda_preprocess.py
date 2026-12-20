"""
02_eda_preprocess.py
====================
Limpieza 100 % causal de señales de sensores, ingenieria de caracteristicas,
generacion de ventanas deslizantes (4 lecturas = 1 hora de historial) y
exportacion de parametros de escalado exactos a `firmware_esp32/include/scaler_params.h`.

Rutinas de limpieza implementadas (en `ml_pipeline/tflite_utils.py`):
1. Descarte de lecturas fuera de rango fisico (clamping/NaN).
2. Filtro Hampel causal (mediana sobre anillo pasado ventana=3) + Kalman 1D.
3. Recalculo causal del indice de evapotranspiracion (`ET_idx`) sobre señales limpias.
4. Codificacion ciclica de la hora local del dia (`hour_sin` / `hour_cos`).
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

from ml_pipeline.tflite_utils import (
    FEATURE_COLS,
    PHYSICAL_BOUNDS,
    WINDOW_SIZE,
    build_sliding_windows,
    clean_sensor_series,
    export_scaler_header,
    parse_sensor_timestamps,
)

__all__ = [
    "FEATURE_COLS",
    "PHYSICAL_BOUNDS",
    "WINDOW_SIZE",
    "build_sliding_windows",
    "clean_sensor_series",
    "export_scaler_header",
    "parse_sensor_timestamps",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    raw_path = PROJECT_ROOT / "data" / "raw" / "caracas_cilantro_raw.csv"
    truth_path = PROJECT_ROOT / "data" / "raw" / "caracas_cilantro_ground_truth.csv"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(raw_path)
    df_truth = pd.read_csv(truth_path)

    logger.info("Aplicando filtrado causal Hampel (ventana=3) + Kalman 1D...")
    df_clean = clean_sensor_series(df_raw)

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

    X, y_reg, y_cls = build_sliding_windows(df_clean, WINDOW_SIZE)

    # Division cronologica 70 % / 15 % / 15 %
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

    # Ajustar Z-score exclusivamente sobre entrenamiento
    flat_train = X_train_raw.reshape(-1, len(FEATURE_COLS))
    mean = flat_train.mean(axis=0).astype(np.float32)
    std = np.where(flat_train.std(axis=0) < 1e-6, 1.0, flat_train.std(axis=0)).astype(np.float32)

    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    y_reg_mean = float(y_reg_train.mean())
    y_reg_std = float(y_reg_train.std())

    np.savez_compressed(
        proc_dir / "dataset_windowed.npz",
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

    header_path = PROJECT_ROOT / "firmware_esp32" / "include" / "scaler_params.h"
    export_scaler_header(mean, std, y_reg_mean, y_reg_std, header_path)
    logger.info("Header C++ de escalado exportado en: %s", header_path)
    logger.info(
        "Preprocesamiento completado. Shapes -> Train: %s, Val: %s, Test: %s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )


if __name__ == "__main__":
    main()
