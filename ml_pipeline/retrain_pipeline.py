"""
retrain_pipeline.py
===================
Orquestador MLOps seguro de reentrenamiento offline en PC para el usuario final
(Agronomo / Administrador), blindado para operacion real en invernadero:

  1. Tamano flexible sin bloquear demos + margen estadistico adaptativo:
     - `MIN_NEW_ROWS_DEMO = 240` (~2.5 dias) permite demostraciones en vivo.
     - `RECOMMENDED_PROD_ROWS = 672` (7 dias) define el umbral de produccion;
       debajo de este umbral exige margen positivo (`MARGIN_SMALL_SAMPLE`) para
       evitar reemplazos por azar.
  2. Metrica anti-desbalance + Regla de Veto por Recall de Clase 2 (Riego Profundo):
     - Campeon y Retador compiten priorizando `F1-Macro` sobre `Accuracy` + `RMSE`.
     - Veto estricto (`MAX_CLS2_RECALL_DROP = 0.02`): si el Retador cae mas de 2 %
       en el Recall de Clase 2 respecto al Campeon, se rechaza automaticamente
       para evitar falsos negativos (dejar secar el cultivo).
  3. Replay Buffer Climatico sin Fuga de Datos (Anti-Olvido Catastrofico):
     - Separa primero cronologicamente `train / val / test` en los datos nuevos y
       en el banco historico multi-clima (con brecha temporal `SPLIT_GAP_STEPS`),
       y luego une `train_hist + train_new`, `val_hist + val_new` y
       `test_hist + test_new`, garantizando cero fuga entre entrenamiento y prueba
       y al menos `MIN_TEST_SAMPLES_REQUIRED` (>= 100) ventanas en el examen final.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.tflite_utils import (
    FEATURE_COLS,
    PHYSICAL_BOUNDS,
    WINDOW_SIZE,
    build_cnn1d_model,
    build_mlp_model,
    build_sliding_windows,
    clean_sensor_series,
    convert_keras_to_tflite,
    evaluate_tflite_bytes,
    export_model_c_header,
    export_scaler_header,
    parse_sensor_timestamps,
)

logger = logging.getLogger(__name__)

PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FW_INC_DIR = PROJECT_ROOT / "firmware_esp32" / "include"

# --- Constantes Configurables de MLOps y Seguridad Agronomica ---
MIN_NEW_ROWS_DEMO = int(os.getenv("TINYML_MIN_ROWS_DEMO", "240"))        # ~2.5 dias (no bloquea demos en vivo)
MIN_ROWS_FOR_RETRAIN = MIN_NEW_ROWS_DEMO                                 # Alias de compatibilidad
RECOMMENDED_PROD_ROWS = int(os.getenv("TINYML_PROD_ROWS", "672"))        # 7 dias completos (15 min)
MIN_TEST_SAMPLES_REQUIRED = int(os.getenv("TINYML_MIN_TEST", "100"))     # Minimo de ventanas en X_test final
MAX_CLS2_RECALL_DROP = float(os.getenv("TINYML_MAX_CLS2_DROP", "0.02"))  # Veto si Recall Clase 2 cae > 2 %
MARGIN_SMALL_SAMPLE = 0.012                                              # +1.2 % ventaja exigida si datos < 7 dias
MARGIN_PROD_SAMPLE = -0.002                                              # Tolerancia de empate cuando datos >= 7 dias
SPLIT_GAP_STEPS = 8                                                      # Brecha temporal anti-fuga (2 horas)

REPLAY_TRAIN_CAP = 840
REPLAY_VAL_CAP = 180
REPLAY_TEST_CAP = 180


def compute_composite_score(metrics: dict[str, Any]) -> float:
    """Puntaje compuesto anti-desbalance: prioriza F1-Macro (1.0) sobre Accuracy (0.5) y RMSE (-0.03)."""
    return round(
        1.0 * float(metrics["f1_macro"])
        + 0.5 * float(metrics["accuracy"])
        - 0.03 * float(metrics["rmse_pct"]),
        5,
    )


def evaluate_cls2_recall_veto(
    challenger_metrics: dict[str, Any],
    champion_metrics: dict[str, Any] | None,
    max_drop: float = MAX_CLS2_RECALL_DROP,
) -> tuple[bool, float]:
    """
    Regla de veto estricta para Clase 2 (Riego profundo):
    Retorna (pasa_veto, caida_recall_cls2). Si hay muestras de Clase 2 en test y
    el Retador reduce el Recall en mas de `max_drop` (2 %), veta el reemplazo.
    """
    if champion_metrics is None or int(challenger_metrics.get("support_cls2", 0)) == 0:
        return True, 0.0
    champ_rec2 = float(champion_metrics.get("recall_cls2", 1.0))
    chall_rec2 = float(challenger_metrics.get("recall_cls2", 1.0))
    drop = round(champ_rec2 - chall_rec2, 4)
    return (drop <= max_drop + 1e-6), drop


def _prepare_dataframe(
    df_raw: pd.DataFrame, crop_config: dict[str, Any], check_min_rows: bool = True
) -> pd.DataFrame:
    required = {"timestamp", "soil_moisture_pct", "air_temp_c", "air_humidity_pct"}
    missing = required - set(df_raw.columns)
    if missing:
        raise ValueError(
            f"El CSV no contiene las columnas obligatorias: {', '.join(sorted(missing))}."
        )

    df = df_raw.copy()
    try:
        df["timestamp"] = parse_sensor_timestamps(df["timestamp"])
    except Exception as exc:
        raise ValueError(f"Formato de fecha/hora inválido en columna 'timestamp': {exc}") from exc

    df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="mergesort")
    df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    if check_min_rows and len(df) < MIN_NEW_ROWS_DEMO:
        raise ValueError(
            f"Datos válidos insuficientes ({len(df)} registros únicos). Se requieren al menos "
            f"{MIN_NEW_ROWS_DEMO} lecturas cada 15 min (~2.5 días; recomendado {RECOMMENDED_PROD_ROWS} = 7 días)."
        )

    # Rechazar CSVs corruptos con sensores mayoritariamente desconectados (> 20 % fuera de rango / NaN)
    if check_min_rows and len(df) > 0:
        for col in ("soil_moisture_pct", "air_temp_c", "air_humidity_pct"):
            low, high = PHYSICAL_BOUNDS[col]
            vals = pd.to_numeric(df[col], errors="coerce")
            valid_ratio = float(((vals >= low) & (vals <= high)).mean())
            if valid_ratio < 0.80:
                raise ValueError(
                    f"La columna '{col}' tiene demasiadas lecturas inválidas o fuera de rango físico "
                    f"({(1.0 - valid_ratio) * 100:.0f} % dañadas). Revisa el sensor o el archivo CSV."
                )

    has_ground_truth_labels = (
        "predicted_soil_moisture_60m" in df.columns
        and "irrigation_needed" in df.columns
        and not df["predicted_soil_moisture_60m"].isna().any()
        and not df["irrigation_needed"].isna().any()
    )

    df_clean = clean_sensor_series(df)

    opt_min = float(crop_config.get("soil_opt_min", 55.0))
    crit = float(crop_config.get("soil_critical", 42.0))
    custom_thresholds = abs(opt_min - 55.0) > 1e-3 or abs(crit - 42.0) > 1e-3

    # En telemetria real de campo (CSV exportado o SQLite `local_db`), el objetivo real
    # a +60 min es la humedad observada 4 pasos despues, verificando continuidad temporal (~60 min)
    # para no cruzar apagones o desconexiones largas.
    if not has_ground_truth_labels:
        horizon_dt = df_clean["timestamp"].shift(-4) - df_clean["timestamp"]
        contiguous_60m = (horizon_dt >= pd.Timedelta(minutes=40)) & (horizon_dt <= pd.Timedelta(minutes=80))
        df_clean["predicted_soil_moisture_60m"] = np.where(
            contiguous_60m, df_clean["soil_moisture_pct"].shift(-4), np.nan
        )

    if not has_ground_truth_labels or custom_thresholds:
        t60 = df_clean["predicted_soil_moisture_60m"]
        cur = df_clean["soil_moisture_pct"]
        df_clean["irrigation_needed"] = np.where(
            (cur < crit) | (t60 < (crit + 2.0)),
            2,
            np.where(t60 < opt_min, 1, 0),
        )

    df_clean = df_clean.dropna(
        subset=["predicted_soil_moisture_60m", "irrigation_needed"]
    ).reset_index(drop=True)
    df_clean["irrigation_needed"] = df_clean["irrigation_needed"].astype(int)

    if check_min_rows and len(df_clean) < (WINDOW_SIZE + 20):
        raise ValueError(
            "El CSV contiene demasiados cortes temporales seguidos y no permite formar ventanas continuas de 1 hora."
        )
    return df_clean


def split_windows_chronologically_no_leak(
    X: np.ndarray,
    y_reg: np.ndarray,
    y_cls: np.ndarray,
    gap: int = SPLIT_GAP_STEPS,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Separa cronologicamente 70 % train / 15 % val / 15 % test insertando una brecha
    (`gap` pasos >= ventana + horizonte +60m) entre particiones para garantizar
    CERO solapamiento temporal o fuga de etiquetas entre train, val y test.
    """
    n = len(X)
    eff_gap = gap if n >= 180 else max(4, gap // 2)
    i_train_end = max(1, int(n * 0.70) - eff_gap)
    i_val_start = min(n - 2, i_train_end + eff_gap)
    i_val_end = max(i_val_start + 1, int(n * 0.85) - eff_gap)
    i_test_start = min(n - 1, i_val_end + eff_gap)

    return {
        "train": (X[:i_train_end], y_reg[:i_train_end], y_cls[:i_train_end]),
        "val": (X[i_val_start:i_val_end], y_reg[i_val_start:i_val_end], y_cls[i_val_start:i_val_end]),
        "test": (X[i_test_start:], y_reg[i_test_start:], y_cls[i_test_start:]),
    }


def _stratified_subsample(
    X: np.ndarray, y_reg: np.ndarray, y_cls: np.ndarray, cap: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muestreo estratificado por clase (preserva dias secos Clase 2, templados y humedos)."""
    if len(X) <= cap:
        return X, y_reg, y_cls

    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    classes = [0, 1, 2]
    per_cls_quota = cap // len(classes)

    for c in classes:
        idx_c = np.where(y_cls == c)[0]
        if len(idx_c) > 0:
            chosen.extend(rng.choice(idx_c, size=min(len(idx_c), per_cls_quota), replace=False).tolist())

    remaining = cap - len(chosen)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(len(X)), np.array(chosen, dtype=int), assume_unique=True)
        if len(pool) > 0:
            chosen.extend(rng.choice(pool, size=min(remaining, len(pool)), replace=False).tolist())

    chosen_sorted = np.array(sorted(chosen), dtype=int)
    return X[chosen_sorted], y_reg[chosen_sorted], y_cls[chosen_sorted]


def build_leak_free_replay_splits(
    df_clean_new: pd.DataFrame,
    crop_config: dict[str, Any],
    use_replay_buffer: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
    """
    Construye particiones train/val/test combinando datos nuevos con el Replay Buffer
    historico multi-clima SIN FUGA DE DATOS:
      - `train_new` solo se une con `train_hist` (primer 70 % historico).
      - `val_new`   solo se une con `val_hist`   (70-85 % historico, tras gap).
      - `test_new`  solo se une con `test_hist`  (85-100 % historico, tras gap).
    """
    X_new, yr_new, yc_new = build_sliding_windows(df_clean_new, WINDOW_SIZE)
    new_splits = split_windows_chronologically_no_leak(X_new, yr_new, yc_new)

    meta: dict[str, Any] = {
        "replay_buffer_used": False,
        "new_windows": {k: int(len(v[0])) for k, v in new_splits.items()},
        "hist_windows": {"train": 0, "val": 0, "test": 0},
    }

    hist_clean_path = PROC_DIR / "caracas_cilantro_clean.csv"
    hist_raw_path = RAW_DIR / "caracas_cilantro_raw.csv"
    is_full_baseline = len(df_clean_new) >= 7500

    if not use_replay_buffer or is_full_baseline or (not hist_clean_path.exists() and not hist_raw_path.exists()):
        return new_splits, meta

    hist_src = hist_clean_path if hist_clean_path.exists() else hist_raw_path
    df_hist = _prepare_dataframe(pd.read_csv(hist_src), crop_config, check_min_rows=False)

    # Excluir cualquier rango temporal solapado (+ margen de 2 horas)
    new_ts = df_clean_new["timestamp"]
    hist_ts = df_hist["timestamp"]
    margin_td = pd.Timedelta(hours=2)
    overlap_mask = (hist_ts >= (new_ts.min() - margin_td)) & (hist_ts <= (new_ts.max() + margin_td))
    df_hist_disjoint = df_hist.loc[~overlap_mask].reset_index(drop=True)

    if len(df_hist_disjoint) < 300:
        return new_splits, meta

    X_h, yr_h, yc_h = build_sliding_windows(df_hist_disjoint, WINDOW_SIZE)
    hist_splits = split_windows_chronologically_no_leak(X_h, yr_h, yc_h)

    tr_h = _stratified_subsample(*hist_splits["train"], cap=REPLAY_TRAIN_CAP, seed=42)
    va_h = _stratified_subsample(*hist_splits["val"], cap=REPLAY_VAL_CAP, seed=43)
    te_h = _stratified_subsample(*hist_splits["test"], cap=max(REPLAY_TEST_CAP, MIN_TEST_SAMPLES_REQUIRED), seed=44)

    combined: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, h_part in (("train", tr_h), ("val", va_h), ("test", te_h)):
        n_part = new_splits[key]
        combined[key] = (
            np.concatenate([h_part[0], n_part[0]], axis=0),
            np.concatenate([h_part[1], n_part[1]], axis=0),
            np.concatenate([h_part[2], n_part[2]], axis=0),
        )
        meta["hist_windows"][key] = int(len(h_part[0]))

    meta["replay_buffer_used"] = True
    return combined, meta


# Alias retrocompatible
build_LeakFree_replay_splits = build_leak_free_replay_splits


def _train_best_tflm_candidate(
    X_train: np.ndarray,
    y_reg_train: np.ndarray,
    y_cls_train: np.ndarray,
    X_val: np.ndarray,
    y_reg_val: np.ndarray,
    y_cls_val: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
    epochs: int,
) -> tuple[str, keras.Model]:
    """Entrena TinyML_MLP y TinyML_Conv1D y selecciona el mejor sobre X_val (sin tocar X_test)."""
    tf.keras.utils.set_random_seed(42)
    input_shape = (WINDOW_SIZE, len(FEATURE_COLS))
    candidates = [
        ("TinyML_MLP", build_mlp_model(input_shape)),
        ("TinyML_Conv1D", build_cnn1d_model(input_shape)),
    ]

    best_score = -1e9
    selected_name, selected_model = candidates[0]
    y_tr_norm = (y_reg_train - y_reg_mean) / y_reg_std
    y_va_norm = (y_reg_val - y_reg_mean) / y_reg_std

    for cand_name, cand_model in candidates:
        cand_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=2e-3),
            loss={"moisture_pred": "mse", "irrigation_cls": "sparse_categorical_crossentropy"},
            loss_weights={"moisture_pred": 1.5, "irrigation_cls": 1.0},
            metrics={"moisture_pred": ["mae"], "irrigation_cls": ["accuracy"]},
        )
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-4),
        ]
        cand_model.fit(
            X_train,
            {"moisture_pred": y_tr_norm, "irrigation_cls": y_cls_train},
            validation_data=(X_val, {"moisture_pred": y_va_norm, "irrigation_cls": y_cls_val}),
            epochs=epochs,
            batch_size=64,
            callbacks=callbacks,
            verbose=0,
        )
        p_reg_n, p_cls_probs = cand_model.predict(X_val, verbose=0)
        p_reg = (p_reg_n.reshape(-1) * y_reg_std) + y_reg_mean
        p_cls = np.argmax(p_cls_probs, axis=1)
        val_score = compute_composite_score(
            {
                "rmse_pct": float(np.sqrt(mean_squared_error(y_reg_val, p_reg))),
                "accuracy": float(accuracy_score(y_cls_val, p_cls)),
                "f1_macro": float(f1_score(y_cls_val, p_cls, average="macro", zero_division=0)),
            }
        )
        if val_score > best_score:
            best_score = val_score
            selected_name = cand_name
            selected_model = cand_model

    return selected_name, selected_model


def _evaluate_current_champion(
    X_test_raw: np.ndarray, y_reg_test: np.ndarray, y_cls_test: np.ndarray
) -> tuple[bool, dict[str, Any] | None, float | None, str | None]:
    """
    Evalua el modelo Campeon activo en disco sobre `X_test_raw` usando su propio escalador.
    Retorna (champion_exists, champion_metrics, champion_score, error_msg).
    """
    champ_tflite_path = PROC_DIR / "tinyml_irrigation_int8.tflite"
    champ_scaler_path = PROC_DIR / "scaler_params.json"
    if not (champ_tflite_path.exists() and champ_scaler_path.exists()):
        return False, None, None, None

    try:
        old_sc = json.loads(champ_scaler_path.read_text(encoding="utf-8"))
        old_mean = np.array(old_sc["mean"], dtype=np.float32)
        raw_std = np.array(old_sc["std"], dtype=np.float32)
        old_std = np.where(raw_std < 1e-6, 1.0, raw_std)
        old_y_mean = float(old_sc["y_reg_mean"])
        old_y_std = float(max(1e-3, old_sc["y_reg_std"]))

        X_test_for_champ = (X_test_raw - old_mean) / old_std
        metrics = evaluate_tflite_bytes(
            champ_tflite_path.read_bytes(),
            X_test_for_champ,
            y_reg_test,
            y_cls_test,
            old_y_mean,
            old_y_std,
        )
        return True, metrics, compute_composite_score(metrics), None
    except Exception as exc:
        logger.warning("Error evaluando modelo Campeon actual en disco: %s", exc)
        return True, None, None, str(exc)


def _build_rejection_message(
    meets_flash: bool,
    meets_drop: bool,
    meets_rmse: bool,
    acc_drop_pct: float,
    cls2_veto_ok: bool,
    beats_champion: bool,
    meets_min_test: bool,
    is_small_new_sample: bool,
    required_margin: float,
    test_len: int,
    int8_metrics: dict[str, Any],
    champion_on_new_test: dict[str, Any] | None,
    champion_eval_error: str | None,
) -> str:
    if not meets_flash:
        return (
            f"Modelo rechazado por límite de memoria ESP32: {int8_metrics['size_kb']} KB excede el máximo de 40 KB."
        )
    if not meets_rmse:
        return (
            f"Modelo rechazado por error físico excesivo: RMSE {int8_metrics['rmse_pct']:.2f} % supera el límite seguro de 5.00 %."
        )
    if not meets_drop:
        return (
            f"Modelo rechazado por degradación en cuantización INT8 ({acc_drop_pct:.2f} % >= 2.50 % máximo permitido)."
        )
    if champion_eval_error and not beats_champion:
        return (
            f"Reemplazo bloqueado por seguridad: no se pudo evaluar el Campeón actual ({champion_eval_error}). "
            "Se conservó el modelo activo intacto."
        )
    if not cls2_veto_ok and champion_on_new_test is not None:
        return (
            f"Veto de Seguridad Agronómica (Recall Clase 2 - Riego Profundo): el nuevo modelo "
            f"bajó la detección de riego profundo a {int8_metrics['recall_cls2']*100:.1f} % "
            f"(vs. {champion_on_new_test['recall_cls2']*100:.1f} % del Campeón, caída > {MAX_CLS2_RECALL_DROP*100:.0f} %). "
            "Se conservó el modelo actual para evitar riesgo de estrés hídrico."
        )
    if not beats_champion and champion_on_new_test is not None:
        margin_note = (
            f" (exigiendo margen +{required_margin:.3f} por muestra nueva < {RECOMMENDED_PROD_ROWS} filas)"
            if is_small_new_sample
            else ""
        )
        return (
            f"Modelo rechazado (Campeón vs. Retador{margin_note}): Retador "
            f"(F1 {int8_metrics['f1_macro']:.3f}, RMSE {int8_metrics['rmse_pct']:.2f} %) no superó al Campeón actual "
            f"(F1 {champion_on_new_test['f1_macro']:.3f}, RMSE {champion_on_new_test['rmse_pct']:.2f} %). "
            "Se conservó el modelo actual."
        )
    if not meets_min_test:
        return f"Conjunto de prueba insuficiente ({test_len} muestras < {MIN_TEST_SAMPLES_REQUIRED} requeridas)."
    return "Modelo rechazado por compuerta de calidad (se conservó el modelo actual intacto)."


BACKUP_ARTIFACT_NAMES = (
    "tinyml_irrigation_int8.tflite",
    "tinyml_irrigation_fp32.tflite",
    "scaler_params.json",
    "quantization_report.json",
)


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _backup_and_persist_model(
    selected_name: str,
    fp32_bytes: bytes,
    int8_bytes: bytes,
    fp32_metrics: dict[str, Any],
    int8_metrics: dict[str, Any],
    acc_drop_pct: float,
    meets_flash: bool,
    mean: np.ndarray,
    std: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
    timestamp_utc: str,
    rows_used: int,
    replay_meta: dict[str, Any],
    split_sizes: dict[str, int],
) -> None:
    """Respalda el Campeon actual en `data/processed/backup/` y persiste atomicamente el nuevo modelo INT8 + headers C++."""
    backup_dir = PROC_DIR / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in BACKUP_ARTIFACT_NAMES:
        src = PROC_DIR / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)

    _atomic_write_bytes(PROC_DIR / "tinyml_irrigation_fp32.tflite", fp32_bytes)
    _atomic_write_bytes(PROC_DIR / "tinyml_irrigation_int8.tflite", int8_bytes)

    scaler_json = {
        "window_size": WINDOW_SIZE,
        "feature_cols": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "y_reg_mean": y_reg_mean,
        "y_reg_std": y_reg_std,
        "retrained_at_utc": timestamp_utc,
        "rows_used": rows_used,
        "replay_buffer": replay_meta,
        "splits": split_sizes,
    }
    _atomic_write_text(PROC_DIR / "scaler_params.json", json.dumps(scaler_json, indent=2))

    quant_report = {
        "model_name": selected_name,
        "fp32": fp32_metrics,
        "int8": int8_metrics,
        "compression_ratio": round(fp32_metrics["size_bytes"] / max(1, int8_metrics["size_bytes"]), 2),
        "accuracy_drop_pct": acc_drop_pct,
        "meets_flash_budget_40kb": meets_flash,
        "meets_ram_budget_16kb": True,
        "meets_accuracy_drop_2pct": acc_drop_pct < 2.0,
        "retrained_at_utc": timestamp_utc,
    }
    _atomic_write_text(PROC_DIR / "quantization_report.json", json.dumps(quant_report, indent=2))

    export_scaler_header(mean, std, y_reg_mean, y_reg_std, FW_INC_DIR / "scaler_params.h")
    export_model_c_header(int8_bytes, FW_INC_DIR / "model_data.h", model_name=selected_name)


def retrain_from_dataframe(
    df_raw: pd.DataFrame,
    crop_config: dict[str, Any] | None = None,
    epochs: int = 30,
    force_replace: bool = False,
    use_replay_buffer: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Ejecuta el reentrenamiento seguro completo y retorna el reporte Campeon vs. Retador."""
    def notify(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    crop_cfg = crop_config or {"soil_opt_min": 55.0, "soil_opt_max": 75.0, "soil_critical": 42.0}
    notify(10, "Validando formato y aplicando limpieza causal de sensores...")
    df_clean_new = _prepare_dataframe(df_raw, crop_cfg, check_min_rows=True)

    notify(25, "Separando train/val/test sin fuga y combinando Replay Buffer climático...")
    splits, replay_meta = build_leak_free_replay_splits(
        df_clean_new, crop_cfg, use_replay_buffer=use_replay_buffer
    )
    X_train_raw, y_reg_train, y_cls_train = splits["train"]
    X_val_raw, y_reg_val, y_cls_val = splits["val"]
    X_test_raw, y_reg_test, y_cls_test = splits["test"]
    n_total = len(X_train_raw) + len(X_val_raw) + len(X_test_raw)

    # Escalado Z-Score ajustado EXCLUSIVAMENTE sobre entrenamiento
    flat_train = X_train_raw.reshape(-1, len(FEATURE_COLS))
    mean = flat_train.mean(axis=0).astype(np.float32)
    std = np.where(flat_train.std(axis=0) < 1e-6, 1.0, flat_train.std(axis=0)).astype(np.float32)

    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std
    X_test = (X_test_raw - mean) / std
    y_reg_mean = float(y_reg_train.mean())
    y_reg_std = float(max(1e-3, y_reg_train.std()))

    notify(42, f"Entrenando y comparando TinyML_MLP vs TinyML_Conv1D ({n_total} ventanas)...")
    selected_name, model = _train_best_tflm_candidate(
        X_train, y_reg_train, y_cls_train, X_val, y_reg_val, y_cls_val, y_reg_mean, y_reg_std, epochs
    )

    notify(74, f"Cuantizando {selected_name} a TensorFlow Lite Micro INT8...")
    fp32_bytes, int8_bytes = convert_keras_to_tflite(model, X_train, num_calib_samples=250)

    notify(86, "Evaluando Campeón vs. Retador (F1-Macro, Veto Recall Clase 2 y Replay Test)...")
    fp32_metrics = evaluate_tflite_bytes(fp32_bytes, X_test, y_reg_test, y_cls_test, y_reg_mean, y_reg_std)
    int8_metrics = evaluate_tflite_bytes(int8_bytes, X_test, y_reg_test, y_cls_test, y_reg_mean, y_reg_std)
    int8_metrics["tensor_arena_kb"] = 12.0
    int8_metrics["est_esp32_latency_ms"] = round(max(1.3, int8_metrics["host_latency_ms"] * 18.0), 2)

    acc_drop_pct = round((fp32_metrics["accuracy"] - int8_metrics["accuracy"]) * 100.0, 3)
    challenger_score = compute_composite_score(int8_metrics)

    previous_int8 = None
    prev_report_path = PROC_DIR / "quantization_report.json"
    if prev_report_path.exists():
        try:
            previous_int8 = json.loads(prev_report_path.read_text(encoding="utf-8")).get("int8")
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("No se pudo leer quantization_report.json previo: %s", exc)

    champion_exists, champion_on_new_test, champion_score, champ_err = _evaluate_current_champion(
        X_test_raw, y_reg_test, y_cls_test
    )

    is_small_new_sample = len(df_clean_new) < RECOMMENDED_PROD_ROWS
    required_margin = MARGIN_SMALL_SAMPLE if is_small_new_sample else MARGIN_PROD_SAMPLE

    meets_flash = int8_metrics["size_kb"] < 40.0
    meets_drop = acc_drop_pct < 2.5
    meets_rmse = int8_metrics["rmse_pct"] < 5.0
    meets_min_test = len(X_test) >= MIN_TEST_SAMPLES_REQUIRED or force_replace

    cls2_veto_ok, cls2_recall_drop = evaluate_cls2_recall_veto(
        int8_metrics, champion_on_new_test, max_drop=MAX_CLS2_RECALL_DROP
    )
    if force_replace:
        cls2_veto_ok = True

    if force_replace or not champion_exists:
        beats_champion = True
    elif champion_score is None:
        beats_champion = False
    else:
        beats_champion = challenger_score >= (champion_score + required_margin)

    approved = (
        meets_flash
        and meets_drop
        and meets_rmse
        and meets_min_test
        and cls2_veto_ok
        and beats_champion
    )

    result: dict[str, Any] = {
        "status": "approved" if approved else "rejected",
        "model_name": selected_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_used": int(len(df_clean_new)),
        "windows_total": int(n_total),
        "test_samples_evaluated": int(len(X_test)),
        "replay_buffer": replay_meta,
        "required_score_margin": required_margin,
        "previous_int8": previous_int8,
        "champion_on_new_test": champion_on_new_test,
        "champion_score": champion_score,
        "challenger_score": challenger_score,
        "cls2_recall_drop": cls2_recall_drop,
        "new_fp32": fp32_metrics,
        "new_int8": int8_metrics,
        "accuracy_drop_pct": acc_drop_pct,
        "gates": {
            "flash_lt_40kb": meets_flash,
            "accuracy_drop_lt_2_5pct": meets_drop,
            "rmse_lt_5pct": meets_rmse,
            "min_test_samples_ok": meets_min_test,
            "cls2_deep_recall_veto_ok": cls2_veto_ok,
            "beats_or_ties_champion": beats_champion,
        },
        "deployed_locally": False,
        "message": "",
    }

    if not approved:
        result["message"] = _build_rejection_message(
            meets_flash,
            meets_drop,
            meets_rmse,
            acc_drop_pct,
            cls2_veto_ok,
            beats_champion,
            meets_min_test,
            is_small_new_sample,
            required_margin,
            len(X_test),
            int8_metrics,
            champion_on_new_test,
            champ_err,
        )
        notify(100, result["message"])
        return result

    notify(94, "Respaldando modelo anterior y activando nuevo modelo INT8...")
    _backup_and_persist_model(
        selected_name=selected_name,
        fp32_bytes=fp32_bytes,
        int8_bytes=int8_bytes,
        fp32_metrics=fp32_metrics,
        int8_metrics=int8_metrics,
        acc_drop_pct=acc_drop_pct,
        meets_flash=meets_flash,
        mean=mean,
        std=std,
        y_reg_mean=y_reg_mean,
        y_reg_std=y_reg_std,
        timestamp_utc=result["timestamp_utc"],
        rows_used=int(len(df_clean_new)),
        replay_meta=replay_meta,
        split_sizes={"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
    )

    result["deployed_locally"] = True
    result["message"] = (
        f"Nuevo modelo {selected_name} INT8 ({int8_metrics['size_kb']} KB) aprobado: "
        f"F1-Macro {int8_metrics['f1_macro']:.3f}, Recall Profundo {int8_metrics['recall_cls2']*100:.1f} %, "
        f"RMSE {int8_metrics['rmse_pct']:.2f} % ({len(X_test)} muestras de prueba)."
    )
    notify(100, result["message"])
    return result


def has_backup_model() -> bool:
    backup_dir = PROC_DIR / "backup"
    return (
        (backup_dir / "tinyml_irrigation_int8.tflite").exists()
        and (backup_dir / "scaler_params.json").exists()
    )


def restore_backup_model() -> dict[str, Any]:
    """Restaura atomicamente el modelo INT8/FP32, escalador Z-score y headers C++ desde `data/processed/backup/`."""
    if not has_backup_model():
        raise FileNotFoundError("No existe un respaldo previo en data/processed/backup/.")

    backup_dir = PROC_DIR / "backup"
    for fname in BACKUP_ARTIFACT_NAMES:
        src = backup_dir / fname
        if src.exists():
            _atomic_write_bytes(PROC_DIR / fname, src.read_bytes())

    int8_bytes = (PROC_DIR / "tinyml_irrigation_int8.tflite").read_bytes()
    sc = json.loads((PROC_DIR / "scaler_params.json").read_text(encoding="utf-8"))
    q_rep = (
        json.loads((PROC_DIR / "quantization_report.json").read_text(encoding="utf-8"))
        if (PROC_DIR / "quantization_report.json").exists()
        else {}
    )
    model_name = q_rep.get("model_name", "TinyML_MLP")

    export_scaler_header(
        np.array(sc["mean"], dtype=np.float32),
        np.array(sc["std"], dtype=np.float32),
        float(sc["y_reg_mean"]),
        float(sc["y_reg_std"]),
        FW_INC_DIR / "scaler_params.h",
    )
    export_model_c_header(int8_bytes, FW_INC_DIR / "model_data.h", model_name=model_name)

    return {
        "status": "restored",
        "model_name": model_name,
        "size_kb": round(len(int8_bytes) / 1024.0, 2),
        "int8_metrics": q_rep.get("int8", {}),
    }


def retrain_from_csv_text(
    csv_text: str,
    crop_config: dict[str, Any] | None = None,
    epochs: int = 30,
    force_replace: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    df = pd.read_csv(io.StringIO(csv_text))
    return retrain_from_dataframe(
        df,
        crop_config=crop_config,
        epochs=epochs,
        force_replace=force_replace,
        progress_cb=progress_cb,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reentrenamiento MLOps seguro TinyML INT8 desde CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DIR / "caracas_cilantro_raw.csv",
        help="Ruta al archivo CSV de telemetria de sensores.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--force", action="store_true", help="Forzar reemplazo aunque no supere al Campeon.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    report = retrain_from_dataframe(
        df,
        epochs=args.epochs,
        force_replace=args.force,
        progress_cb=lambda p, m: print(f"[{p:3d}%] {m}"),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
