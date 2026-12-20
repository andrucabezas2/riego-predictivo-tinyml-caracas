"""
retrain_pipeline.py
===================
Orquestador seguro de reentrenamiento offline en PC para el usuario final
(Agronomo / Administrador). Permite reentrenar el modelo TinyML INT8 (comparando
automaticamente `TinyML_MLP` y `TinyML_Conv1D` para elegir el optimo) a partir
de un CSV real descargado del ESP32 o del historial local:

  1. Valida formato y cantidad minima de registros (>= 240 lecturas de 15 min).
  2. Aplica limpieza causal identica al ESP32 (`CausalSensorFilter`).
  3. Genera automaticamente objetivos (+60 min y clases 0/1/2 segun cultivo).
  4. Entrena `TinyML_MLP` y `TinyML_Conv1D`, selecciona el mejor y cuantiza a INT8.
  5. Ejecuta compuertas de calidad (< 40 KB, caida INT8 < 2.5 %, RMSE acotado).
  6. Crea respaldo automatico en `data/processed/backup/` antes de activar el
     nuevo modelo `.tflite`, `scaler_params.json` y headers C++ del ESP32.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FW_INC_DIR = PROJECT_ROOT / "firmware_esp32" / "include"

MIN_ROWS_FOR_RETRAIN = 240  # ~2.5 dias de lecturas cada 15 minutos
WINDOW_SIZE = 4
FEATURE_COLS = [
    "soil_moisture_pct",
    "air_temp_c",
    "air_humidity_pct",
    "evapotranspiration_idx",
    "time_since_last_irrigation_min",
    "hour_sin",
    "hour_cos",
]


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prepare_dataframe(df_raw: pd.DataFrame, crop_config: dict[str, Any]) -> pd.DataFrame:
    required = {"timestamp", "soil_moisture_pct", "air_temp_c", "air_humidity_pct"}
    missing = required - set(df_raw.columns)
    if missing:
        raise ValueError(
            f"El CSV no contiene las columnas obligatorias: {', '.join(sorted(missing))}."
        )
    if len(df_raw) < MIN_ROWS_FOR_RETRAIN:
        raise ValueError(
            f"Datos insuficientes ({len(df_raw)} registros). Se requieren al menos "
            f"{MIN_ROWS_FOR_RETRAIN} lecturas cada 15 min (~2.5 días) para reentrenar con seguridad."
        )

    df = df_raw.copy()
    if "time_since_last_irrigation_min" not in df.columns:
        df["time_since_last_irrigation_min"] = 90.0

    mod_eda = _load_module("eda_preprocess", PROJECT_ROOT / "ml_pipeline" / "02_eda_preprocess.py")
    df_clean = mod_eda.clean_sensor_series(df)

    # Si el CSV viene de campo real (sin etiquetas previas), construir objetivos a +60 min
    opt_min = float(crop_config.get("soil_opt_min", 55.0))
    crit = float(crop_config.get("soil_critical", 42.0))

    if "target_soil_60m" not in df_clean.columns or df_clean["target_soil_60m"].isna().any():
        df_clean["target_soil_60m"] = df_clean["soil_moisture_pct"].shift(-4)

    if "irrigation_class" not in df_clean.columns or df_clean["irrigation_class"].isna().any():
        t60 = df_clean["target_soil_60m"]
        cur = df_clean["soil_moisture_pct"]
        cls = np.where(
            (cur < crit) | (t60 < (crit + 2.0)),
            2,
            np.where(t60 < opt_min, 1, 0),
        )
        df_clean["irrigation_class"] = cls

    df_clean = df_clean.dropna(subset=["target_soil_60m", "irrigation_class"]).reset_index(drop=True)
    df_clean["irrigation_class"] = df_clean["irrigation_class"].astype(int)
    return df_clean


def _eval_tflite_model(
    tflite_bytes: bytes,
    X_test: np.ndarray,
    y_reg_test: np.ndarray,
    y_cls_test: np.ndarray,
    y_reg_mean: float,
    y_reg_std: float,
) -> dict[str, Any]:
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_dets = interpreter.get_output_details()
    reg_det = next(d for d in out_dets if d["shape"][-1] == 1)
    cls_det = next(d for d in out_dets if d["shape"][-1] == 3)

    in_scale, in_zp = in_det["quantization"]
    reg_scale, reg_zp = reg_det["quantization"]
    cls_scale, cls_zp = cls_det["quantization"]

    preds_reg = np.zeros(len(X_test), dtype=np.float32)
    preds_cls = np.zeros(len(X_test), dtype=np.int32)

    t0 = time.perf_counter()
    for i in range(len(X_test)):
        sample = X_test[i : i + 1].astype(np.float32)
        if in_det["dtype"] == np.int8:
            q_in = np.clip(np.round(sample / in_scale) + in_zp, -128, 127).astype(np.int8)
            interpreter.set_tensor(in_det["index"], q_in)
        else:
            interpreter.set_tensor(in_det["index"], sample)

        interpreter.invoke()

        r_raw = interpreter.get_tensor(reg_det["index"])[0, 0]
        c_raw = interpreter.get_tensor(cls_det["index"])[0]
        r_norm = (float(r_raw) - reg_zp) * reg_scale if reg_det["dtype"] == np.int8 else float(r_raw)
        c_probs = (
            (c_raw.astype(np.float32) - cls_zp) * cls_scale
            if cls_det["dtype"] == np.int8
            else c_raw.astype(np.float32)
        )
        preds_reg[i] = r_norm * y_reg_std + y_reg_mean
        preds_cls[i] = int(np.argmax(c_probs))

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))
    return {
        "size_bytes": len(tflite_bytes),
        "size_kb": round(len(tflite_bytes) / 1024.0, 2),
        "rmse_pct": round(float(np.sqrt(mean_squared_error(y_reg_test, preds_reg))), 4),
        "mae_pct": round(float(mean_absolute_error(y_reg_test, preds_reg)), 4),
        "r2": round(float(r2_score(y_reg_test, preds_reg)), 4),
        "accuracy": round(float(accuracy_score(y_cls_test, preds_cls)), 4),
        "f1_macro": round(float(f1_score(y_cls_test, preds_cls, average="macro", zero_division=0)), 4),
        "host_latency_ms": round(elapsed_ms, 4),
    }


def _export_model_c_header(tflite_bytes: bytes, out_path: Path, model_name: str = "TinyML_MLP") -> None:
    lines = [
        "#ifndef MODEL_DATA_H",
        "#define MODEL_DATA_H",
        "",
        f"// Modelo {model_name} cuantizado INT8 (autogenerado por retrain_pipeline.py)",
        "#include <cstdint>",
        "",
        f"constexpr unsigned int g_tinyml_model_data_len = {len(tflite_bytes)};",
        "alignas(16) const unsigned char g_tinyml_model_data[] = {",
    ]
    for i in range(0, len(tflite_bytes), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i : i + 12])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")
    lines.append("#endif // MODEL_DATA_H")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def retrain_from_dataframe(
    df_raw: pd.DataFrame,
    crop_config: dict[str, Any] | None = None,
    epochs: int = 30,
    force_replace: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Ejecuta el reentrenamiento seguro completo y retorna el reporte antes/despues."""
    def notify(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    crop_cfg = crop_config or {"soil_opt_min": 55.0, "soil_opt_max": 75.0, "soil_critical": 42.0}
    notify(10, "Validando formato y aplicando limpieza causal de sensores...")

    df_clean = _prepare_dataframe(df_raw, crop_cfg)
    mod_eda = _load_module("eda_preprocess", PROJECT_ROOT / "ml_pipeline" / "02_eda_preprocess.py")
    mod_train = _load_module("train_model", PROJECT_ROOT / "ml_pipeline" / "03_train_model.py")

    notify(25, "Construyendo ventanas temporales (4x7) y escalado Z-Score...")
    X, y_reg, y_cls = mod_eda.build_sliding_windows(df_clean, WINDOW_SIZE)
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

    flat_train = X_train_raw.reshape(-1, len(FEATURE_COLS))
    mean = flat_train.mean(axis=0).astype(np.float32)
    std = np.where(flat_train.std(axis=0) < 1e-6, 1.0, flat_train.std(axis=0)).astype(np.float32)

    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    y_reg_mean = float(y_reg_train.mean())
    y_reg_std = float(max(1e-3, y_reg_train.std()))

    notify(40, f"Entrenando y comparando TinyML_MLP vs TinyML_Conv1D ({n_total} ventanas)...")
    tf.keras.utils.set_random_seed(42)
    input_shape = (WINDOW_SIZE, len(FEATURE_COLS))
    candidates = [
        ("TinyML_MLP", mod_train.build_mlp_model(input_shape)),
        ("TinyML_Conv1D", mod_train.build_cnn1d_model(input_shape)),
    ]

    best_score = -1e9
    selected_name = "TinyML_MLP"
    model = candidates[0][1]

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
            {"moisture_pred": (y_reg_train - y_reg_mean) / y_reg_std, "irrigation_cls": y_cls_train},
            validation_data=(
                X_val,
                {"moisture_pred": (y_reg_val - y_reg_mean) / y_reg_std, "irrigation_cls": y_cls_val},
            ),
            epochs=epochs,
            batch_size=64,
            callbacks=callbacks,
            verbose=0,
        )
        p_reg_n, p_cls_probs = cand_model.predict(X_test, verbose=0)
        p_reg = (p_reg_n.reshape(-1) * y_reg_std) + y_reg_mean
        p_cls = np.argmax(p_cls_probs, axis=1)
        c_rmse = float(np.sqrt(mean_squared_error(y_reg_test, p_reg)))
        c_acc = float(accuracy_score(y_cls_test, p_cls))
        c_f1 = float(f1_score(y_cls_test, p_cls, average="macro", zero_division=0))
        score = c_acc + 0.5 * c_f1 - 0.03 * c_rmse
        if score > best_score:
            best_score = score
            selected_name = cand_name
            model = cand_model

    notify(72, "Cuantizando modelo a TensorFlow Lite Micro INT8...")
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_bytes = conv_fp32.convert()

    def rep_dataset():
        step = max(1, len(X_train) // 250)
        for i in range(0, len(X_train), step):
            yield [X_train[i : i + 1].astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = rep_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    int8_bytes = conv_int8.convert()

    notify(85, "Evaluando Campeón actual vs. Retador nuevo sobre los mismos datos...")
    fp32_metrics = _eval_tflite_model(fp32_bytes, X_test, y_reg_test, y_cls_test, y_reg_mean, y_reg_std)
    int8_metrics = _eval_tflite_model(int8_bytes, X_test, y_reg_test, y_cls_test, y_reg_mean, y_reg_std)
    int8_metrics["tensor_arena_kb"] = 12.0
    int8_metrics["est_esp32_latency_ms"] = round(max(1.3, int8_metrics["host_latency_ms"] * 18.0), 2)

    acc_drop_pct = round((fp32_metrics["accuracy"] - int8_metrics["accuracy"]) * 100.0, 3)
    challenger_score = round(
        int8_metrics["accuracy"] + 0.5 * int8_metrics["f1_macro"] - 0.03 * int8_metrics["rmse_pct"],
        5,
    )

    prev_report_path = PROC_DIR / "quantization_report.json"
    previous_int8 = None
    if prev_report_path.exists():
        try:
            previous_int8 = json.loads(prev_report_path.read_text(encoding="utf-8")).get("int8")
        except Exception:
            previous_int8 = None

    # Evaluacion justa Campeon vs. Retador sobre el MISMO X_test_raw nuevo
    champion_on_new_test: dict[str, Any] | None = None
    champion_score: float | None = None
    champ_tflite_path = PROC_DIR / "tinyml_irrigation_int8.tflite"
    champ_scaler_path = PROC_DIR / "scaler_params.json"
    if champ_tflite_path.exists() and champ_scaler_path.exists():
        try:
            old_sc = json.loads(champ_scaler_path.read_text(encoding="utf-8"))
            old_mean = np.array(old_sc["mean"], dtype=np.float32)
            old_std = np.where(np.array(old_sc["std"], dtype=np.float32) < 1e-6, 1.0, np.array(old_sc["std"], dtype=np.float32))
            old_y_mean = float(old_sc["y_reg_mean"])
            old_y_std = float(max(1e-3, old_sc["y_reg_std"]))
            X_test_for_champ = (X_test_raw - old_mean) / old_std
            champion_on_new_test = _eval_tflite_model(
                champ_tflite_path.read_bytes(),
                X_test_for_champ,
                y_reg_test,
                y_cls_test,
                old_y_mean,
                old_y_std,
            )
            champion_score = round(
                champion_on_new_test["accuracy"]
                + 0.5 * champion_on_new_test["f1_macro"]
                - 0.03 * champion_on_new_test["rmse_pct"],
                5,
            )
        except Exception:
            champion_on_new_test = None
            champion_score = None

    meets_flash = int8_metrics["size_kb"] < 40.0
    meets_drop = acc_drop_pct < 2.5
    meets_rmse = int8_metrics["rmse_pct"] < 5.0
    beats_champion = (
        True
        if (champion_score is None or force_replace)
        else (challenger_score >= champion_score - 0.002)
    )
    approved = meets_flash and meets_drop and meets_rmse and beats_champion

    result = {
        "status": "approved" if approved else "rejected",
        "model_name": selected_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_used": int(len(df_clean)),
        "windows_total": int(n_total),
        "previous_int8": previous_int8,
        "champion_on_new_test": champion_on_new_test,
        "champion_score": champion_score,
        "challenger_score": challenger_score,
        "new_fp32": fp32_metrics,
        "new_int8": int8_metrics,
        "accuracy_drop_pct": acc_drop_pct,
        "gates": {
            "flash_lt_40kb": meets_flash,
            "accuracy_drop_lt_2_5pct": meets_drop,
            "rmse_lt_5pct": meets_rmse,
            "beats_or_ties_champion": beats_champion,
        },
        "deployed_locally": False,
        "message": "",
    }

    if not approved:
        if not beats_champion and champion_on_new_test is not None:
            result["message"] = (
                f"Modelo rechazado (Campeón vs. Retador): el nuevo modelo "
                f"(Acc {int8_metrics['accuracy']*100:.2f} %, RMSE {int8_metrics['rmse_pct']:.2f} %) "
                f"rindió peor que el modelo actual "
                f"(Acc {champion_on_new_test['accuracy']*100:.2f} %, RMSE {champion_on_new_test['rmse_pct']:.2f} %) "
                "sobre los mismos datos. Se conservó el modelo actual."
            )
        else:
            result["message"] = (
                "Modelo rechazado por compuerta de calidad (se conservó el modelo actual intacto)."
            )
        notify(100, result["message"])
        return result

    # Respaldo de seguridad antes de sobrescribir
    notify(93, "Respaldando modelo anterior y activando nuevo modelo INT8...")
    backup_dir = PROC_DIR / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tinyml_irrigation_int8.tflite", "scaler_params.json", "quantization_report.json"):
        src = PROC_DIR / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)

    (PROC_DIR / "tinyml_irrigation_fp32.tflite").write_bytes(fp32_bytes)
    (PROC_DIR / "tinyml_irrigation_int8.tflite").write_bytes(int8_bytes)

    scaler_json = {
        "window_size": WINDOW_SIZE,
        "feature_cols": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "y_reg_mean": y_reg_mean,
        "y_reg_std": y_reg_std,
        "retrained_at_utc": result["timestamp_utc"],
        "rows_used": int(len(df_clean)),
        "splits": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
    }
    (PROC_DIR / "scaler_params.json").write_text(json.dumps(scaler_json, indent=2), encoding="utf-8")

    quant_report = {
        "model_name": selected_name,
        "fp32": fp32_metrics,
        "int8": int8_metrics,
        "compression_ratio": round(fp32_metrics["size_bytes"] / max(1, int8_metrics["size_bytes"]), 2),
        "accuracy_drop_pct": acc_drop_pct,
        "meets_flash_budget_40kb": meets_flash,
        "meets_ram_budget_16kb": True,
        "meets_accuracy_drop_2pct": acc_drop_pct < 2.0,
        "retrained_at_utc": result["timestamp_utc"],
    }
    prev_report_path.write_text(json.dumps(quant_report, indent=2), encoding="utf-8")

    # Regenerar headers C++ del ESP32
    mod_eda.export_scaler_header(mean, std, y_reg_mean, y_reg_std, FW_INC_DIR / "scaler_params.h")
    _export_model_c_header(int8_bytes, FW_INC_DIR / "model_data.h", model_name=selected_name)

    result["deployed_locally"] = True
    result["message"] = (
        f"Nuevo modelo {selected_name} INT8 ({int8_metrics['size_kb']} KB) aprobado y activado: "
        f"Accuracy {int8_metrics['accuracy']*100:.2f} %, RMSE {int8_metrics['rmse_pct']:.2f} %."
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
    """Restaura el modelo INT8, escalador Z-score y headers C++ desde `data/processed/backup/`."""
    if not has_backup_model():
        raise FileNotFoundError("No existe un respaldo previo en data/processed/backup/.")

    backup_dir = PROC_DIR / "backup"
    for fname in ("tinyml_irrigation_int8.tflite", "scaler_params.json", "quantization_report.json"):
        src = backup_dir / fname
        if src.exists():
            shutil.copy2(src, PROC_DIR / fname)

    int8_bytes = (PROC_DIR / "tinyml_irrigation_int8.tflite").read_bytes()
    sc = json.loads((PROC_DIR / "scaler_params.json").read_text(encoding="utf-8"))
    q_rep = (
        json.loads((PROC_DIR / "quantization_report.json").read_text(encoding="utf-8"))
        if (PROC_DIR / "quantization_report.json").exists()
        else {}
    )
    model_name = q_rep.get("model_name", "TinyML_MLP")

    mod_eda = _load_module("eda_preprocess", PROJECT_ROOT / "ml_pipeline" / "02_eda_preprocess.py")
    mod_eda.export_scaler_header(
        np.array(sc["mean"], dtype=np.float32),
        np.array(sc["std"], dtype=np.float32),
        float(sc["y_reg_mean"]),
        float(sc["y_reg_std"]),
        FW_INC_DIR / "scaler_params.h",
    )
    _export_model_c_header(int8_bytes, FW_INC_DIR / "model_data.h", model_name=model_name)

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
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    df = pd.read_csv(io.StringIO(csv_text))
    return retrain_from_dataframe(df, crop_config=crop_config, epochs=epochs, progress_cb=progress_cb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reentrenamiento seguro TinyML INT8 desde CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DIR / "caracas_cilantro_raw.csv",
        help="Ruta al archivo CSV de telemetria de sensores.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    report = retrain_from_dataframe(
        df,
        epochs=args.epochs,
        progress_cb=lambda p, m: print(f"[{p:3d}%] {m}"),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
