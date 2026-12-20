"""
03_train_model.py
=================
Entrenamiento y comparacion de arquitecturas ligeras (MLP compacto, 1D-CNN
compacta y LSTM compacto) para prediccion multitarea en ESP32:
  - Salida 1 (regresion): humedad del suelo proyectada a +60 min (normalizada).
  - Salida 2 (clasificacion): decision de riego (0=No, 1=Preventivo, 2=Profundo).

Selecciona automaticamente el modelo optimo para microcontroladores (balance
entre precision, RMSE y compatibilidad nativa con TFLite Micro INT8) y guarda
el modelo Float32 ganador, historiales y tabla comparativa.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.tflite_utils import build_cnn1d_model, build_lstm_model, build_mlp_model

__all__ = ["build_mlp_model", "build_cnn1d_model", "build_lstm_model", "train_and_evaluate"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def train_and_evaluate(
    name: str,
    model: keras.Model,
    data: dict[str, np.ndarray],
    epochs: int = 45,
    batch_size: int = 64,
) -> tuple[keras.Model, dict, dict]:
    """Entrena un modelo multitarea y retorna sus metricas sobre el conjunto de prueba."""
    y_reg_mean = float(data["y_reg_mean"][0])
    y_reg_std = float(data["y_reg_std"][0])

    y_reg_train_n = (data["y_reg_train"] - y_reg_mean) / y_reg_std
    y_reg_val_n = (data["y_reg_val"] - y_reg_mean) / y_reg_std

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-3),
        loss={
            "moisture_pred": "mse",
            "irrigation_cls": "sparse_categorical_crossentropy",
        },
        loss_weights={"moisture_pred": 1.5, "irrigation_cls": 1.0},
        metrics={
            "moisture_pred": ["mae"],
            "irrigation_cls": ["accuracy"],
        },
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-4
        ),
    ]

    logger.info("Entrenando %s (%d parametros)...", name, model.count_params())
    history = model.fit(
        data["X_train"],
        {"moisture_pred": y_reg_train_n, "irrigation_cls": data["y_cls_train"]},
        validation_data=(
            data["X_val"],
            {"moisture_pred": y_reg_val_n, "irrigation_cls": data["y_cls_val"]},
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    pred_reg_n, pred_cls_probs = model.predict(data["X_test"], verbose=0)
    pred_reg = (pred_reg_n.reshape(-1) * y_reg_std) + y_reg_mean
    pred_cls = np.argmax(pred_cls_probs, axis=1)

    rmse = float(np.sqrt(mean_squared_error(data["y_reg_test"], pred_reg)))
    mae = float(mean_absolute_error(data["y_reg_test"], pred_reg))
    r2 = float(r2_score(data["y_reg_test"], pred_reg))
    acc = float(accuracy_score(data["y_cls_test"], pred_cls))
    f1_macro = float(f1_score(data["y_cls_test"], pred_cls, average="macro"))
    f1_weighted = float(f1_score(data["y_cls_test"], pred_cls, average="weighted"))

    metrics = {
        "model_name": name,
        "params": int(model.count_params()),
        "est_int8_kb": round((model.count_params() + 1800) / 1024.0, 2),
        "test_rmse_pct": round(rmse, 4),
        "test_mae_pct": round(mae, 4),
        "test_r2": round(r2, 4),
        "test_accuracy": round(acc, 4),
        "test_f1_macro": round(f1_macro, 4),
        "test_f1_weighted": round(f1_weighted, 4),
        "epochs_trained": len(history.history["loss"]),
    }

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    logger.info(
        "  -> %s | RMSE: %.3f %% | R2: %.4f | Acc: %.2f %% | F1-macro: %.4f | Params: %d",
        name,
        rmse,
        r2,
        acc * 100.0,
        f1_macro,
        metrics["params"],
    )
    return model, metrics, hist_dict


def main() -> None:
    proc_dir = PROJECT_ROOT / "data" / "processed"
    raw_npz = np.load(proc_dir / "dataset_windowed.npz", allow_pickle=True)
    data = {k: raw_npz[k] for k in raw_npz.files}
    input_shape = tuple(data["X_train"].shape[1:])

    candidates = [
        ("TinyML_MLP", build_mlp_model(input_shape)),
        ("TinyML_Conv1D", build_cnn1d_model(input_shape)),
        ("TinyML_LSTM", build_lstm_model(input_shape)),
    ]

    results = []
    trained_models = {}
    histories = {}

    for name, model in candidates:
        m, metrics, hist = train_and_evaluate(name, model, data)
        results.append(metrics)
        trained_models[name] = m
        histories[name] = hist

    tflm_candidates = [r for r in results if r["model_name"] in ("TinyML_MLP", "TinyML_Conv1D")]
    best_entry = max(
        tflm_candidates,
        key=lambda r: (r["test_accuracy"] + 0.5 * r["test_f1_macro"] - 0.03 * r["test_rmse_pct"]),
    )
    best_name = best_entry["model_name"]
    best_model = trained_models[best_name]

    model_path = proc_dir / "tinyml_best_model.keras"
    best_model.save(model_path)

    comparison = {
        "selected_model": best_name,
        "selection_rationale": (
            "Modelo seleccionado por mayor precision predictiva, bajo RMSE y "
            "compatibilidad nativa con operadores INT8 de TFLite Micro en ESP32."
        ),
        "candidates": results,
    }
    (proc_dir / "model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    (proc_dir / "training_history.json").write_text(
        json.dumps(histories[best_name], indent=2), encoding="utf-8"
    )
    logger.info("Modelo ganador guardado: %s -> %s", best_name, model_path)


if __name__ == "__main__":
    main()
