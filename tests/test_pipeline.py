"""
test_pipeline.py
================
Suite de pruebas unitarias e integracion con pytest para verificar:
  1. Integridad del dataset fisico-agronomico (90 dias / 8.640 registros) y limpieza.
  2. Cuantizacion TinyML INT8: tamano < 40 KB, perdida de precision < 2 % vs Float32.
  3. Artefactos C++ para ESP32 (`scaler_params.h`, `model_data.h`).
  4. API REST local FastAPI: control de acceso por roles (Operador vs Administrador),
     persistencia NVS, exportacion CSV (INSAI) y mecanismos fail-safe / watchdog.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from user_app.backend.app import app, bridge

PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FW_INC_DIR = PROJECT_ROOT / "firmware_esp32" / "include"
METRICS_DIR = PROJECT_ROOT / "docs" / "metrics"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def login_token(client: TestClient, username: str, pin: str) -> str:
    res = client.post("/api/auth/login", json={"username": username, "pin": pin})
    assert res.status_code == 200
    return res.json()["token"]


# ----------------------------------------------------------------------
# 1. Pruebas del Pipeline de Datos y Preprocesamiento
# ----------------------------------------------------------------------
def test_dataset_dimensions_and_cleaning():
    raw_df = pd.read_csv(RAW_DIR / "caracas_cilantro_raw.csv")
    clean_df = pd.read_csv(PROC_DIR / "caracas_cilantro_clean.csv")
    scaler = json.loads((PROC_DIR / "scaler_params.json").read_text(encoding="utf-8"))

    assert len(raw_df) == 8640, "El dataset debe contener exactamente 90 dias (8.640 registros)."
    assert len(clean_df) == 8640
    assert clean_df["soil_moisture_pct"].isna().sum() == 0
    assert clean_df["air_temp_c"].isna().sum() == 0
    assert clean_df["air_humidity_pct"].isna().sum() == 0
    assert scaler["cleaning_rmse_clean"] < scaler["cleaning_rmse_raw"] * 0.5


def test_esp32_generated_headers():
    scaler_h = (FW_INC_DIR / "scaler_params.h").read_text(encoding="utf-8")
    model_h = (FW_INC_DIR / "model_data.h").read_text(encoding="utf-8")

    assert "TINYML_WINDOW_SIZE = 4" in scaler_h
    assert "FEATURE_MEAN" in scaler_h
    assert "g_tinyml_model_data[]" in model_h
    assert "g_tinyml_model_data_len" in model_h


# ----------------------------------------------------------------------
# 2. Pruebas de Cuantizacion TinyML INT8 y Metricas de Tesis
# ----------------------------------------------------------------------
def test_tinyml_quantization_constraints():
    quant = json.loads((PROC_DIR / "quantization_report.json").read_text(encoding="utf-8"))
    summary = json.loads((METRICS_DIR / "thesis_metrics_summary.json").read_text(encoding="utf-8"))

    # Presupuesto de memoria Flash (< 40 KB) y RAM (< 16 KB)
    assert quant["int8"]["size_kb"] < 40.0
    assert quant["int8"]["tensor_arena_kb"] < 16.0

    # Perdida de precision tras cuantizacion INT8 < 2 %
    assert quant["accuracy_drop_pct"] < 2.0
    assert quant["int8"]["accuracy"] >= 0.90
    assert quant["int8"]["r2"] >= 0.92
    assert quant["int8"]["rmse_pct"] <= 2.0

    # Beneficio agronomico y ahorro hidrico verificado
    water = summary["water_comparison_30d"]
    assert water["ahorro_hidrico_vs_temporizador_pct"] >= 20.0
    assert water["predictivo_tinyml"]["stress_events_steps"] == 0

    # Verificar que los 4 graficos 300 DPI existen
    for fname in [
        "01_training_loss_curves.png",
        "02_moisture_actual_vs_predicted.png",
        "03_confusion_matrix_int8.png",
        "04_water_savings_comparison.png",
    ]:
        assert (METRICS_DIR / fname).exists()


# ----------------------------------------------------------------------
# 3. Pruebas de API Local, Roles (RBAC), Watchdog y Fail-Safes
# ----------------------------------------------------------------------
def test_api_rbac_roles(client: TestClient):
    # Sin autenticacion -> 401
    res_unauth = client.post("/api/control/irrigate", json={"duration_sec": 30})
    assert res_unauth.status_code == 401

    op_token = login_token(client, "operador", "1234")
    adm_token = login_token(client, "agronomo", "2025")

    # Operador NO puede modificar umbrales ni inyectar escenarios -> 403
    res_op_cfg = client.put(
        "/api/config",
        headers={"Authorization": f"Bearer {op_token}"},
        json={"soil_opt_min": 56.0},
    )
    assert res_op_cfg.status_code == 403

    res_op_scen = client.post(
        "/api/simulator/scenario",
        headers={"Authorization": f"Bearer {op_token}"},
        json={"scenario": "hot_dry_day"},
    )
    assert res_op_scen.status_code == 403

    # Administrador SI puede actualizar umbrales (con validacion de coherencia)
    res_bad_cfg = client.put(
        "/api/config",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={"soil_critical": 60.0, "soil_opt_min": 55.0, "soil_opt_max": 75.0},
    )
    assert res_bad_cfg.status_code == 422

    res_ok_cfg = client.put(
        "/api/config",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={"soil_critical": 42.0, "soil_opt_min": 55.0, "soil_opt_max": 75.0, "max_irrigation_sec": 120},
    )
    assert res_ok_cfg.status_code == 200
    assert res_ok_cfg.json()["max_irrigation_sec"] == 120


def test_watchdog_and_failsafe_mechanisms(client: TestClient):
    op_token = login_token(client, "operador", "1234")
    adm_token = login_token(client, "agronomo", "2025")
    op_hdr = {"Authorization": f"Bearer {op_token}"}
    adm_hdr = {"Authorization": f"Bearer {adm_token}"}

    # Asegurar estado normal
    client.post("/api/simulator/scenario", headers=adm_hdr, json={"scenario": "recover_normal"})

    # 1. Watchdog anti-inundacion: solicitar 300s cuando max_irrigation_sec=120 -> acota a 120s
    res_wd = client.post("/api/control/irrigate", headers=op_hdr, json={"duration_sec": 300})
    assert res_wd.status_code == 200
    assert res_wd.json()["duration_sec"] == 120

    # 2. Fallo de sensor de suelo -> activa FAIL_SAFE y bloquea riego manual (409)
    res_flt = client.post(
        "/api/simulator/scenario", headers=adm_hdr, json={"scenario": "soil_sensor_fault"}
    )
    assert res_flt.status_code == 200
    assert res_flt.json()["fsm_state"] == "FAIL_SAFE"
    assert res_flt.json()["actuator"]["valve_open"] is False

    res_blocked = client.post("/api/control/irrigate", headers=op_hdr, json={"duration_sec": 30})
    assert res_blocked.status_code == 409

    # 3. Restaurar y probar Parada de Emergencia
    client.post("/api/simulator/scenario", headers=adm_hdr, json={"scenario": "recover_normal"})
    res_es = client.post("/api/control/emergency-stop", headers=op_hdr, json={"active": True})
    assert res_es.status_code == 200
    assert res_es.json()["fsm_state"] == "EMERGENCY_STOP"

    res_es_block = client.post("/api/control/irrigate", headers=op_hdr, json={"duration_sec": 20})
    assert res_es_block.status_code == 409

    # Liberar parada de emergencia
    client.post("/api/control/emergency-stop", headers=op_hdr, json={"active": False})

    # 4. Corte electrico de 2 horas -> persistencia y recuperacion automatica
    res_pwr = client.post(
        "/api/simulator/scenario", headers=adm_hdr, json={"scenario": "power_outage_2h"}
    )
    assert res_pwr.status_code == 200
    assert res_pwr.json()["config"]["max_irrigation_sec"] == 120

    # 5. Exportacion CSV normativa INSAI
    res_csv = client.get("/api/logs/export.csv")
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.headers["content-type"]
    assert "event_type" in res_csv.text
    assert "POWER_RECOVERY" in res_csv.text
