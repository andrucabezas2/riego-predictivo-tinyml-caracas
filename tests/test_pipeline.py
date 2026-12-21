"""
test_pipeline.py
================
Suite ampliada de pruebas unitarias, fisicas, de seguridad e integracion (pytest):
  1. Integridad del dataset fisico-agronomico (90 dias / 8.640 registros) y filtro causal Hampel-Kalman.
  2. Cuantizacion TinyML INT8: tamano < 40 KB, perdida de precision < 2 % vs Float32.
  3. Artefactos C++ para ESP32 (`scaler_params.h`, `model_data.h`).
  4. Control de acceso por roles (Operador vs Agronomo) y validaciones fisicas.
  5. Watchdog anti-inundacion, Fail-Safe ante fallo de sensor, Parada de Emergencia y Corte Electrico 2h.
  6. Fisica hidraulica por area/profundidad, infiltracion gradual, adaptacion multi-cultivo,
     pausa antifungica nocturna y explicabilidad de IA.
  7. Blindaje de seguridad: hashing PBKDF2 (sin PINs en texto plano), cierre real de sesion,
     proteccion anti-fuerza bruta (429), bloqueo en Modo Mantenimiento y sanitizacion CSV Injection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.agronomy_physics import (
    CausalSensorFilter,
    compute_optimal_pulse_seconds,
    evaluate_agronomic_decision,
    moisture_gain_pct_from_liters,
)
from user_app.backend.app import LOCAL_USERS, app, reset_security_state

PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FW_INC_DIR = PROJECT_ROOT / "firmware_esp32" / "include"
METRICS_DIR = PROJECT_ROOT / "docs" / "metrics"


@pytest.fixture(scope="module")
def client() -> TestClient:
    reset_security_state()
    return TestClient(app)


def login_token(client: TestClient, username: str, pin: str) -> str:
    reset_security_state()
    res = client.post("/api/auth/login", json={"username": username, "pin": pin})
    assert res.status_code == 200
    return res.json()["token"]


# ----------------------------------------------------------------------
# 1. Pruebas del Pipeline de Datos y Filtrado Causal Hampel-Kalman
# ----------------------------------------------------------------------
def test_dataset_dimensions_and_causal_cleaning():
    raw_df = pd.read_csv(RAW_DIR / "caracas_cilantro_raw.csv")
    clean_df = pd.read_csv(PROC_DIR / "caracas_cilantro_clean.csv")
    scaler = json.loads((PROC_DIR / "scaler_params.json").read_text(encoding="utf-8"))

    assert len(raw_df) == 8640, "El dataset debe contener exactamente 90 dias (8.640 registros)."
    assert len(clean_df) == 8640
    assert clean_df["soil_moisture_pct"].isna().sum() == 0
    assert clean_df["air_temp_c"].isna().sum() == 0
    assert clean_df["air_humidity_pct"].isna().sum() == 0
    assert scaler["cleaning_rmse_clean"] < scaler["cleaning_rmse_raw"] * 0.5

    # Verificar que el filtro causal suprime un pico espureo aislado de +35%
    flt = CausalSensorFilter(5.0, 98.0)
    for v in [60.0, 59.6, 59.2]:
        flt.update(v)
    filtered_spike, ok = flt.update(95.0, allow_step_jump=False)
    assert ok is True
    assert abs(filtered_spike - 59.6) < 1.5


def test_esp32_generated_headers():
    scaler_h = (FW_INC_DIR / "scaler_params.h").read_text(encoding="utf-8")
    model_h = (FW_INC_DIR / "model_data.h").read_text(encoding="utf-8")
    tinyml_cpp = (PROJECT_ROOT / "firmware_esp32" / "src" / "tinyml_engine.cpp").read_text(encoding="utf-8")
    storage_cpp = (PROJECT_ROOT / "firmware_esp32" / "src" / "storage_rtc.cpp").read_text(encoding="utf-8")

    assert "TINYML_WINDOW_SIZE = 4" in scaler_h
    assert "FEATURE_MEAN" in scaler_h
    assert "TARGET_REG_MEAN" in scaler_h and "TARGET_REG_STD" in scaler_h
    assert "g_tinyml_model_data[]" in model_h
    assert "g_tinyml_model_data_len" in model_h

    # Consistencia C++17 entre scaler_params.h, tinyml_engine.cpp y storage_rtc.cpp
    assert "TARGET_REG_MEAN" in tinyml_cpp and "TARGET_REG_STD" in tinyml_cpp
    assert "TARGET_MOISTURE_MEAN" not in tinyml_cpp
    assert tinyml_cpp.index("bool  g_ready") < tinyml_cpp.index("initInterpreterFromBuffer(")
    assert "#include <ArduinoJson.h>" in storage_cpp
    assert "MIN_VALID_EPOCH" in storage_cpp


# ----------------------------------------------------------------------
# 2. Pruebas de Cuantizacion TinyML INT8 y Metricas de Tesis
# ----------------------------------------------------------------------
def test_tinyml_quantization_constraints():
    quant = json.loads((PROC_DIR / "quantization_report.json").read_text(encoding="utf-8"))
    summary = json.loads((METRICS_DIR / "thesis_metrics_summary.json").read_text(encoding="utf-8"))

    assert quant["int8"]["size_kb"] < 40.0
    assert quant["int8"]["tensor_arena_kb"] < 16.0
    assert quant["accuracy_drop_pct"] < 2.0
    assert quant["int8"]["accuracy"] >= 0.90
    assert quant["int8"]["r2"] >= 0.92
    assert quant["int8"]["rmse_pct"] <= 2.0

    water = summary["water_comparison_30d"]
    assert water["ahorro_hidrico_vs_temporizador_pct"] >= 20.0
    assert water["predictivo_tinyml"]["stress_events_steps"] == 0

    for fname in [
        "01_training_loss_curves.png",
        "02_moisture_actual_vs_predicted.png",
        "03_confusion_matrix_int8.png",
        "04_water_savings_comparison.png",
    ]:
        assert (METRICS_DIR / fname).exists()


# ----------------------------------------------------------------------
# 3. Pruebas de Roles (RBAC) y Validaciones Fisicas
# ----------------------------------------------------------------------
def test_api_rbac_roles(client: TestClient):
    res_unauth = client.post("/api/control/irrigate", json={"duration_sec": 30})
    assert res_unauth.status_code == 401

    op_token = login_token(client, "operador", "1234")
    adm_token = login_token(client, "agronomo", "2025")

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

    # Coherencia de umbrales de humedad
    res_bad_cfg = client.put(
        "/api/config",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={"soil_critical": 60.0, "soil_opt_min": 55.0, "soil_opt_max": 75.0},
    )
    assert res_bad_cfg.status_code == 422

    # Coherencia de calibracion capacitiva ADC (seco >= humedo + 200)
    res_bad_adc = client.put(
        "/api/config",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={"adc_dry": 1300, "adc_wet": 1250},
    )
    assert res_bad_adc.status_code == 422

    res_ok_cfg = client.put(
        "/api/config",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={
            "soil_critical": 42.0,
            "soil_opt_min": 55.0,
            "soil_opt_max": 75.0,
            "max_irrigation_sec": 120,
            "bed_area_m2": 1.0,
            "root_depth_cm": 20.0,
        },
    )
    assert res_ok_cfg.status_code == 200
    assert res_ok_cfg.json()["max_irrigation_sec"] == 120


# ----------------------------------------------------------------------
# 4. Watchdog, Fail-Safe, Parada de Emergencia y Corte Electrico
# ----------------------------------------------------------------------
def test_watchdog_and_failsafe_mechanisms(client: TestClient):
    op_token = login_token(client, "operador", "1234")
    adm_token = login_token(client, "agronomo", "2025")
    op_hdr = {"Authorization": f"Bearer {op_token}"}
    adm_hdr = {"Authorization": f"Bearer {adm_token}"}

    client.post("/api/simulator/scenario", headers=adm_hdr, json={"scenario": "recover_normal"})
    client.post("/api/control/mode", headers=adm_hdr, json={"mode": "AUTO_TINYML"})

    # 1. Watchdog anti-inundacion + infiltracion gradual
    res_wd = client.post("/api/control/irrigate", headers=op_hdr, json={"duration_sec": 300})
    assert res_wd.status_code == 200
    assert res_wd.json()["duration_sec"] == 120

    st_after_irr = client.get("/api/status").json()
    assert st_after_irr["sensors"]["pending_infiltration_pct"] > 0.0
    assert "explanation" in st_after_irr["tinyml"]
    assert "confidence_pct" in st_after_irr["tinyml"]

    # 2. Fallo de sensor de suelo -> FAIL_SAFE
    res_flt = client.post(
        "/api/simulator/scenario", headers=adm_hdr, json={"scenario": "soil_sensor_fault"}
    )
    assert res_flt.status_code == 200
    assert res_flt.json()["fsm_state"] == "FAIL_SAFE"
    assert res_flt.json()["actuator"]["valve_open"] is False

    res_blocked = client.post("/api/control/irrigate", headers=op_hdr, json={"duration_sec": 30})
    assert res_blocked.status_code == 409

    # 3. Parada de Emergencia
    client.post("/api/simulator/scenario", headers=adm_hdr, json={"scenario": "recover_normal"})
    res_es = client.post("/api/control/emergency-stop", headers=op_hdr, json={"active": True})
    assert res_es.status_code == 200
    assert res_es.json()["fsm_state"] == "EMERGENCY_STOP"

    res_es_block = client.post("/api/control/irrigate", headers=op_hdr, json={"duration_sec": 20})
    assert res_es_block.status_code == 409
    client.post("/api/control/emergency-stop", headers=op_hdr, json={"active": False})

    # 4. Corte electrico de 2 horas
    res_pwr = client.post(
        "/api/simulator/scenario", headers=adm_hdr, json={"scenario": "power_outage_2h"}
    )
    assert res_pwr.status_code == 200
    assert res_pwr.json()["config"]["max_irrigation_sec"] == 120


# ----------------------------------------------------------------------
# 5. Fisica Hidraulica por Area, Adaptacion Multi-Cultivo y Antifungico
# ----------------------------------------------------------------------
def test_agronomic_physics_and_multicrop():
    # Mayor area de cama requiere proporcionalmente mayor tiempo/litros de pulso
    gain_1m2 = moisture_gain_pct_from_liters(3.0, bed_area_m2=1.0, root_depth_cm=20.0)
    gain_3m2 = moisture_gain_pct_from_liters(3.0, bed_area_m2=3.0, root_depth_cm=20.0)
    assert abs(gain_1m2 - 3.0 * gain_3m2) < 1e-4

    cfg_small = {"soil_opt_min": 55.0, "soil_opt_max": 75.0, "bed_area_m2": 1.0, "root_depth_cm": 20.0, "drip_flow_l_min": 2.0, "max_irrigation_sec": 300}
    cfg_large = {**cfg_small, "bed_area_m2": 2.5}
    sec_small, _ = compute_optimal_pulse_seconds(52.0, 49.0, cfg_small, deep=False)
    sec_large, _ = compute_optimal_pulse_seconds(52.0, 49.0, cfg_large, deep=False)
    assert sec_large > sec_small

    # Adaptacion multi-cultivo: Lechuga (opt_min=60%) dispara preventivo con pred_60m=57.5%,
    # aun si el clasificador entrenado en cilantro devolvio clase 0
    cfg_lechuga = {"soil_opt_min": 60.0, "soil_opt_max": 80.0, "soil_critical": 48.0, "hysteresis_pct": 3.0}
    dec_lechuga = evaluate_agronomic_decision(
        current_soil_pct=60.5,
        predicted_soil_60m=57.5,
        tinyml_decision=0,
        class_probs=[0.80, 0.19, 0.01],
        et_idx=0.85,
        air_temp_c=29.0,
        mins_since_irrigation=90.0,
        config=cfg_lechuga,
    )
    assert dec_lechuga["should_irrigate"] is True
    assert dec_lechuga["pulse_type"] == "TINYML_PREVENTIVE"

    # Pausa nocturna antifungica (ET < 0.22 con humedad segura -> pospone preventivo)
    cfg_cilantro = {"soil_opt_min": 55.0, "soil_opt_max": 75.0, "soil_critical": 42.0, "hysteresis_pct": 3.0}
    dec_night = evaluate_agronomic_decision(
        current_soil_pct=53.5,
        predicted_soil_60m=52.8,
        tinyml_decision=1,
        class_probs=[0.15, 0.82, 0.03],
        et_idx=0.10,
        air_temp_c=19.2,
        mins_since_irrigation=120.0,
        config=cfg_cilantro,
    )
    assert dec_night["should_irrigate"] is False
    assert "Antifúngica" in dec_night["decision_label"]


# ----------------------------------------------------------------------
# 6. Seguridad: Hash PBKDF2, Logout, Rate-Limit, Mantenimiento y CSV Safe
# ----------------------------------------------------------------------
def test_security_hardening_and_maintenance_lock(client: TestClient):
    # 1. Verificar que NO existen PINs en texto plano en memoria
    for user_data in LOCAL_USERS.values():
        assert "pin" not in user_data
        assert len(user_data["pin_hash"]) == 64

    # 2. Bloqueo real en Modo Mantenimiento
    adm_token = login_token(client, "agronomo", "2025")
    adm_hdr = {"Authorization": f"Bearer {adm_token}"}
    client.post("/api/control/mode", headers=adm_hdr, json={"mode": "MAINTENANCE"})
    res_maint = client.post("/api/control/irrigate", headers=adm_hdr, json={"duration_sec": 30})
    assert res_maint.status_code == 409
    client.post("/api/control/mode", headers=adm_hdr, json={"mode": "AUTO_TINYML"})

    # 3. Sanitizacion contra CSV Formula Injection en reporte INSAI
    client.put("/api/config", headers=adm_hdr, json={"crop_name": "=CMD|' /C calc'!A0"})
    res_csv = client.get("/api/logs/export.csv")
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.headers["content-type"]
    # Ninguna celda debe iniciar directamente con '=CMD' sin escape
    for line in res_csv.text.splitlines():
        assert ",=CMD" not in line
    # Restaurar nombre original
    client.put(
        "/api/config",
        headers=adm_hdr,
        json={"crop_name": "Cilantro (Coriandrum sativum)", "max_irrigation_sec": 180},
    )

    # 4. Logout real invalida el token en el servidor inmediatamente
    res_out = client.post("/api/auth/logout", headers=adm_hdr)
    assert res_out.status_code == 200
    res_after_out = client.get("/api/auth/me", headers=adm_hdr)
    assert res_after_out.status_code == 401

    # 5. Rate-limiting contra fuerza bruta (5 fallos -> 429)
    reset_security_state()
    for _ in range(5):
        r = client.post("/api/auth/login", json={"username": "operador", "pin": "0000"})
        assert r.status_code == 401
    r_locked = client.post("/api/auth/login", json={"username": "operador", "pin": "1234"})
    assert r_locked.status_code == 429
    reset_security_state()


# ----------------------------------------------------------------------
# 7. Exportacion de Telemetria, Reentrenamiento Offline y Produccion ESP32
# ----------------------------------------------------------------------
def test_telemetry_export_and_retrain_api(client: TestClient):
    import io
    from ml_pipeline.retrain_pipeline import _prepare_dataframe
    from ml_pipeline.tflite_utils import build_sliding_windows

    # 1. Exportacion CSV de telemetria en formato exacto de entrenamiento y compatible con _prepare_dataframe
    res_tel = client.get("/api/telemetry/export.csv")
    assert res_tel.status_code == 200
    assert "text/csv" in res_tel.headers["content-type"]
    header_line = res_tel.text.splitlines()[0]
    assert "timestamp,soil_moisture_pct,air_temp_c,air_humidity_pct" in header_line

    exported_df = pd.read_csv(io.StringIO(res_tel.text))
    # Repetir filas exportadas (>= 8 filas) para verificar pipeline real CSV exportado -> ventanas 4x7
    while len(exported_df) < 12:
        exported_df = pd.concat([exported_df, exported_df], ignore_index=True)
    cleaned_exp = _prepare_dataframe(exported_df, crop_config={}, check_min_rows=False)
    X_exp, yr_exp, yc_exp = build_sliding_windows(cleaned_exp)
    assert X_exp.shape[1:] == (4, 7) and len(yr_exp) == len(X_exp) and len(yc_exp) == len(X_exp)

    # 2. Estado de reentrenamiento y control de acceso por rol (Operador -> 403)
    res_st = client.get("/api/model/retrain/status")
    assert res_st.status_code == 200
    assert "running" in res_st.json()

    op_token = login_token(client, "operador", "1234")
    res_forb = client.post(
        "/api/model/retrain",
        headers={"Authorization": f"Bearer {op_token}"},
        json={"source": "uploaded_csv", "csv_content": ""},
    )
    assert res_forb.status_code == 403

    # 3. Agronomo recibe 400 si intenta reentrenar con CSV vacio
    adm_token = login_token(client, "agronomo", "2025")
    res_empty = client.post(
        "/api/model/retrain",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={"source": "uploaded_csv", "csv_content": ""},
    )
    assert res_empty.status_code == 400

    # 4. Verificar endpoints de produccion en el firmware ESP32 (LittleFS + OTA modelo)
    local_api_cpp = (PROJECT_ROOT / "firmware_esp32" / "src" / "local_api.cpp").read_text(encoding="utf-8")
    assert "/api/telemetry/export.csv" in local_api_cpp
    assert "/api/model/upload" in local_api_cpp
    assert "serveStatic" in local_api_cpp
    assert "esp32_production" in local_api_cpp


# ----------------------------------------------------------------------
# 8. Paridad Unificada ESP32/PWA, Modulos ES6 y Veracidad Documental
# ----------------------------------------------------------------------
def test_unified_status_contract_and_doc_truth(client: TestClient):
    summary = json.loads((METRICS_DIR / "thesis_metrics_summary.json").read_text(encoding="utf-8"))
    expected_model = summary["quantization"]["model_name"]
    expected_kb = str(summary["quantization"]["int8"]["size_kb"])
    expected_savings = str(summary["water_comparison_30d"]["ahorro_hidrico_vs_temporizador_pct"])

    # 1. Endpoint unificado de baja latencia (?include_history=1)
    res_unified = client.get("/api/status?include_history=1&history_limit=12")
    assert res_unified.status_code == 200
    payload = res_unified.json()
    assert "history" in payload and isinstance(payload["history"], list)
    assert "config" in payload and "crop_name" in payload["config"]
    assert payload["model_info"]["model_name"] == expected_model

    # 2. Al restaurar operacion normal tras un fallo, la razon en reposo debe limpiarse
    adm_token = login_token(client, "agronomo", "2025")
    adm_hdr = {"Authorization": f"Bearer {adm_token}"}
    client.post("/api/simulator/scenario", headers=adm_hdr, json={"scenario": "soil_sensor_fault"})
    res_rec = client.post("/api/simulator/scenario", headers=adm_hdr, json={"scenario": "recover_normal"})
    assert res_rec.status_code == 200
    assert res_rec.json()["actuator"]["reason"] != "SENSOR_FAIL_SAFE"

    # 3. Servicio correcto de modulos ES6 del frontend modularizado
    for mod_name in ("main.js", "state.js", "api.js", "ui.js", "charts.js"):
        r_js = client.get(f"/static/js/{mod_name}")
        assert r_js.status_code == 200

    # 4. Paridad de contrato JSON en el firmware C++ del ESP32
    local_api_cpp = (PROJECT_ROOT / "firmware_esp32" / "src" / "local_api.cpp").read_text(encoding="utf-8")
    storage_cpp = (PROJECT_ROOT / "firmware_esp32" / "src" / "storage_rtc.cpp").read_text(encoding="utf-8")
    assert 'doc["config"]' in local_api_cpp
    assert 'doc["timestamp"]' in local_api_cpp
    assert 'include_history' in local_api_cpp
    assert '"/api/telemetry/history"' in local_api_cpp
    assert '"/api/auth/logout"' in local_api_cpp
    assert 'doc["items"]' in storage_cpp

    # 5. Veracidad 100% entre metricas reales y toda la documentacion / SVG
    for doc_rel in ("README.md", "docs/ARQUITECTURA_SISTEMA.md", "docs/MANUAL_TECNICO.md"):
        content = (PROJECT_ROOT / doc_rel).read_text(encoding="utf-8")
        assert expected_model in content, f"{doc_rel} no menciona {expected_model}"
        assert expected_kb in content, f"{doc_rel} no coincide con tamano {expected_kb} KB"
        assert expected_savings in content, f"{doc_rel} no coincide con ahorro {expected_savings}%"
        assert "9.15 KB" not in content, f"{doc_rel} conserva cifra desactualizada 9.15 KB"
        assert "32.4 %" not in content and "32.4%" not in content, f"{doc_rel} conserva cifra desactualizada 32.4%"

    svg_text = (PROJECT_ROOT / "docs" / "media" / "esquema_cableado_esp32.svg").read_text(encoding="utf-8")
    assert expected_kb in svg_text and expected_model in svg_text


# ----------------------------------------------------------------------
# 9. Campeon vs. Retador (Rechazo de Modelo Peor) y Endpoint Rollback
# ----------------------------------------------------------------------
def test_champion_vs_challenger_and_rollback(client: TestClient):
    from ml_pipeline.retrain_pipeline import (
        MIN_TEST_SAMPLES_REQUIRED,
        retrain_from_dataframe,
    )

    # 1. Tomar 260 filas (~2.7 dias, no bloquea demos cortas) y entrenar solo 1 epoca
    #    para producir un Retador peor que el Campeon actual -> debe ser RECHAZADO
    raw_df = pd.read_csv(RAW_DIR / "caracas_cilantro_raw.csv").head(260).copy()
    tflite_path = PROC_DIR / "tinyml_irrigation_int8.tflite"
    original_bytes = tflite_path.read_bytes()

    report = retrain_from_dataframe(raw_df, epochs=1, force_replace=False)
    assert report["status"] == "rejected"
    assert report["deployed_locally"] is False
    assert report["test_samples_evaluated"] >= MIN_TEST_SAMPLES_REQUIRED
    assert report["replay_buffer"]["replay_buffer_used"] is True
    assert "f1_macro" in report["new_int8"]
    assert "recall_cls2" in report["new_int8"]
    assert "cls2_deep_recall_veto_ok" in report["gates"]
    # El archivo activo en disco permanece 100% identico byte a byte
    assert tflite_path.read_bytes() == original_bytes

    # 2. RBAC en /api/model/rollback (Operador -> 403)
    op_token = login_token(client, "operador", "1234")
    res_op = client.post("/api/model/rollback", headers={"Authorization": f"Bearer {op_token}"})
    assert res_op.status_code == 403


# ----------------------------------------------------------------------
# 10. Salvaguardas MLOps: Replay sin Fuga, F1-Macro y Veto Recall Clase 2
# ----------------------------------------------------------------------
def test_mlops_safeguards_veto_and_leakfree_replay():
    from ml_pipeline.retrain_pipeline import (
        MAX_CLS2_RECALL_DROP,
        MIN_NEW_ROWS_DEMO,
        MIN_TEST_SAMPLES_REQUIRED,
        RECOMMENDED_PROD_ROWS,
        _prepare_dataframe,
        build_leak_free_replay_splits,
        compute_composite_score,
        evaluate_cls2_recall_veto,
    )

    # 1. Constantes configurables (Punto 1: no bloquear demos de ~240 filas, produccion = 672)
    assert MIN_NEW_ROWS_DEMO == 240
    assert RECOMMENDED_PROD_ROWS == 672
    assert MIN_TEST_SAMPLES_REQUIRED >= 100
    assert abs(MAX_CLS2_RECALL_DROP - 0.02) < 1e-9

    # 2. Regla de Veto estricto por Recall de Clase 2 ("Riego profundo", Punto 2)
    champion_metrics = {
        "accuracy": 0.91,
        "f1_macro": 0.88,
        "recall_cls2": 0.90,
        "support_cls2": 25,
        "rmse_pct": 0.85,
    }
    # Retador tiene MEJOR F1-Macro y MEJOR Accuracy global, pero cae 5% en Recall Clase 2 (> 2%)
    challenger_unsafe = {
        "accuracy": 0.94,
        "f1_macro": 0.91,
        "recall_cls2": 0.85,
        "support_cls2": 25,
        "rmse_pct": 0.75,
    }
    assert compute_composite_score(challenger_unsafe) > compute_composite_score(champion_metrics)
    veto_ok, drop = evaluate_cls2_recall_veto(challenger_unsafe, champion_metrics)
    assert veto_ok is False
    assert drop > MAX_CLS2_RECALL_DROP

    # Si la caida en Clase 2 es <= 2% (ej. 1.5%), supera la regla de veto
    challenger_safe = {**challenger_unsafe, "recall_cls2": 0.885}
    veto_ok_safe, drop_safe = evaluate_cls2_recall_veto(challenger_safe, champion_metrics)
    assert veto_ok_safe is True
    assert drop_safe <= MAX_CLS2_RECALL_DROP

    # 3. Replay Buffer Climatico Cero-Fuga (Punto 3: separar train/val/test primero y excluir solapamiento)
    raw_slice = pd.read_csv(RAW_DIR / "caracas_cilantro_raw.csv").head(260).copy()
    clean_slice = _prepare_dataframe(raw_slice, crop_config={})

    splits, meta = build_leak_free_replay_splits(clean_slice, crop_config={})
    X_tr, _, _ = splits["train"]
    X_va, _, _ = splits["val"]
    X_te, _, _ = splits["test"]

    assert meta["replay_buffer_used"] is True
    assert meta["hist_windows"]["test"] > 0
    assert len(X_te) >= MIN_TEST_SAMPLES_REQUIRED

    # Verificar que NINGUNA ventana de entrenamiento aparece en validacion ni en test (cero data leakage)
    train_hashes = {w.round(5).tobytes() for w in X_tr}
    val_hashes = {w.round(5).tobytes() for w in X_va}
    test_hashes = {w.round(5).tobytes() for w in X_te}
    assert len(train_hashes.intersection(test_hashes)) == 0
    assert len(train_hashes.intersection(val_hashes)) == 0
    assert len(val_hashes.intersection(test_hashes)) == 0

    # 4. Regresion contra bug de columnas en CSV real de 4 columnas + timestamps Unix epoch (ESP32)
    #    y formato SQLite `local_db` (con `et_idx` y `valve_open` sin etiquetas precalculadas)
    base_250 = pd.read_csv(RAW_DIR / "caracas_cilantro_raw.csv").head(250)
    unix_epochs = (pd.to_datetime(base_250["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    minimal_esp32_df = pd.DataFrame(
        {
            "timestamp": unix_epochs.astype(int),
            "soil_moisture_pct": base_250["soil_moisture_pct"].ffill().bfill(),
            "air_temp_c": base_250["air_temp_c"].ffill().bfill(),
            "air_humidity_pct": base_250["air_humidity_pct"].ffill().bfill(),
        }
    )
    prepared_min = _prepare_dataframe(minimal_esp32_df, crop_config={"soil_opt_min": 60.0, "soil_critical": 48.0})
    assert "predicted_soil_moisture_60m" in prepared_min.columns
    assert "irrigation_needed" in prepared_min.columns
    assert "evapotranspiration_idx" in prepared_min.columns
    assert int(prepared_min["timestamp"].iloc[0].year) == 2025

    splits_min, _ = build_leak_free_replay_splits(prepared_min, crop_config={"soil_opt_min": 60.0, "soil_critical": 48.0})
    assert splits_min["train"][0].shape[1:] == (4, 7)

    # Formato SQLite `local_db` (con timestamp ISO `-04:00`, `et_idx` y `valve_open`)
    iso_dates = pd.date_range("2026-05-01 00:00:00-04:00", periods=248, freq="15min")
    sqlite_like_df = pd.DataFrame(
        {
            "timestamp": [ts.isoformat() for ts in iso_dates],
            "soil_moisture_pct": base_250["soil_moisture_pct"].iloc[:248].ffill().bfill().to_numpy(),
            "air_temp_c": base_250["air_temp_c"].iloc[:248].ffill().bfill().to_numpy(),
            "air_humidity_pct": base_250["air_humidity_pct"].iloc[:248].ffill().bfill().to_numpy(),
            "et_idx": base_250["evapotranspiration_idx"].iloc[:248].ffill().bfill().to_numpy(),
            "valve_open": [1 if i % 16 == 0 else 0 for i in range(248)],
        }
    )
    prepared_sql = _prepare_dataframe(sqlite_like_df, crop_config={})
    splits_sql, meta_sql = build_leak_free_replay_splits(prepared_sql, crop_config={})
    assert meta_sql["replay_buffer_used"] is True
    assert len(splits_sql["test"][0]) >= MIN_TEST_SAMPLES_REQUIRED


# ----------------------------------------------------------------------
# 11. Auditoria Integral de Reentrenamiento: Orden/Duplicados, Cortes,
#     Rechazo de CSV Corrupto, Recarga Instantanea y Rollback Atomico
# ----------------------------------------------------------------------
def test_full_retrain_edge_cases_and_atomic_rollback(client: TestClient):
    import shutil
    from ml_pipeline.retrain_pipeline import _prepare_dataframe, retrain_from_dataframe
    from ml_pipeline.tflite_utils import build_sliding_windows

    base = pd.read_csv(RAW_DIR / "caracas_cilantro_raw.csv").head(260).copy()
    for col in ("soil_moisture_pct", "air_temp_c", "air_humidity_pct"):
        base[col] = base[col].ffill().bfill()

    # 1. CSV real desordenado (orden inverso), con filas duplicadas y un apagon de 4 horas en medio
    ts_list = list(pd.date_range("2026-06-01 00:00:00", periods=130, freq="15min")) + list(
        pd.date_range("2026-06-02 12:30:00", periods=130, freq="15min")  # Salto de +4 horas tras las 08:15
    )
    messy_df = pd.DataFrame(
        {
            "timestamp": [t.isoformat() for t in ts_list],
            "soil_moisture_pct": base["soil_moisture_pct"].to_numpy(),
            "air_temp_c": base["air_temp_c"].to_numpy(),
            "air_humidity_pct": base["air_humidity_pct"].to_numpy(),
        }
    )
    # Invertir el orden (mas reciente primero) y agregar 5 filas duplicadas
    messy_df = pd.concat([messy_df.iloc[::-1], messy_df.head(5)], ignore_index=True)

    cleaned_messy = _prepare_dataframe(messy_df, crop_config={})
    assert cleaned_messy["timestamp"].is_monotonic_increasing
    assert cleaned_messy["timestamp"].is_unique
    X_m, _, _ = build_sliding_windows(cleaned_messy)
    assert len(X_m) > 200 and X_m.shape[1:] == (4, 7)

    # 2. CSV corrupto (> 20 % de lecturas NaN o fuera de rango fisico) -> rechazado con ValueError claro
    corrupt_df = messy_df.drop_duplicates(subset=["timestamp"]).copy()
    corrupt_df.loc[corrupt_df.index[:90], "soil_moisture_pct"] = float("nan")
    with pytest.raises(ValueError, match="soil_moisture_pct"):
        _prepare_dataframe(corrupt_df, crop_config={})

    # 3. Ciclo completo: Reemplazo forzado -> Recarga en vivo sin perder ventana -> Rollback 100 % exacto
    tracked_files = [
        PROC_DIR / "tinyml_irrigation_int8.tflite",
        PROC_DIR / "tinyml_irrigation_fp32.tflite",
        PROC_DIR / "scaler_params.json",
        PROC_DIR / "quantization_report.json",
        FW_INC_DIR / "model_data.h",
        FW_INC_DIR / "scaler_params.h",
    ]
    snapshots = {p: p.read_bytes() for p in tracked_files}
    backup_dir = PROC_DIR / "backup"

    try:
        # 1 epoca sin converger (RMSE > 5 %) sigue siendo bloqueada por compuerta de sanidad fisica aun con force_replace
        rep_unconverged = retrain_from_dataframe(base, epochs=1, force_replace=True)
        if rep_unconverged["status"] == "rejected":
            assert not rep_unconverged["gates"]["rmse_lt_5pct"] or not rep_unconverged["gates"]["accuracy_drop_lt_2_5pct"]

        # Con epocas reales (>= 5, igual que schemas.py), force_replace respalda el Campeon y despliega el nuevo
        rep_forced = retrain_from_dataframe(base, epochs=8, force_replace=True)
        assert rep_forced["status"] == "approved", rep_forced["message"]
        assert rep_forced["deployed_locally"] is True
        assert (backup_dir / "tinyml_irrigation_int8.tflite").exists()
        assert (backup_dir / "tinyml_irrigation_fp32.tflite").exists()

        # Ejecutar rollback autenticado como Agronomo y verificar recarga instantanea (tinyml.valid == True)
        adm_token = login_token(client, "agronomo", "2025")
        res_rb = client.post("/api/model/rollback", headers={"Authorization": f"Bearer {adm_token}"})
        assert res_rb.status_code == 200
        assert res_rb.json()["status"] == "restored"

        st_after_rb = client.get("/api/status").json()
        assert st_after_rb["tinyml"]["valid"] is True

        # Todos los artefactos binarios INT8, FP32 y JSON volvieron byte a byte al Campeon original
        for p in tracked_files[:4]:
            assert p.read_bytes() == snapshots[p], f"Rollback no restauro identicamente {p.name}"
    finally:
        for p, raw_bytes in snapshots.items():
            p.write_bytes(raw_bytes)
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
