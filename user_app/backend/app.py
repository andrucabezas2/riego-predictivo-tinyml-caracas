"""
app.py
======
Servidor local FastAPI (100 % offline en LAN / Wi-Fi AP del invernadero) para
la gestion del Sistema Predictivo de Riego TinyML.

Arquitectura modular limpia:
- `security.py`: PBKDF2-SHA256, tokens con TTL, rate-limiting y CSV safe.
- `schemas.py`: Modelos Pydantic sincronizados con PWA y firmware ESP32.
- `simulator_bridge.py`: Emulador causal TinyML INT8 + persistencia NVS/SQLite.
"""

from __future__ import annotations

import csv
import io
import json
import threading
from typing import Any, Optional

import httpx
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

try:
    from user_app.backend.schemas import (
        ConfigUpdateRequest,
        DeployEsp32Request,
        EmergencyRequest,
        LoginRequest,
        ManualIrrigateRequest,
        ModeChangeRequest,
        RetrainRequest,
        ScenarioRequest,
    )
    from user_app.backend.security import (
        LOCAL_USERS,
        authenticate_local_user,
        get_current_user,
        require_admin,
        reset_security_state,
        revoke_session_token,
        sanitize_csv_cell,
    )
    from user_app.backend.simulator_bridge import ESP32SimulatorBridge, PROJECT_ROOT
except ImportError:
    from schemas import (  # type: ignore
        ConfigUpdateRequest,
        DeployEsp32Request,
        EmergencyRequest,
        LoginRequest,
        ManualIrrigateRequest,
        ModeChangeRequest,
        RetrainRequest,
        ScenarioRequest,
    )
    from security import (  # type: ignore
        LOCAL_USERS,
        authenticate_local_user,
        get_current_user,
        require_admin,
        reset_security_state,
        revoke_session_token,
        sanitize_csv_cell,
    )
    from simulator_bridge import ESP32SimulatorBridge, PROJECT_ROOT  # type: ignore

FRONTEND_DIR = PROJECT_ROOT / "user_app" / "frontend"
METRICS_JSON_PATH = PROJECT_ROOT / "docs" / "metrics" / "thesis_metrics_summary.json"

app = FastAPI(
    title="Invernadero Piloto Caracas - API Local TinyML",
    version="3.0.0",
    description="Gestión local 100 % offline, modular y segura de riego predictivo TinyML.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=(
        r"^https?://(localhost|127\.0\.0\.1|testserver|"
        r"192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+)(:\d+)?$"
    ),
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Authorization", "Content-Type"],
)

bridge = ESP32SimulatorBridge()

RETRAIN_STATE: dict[str, Any] = {
    "running": False,
    "progress": 0,
    "stage": "Listo para reentrenar con datos reales.",
    "last_result": None,
    "error": None,
}
_retrain_lock = threading.Lock()


# ----------------------------------------------------------------------
# Endpoints de Autenticacion y Monitoreo Unificado (Baja Latencia)
# ----------------------------------------------------------------------
@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    client_host = request.client.host if request.client else "local"
    auth_payload = authenticate_local_user(req.username, req.pin, client_host)
    bridge.log_event(
        "AUTH_LOGIN",
        f"Inicio de sesión local ({auth_payload['role']})",
        actor=auth_payload["username"],
    )
    return auth_payload


@app.post("/api/auth/logout")
def logout(authorization: Optional[str] = Header(None)):
    session = revoke_session_token(authorization)
    if session:
        bridge.log_event("AUTH_LOGOUT", "Cierre de sesión local", actor=session["username"])
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def get_me(user: dict[str, Any] = Depends(get_current_user)):
    return {
        "username": user["username"],
        "role": user["role"],
        "display_name": user["display_name"],
    }


@app.get("/api/status")
def get_status(
    include_history: bool = Query(False, description="Incluye telemetria reciente en 1 sola llamada"),
    history_limit: int = Query(36, ge=5, le=120),
):
    return bridge.get_status(include_history=include_history, history_limit=history_limit)


@app.get("/api/telemetry/history")
def get_history(limit: int = Query(48, ge=5, le=200)):
    return {"items": bridge.get_telemetry_history(limit=limit)}


@app.get("/api/telemetry/export.csv")
def export_telemetry_csv(limit: int = Query(10000, ge=10, le=50000)):
    """Exporta las lecturas de sensores en el formato exacto para reentrenar TinyML."""
    rows = bridge.get_telemetry_history(limit=limit)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "timestamp",
            "soil_moisture_pct",
            "air_temp_c",
            "air_humidity_pct",
            "evapotranspiration_idx",
            "time_since_last_irrigation_min",
        ]
    )
    mins_since = 90.0
    for r in rows:
        mins_since = 0.0 if r.get("valve_open") else min(2880.0, mins_since + 15.0)
        writer.writerow(
            [
                sanitize_csv_cell(r.get("timestamp", "")),
                r.get("soil_moisture_pct"),
                r.get("air_temp_c"),
                r.get("air_humidity_pct"),
                r.get("et_idx"),
                mins_since,
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=telemetria_sensores_tinyml.csv"},
    )


@app.get("/api/metrics/thesis")
def get_thesis_metrics():
    if not METRICS_JSON_PATH.exists():
        return {"available": False}
    return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# Endpoints de Control Operativo (Compatibles con PWA y Firmware ESP32)
# ----------------------------------------------------------------------
@app.post("/api/control/irrigate")
def manual_irrigate(req: ManualIrrigateRequest, user: dict = Depends(get_current_user)):
    try:
        return bridge.manual_irrigate(req.duration_sec, actor=user["username"])
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/control/stop")
def stop_valve(user: dict = Depends(get_current_user)):
    return bridge.stop_valve(actor=user["username"])


@app.post("/api/control/emergency-stop")
def emergency_stop(req: EmergencyRequest, user: dict = Depends(get_current_user)):
    return bridge.set_emergency_stop(req.active, actor=user["username"])


@app.post("/api/control/mode")
def change_mode(req: ModeChangeRequest, user: dict = Depends(require_admin)):
    return bridge.update_config({"mode": req.mode}, actor=user["username"])


# ----------------------------------------------------------------------
# Gestor de Cultivos y Parametros Agronomicos (NVS)
# ----------------------------------------------------------------------
@app.get("/api/config")
def get_config():
    return bridge.config


@app.put("/api/config")
def update_config(req: ConfigUpdateRequest, user: dict = Depends(require_admin)):
    payload = req.model_dump(exclude_none=True)
    opt_min = payload.get("soil_opt_min", bridge.config["soil_opt_min"])
    opt_max = payload.get("soil_opt_max", bridge.config["soil_opt_max"])
    crit = payload.get("soil_critical", bridge.config["soil_critical"])
    if not (crit < opt_min < opt_max):
        raise HTTPException(
            status_code=422,
            detail="Los umbrales deben cumplir: crítico < óptimo_mín < óptimo_máx.",
        )

    adc_dry = payload.get("adc_dry", bridge.config["adc_dry"])
    adc_wet = payload.get("adc_wet", bridge.config["adc_wet"])
    if adc_dry < adc_wet + 200:
        raise HTTPException(
            status_code=422,
            detail="Calibración ADC inválida: el valor en seco debe superar al valor en agua por al menos 200 cuentas.",
        )

    return bridge.update_config(payload, actor=user["username"])


# ----------------------------------------------------------------------
# Bitacora de Auditoria y Exportacion CSV Sanitizada (Normativa INSAI)
# ----------------------------------------------------------------------
@app.get("/api/logs")
def get_logs(
    event_type: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    limit: int = Query(150, ge=1, le=500),
):
    return {"items": bridge.get_audit_logs(event_type, date_from, date_to, limit)}


@app.get("/api/logs/export.csv")
def export_logs_csv(
    event_type: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
):
    rows = bridge.get_audit_logs(event_type, date_from, date_to, limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "timestamp", "event_type", "actor", "detail", "liters_applied"])
    for r in rows:
        writer.writerow(
            [
                r["id"],
                sanitize_csv_cell(r["timestamp"]),
                sanitize_csv_cell(r["event_type"]),
                sanitize_csv_cell(r["actor"]),
                sanitize_csv_cell(r["detail"]),
                r["liters_applied"],
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=bitacora_riego_insai.csv"},
    )


# ----------------------------------------------------------------------
# Laboratorio de Simulacion de Fallos
# ----------------------------------------------------------------------
@app.post("/api/simulator/step")
def simulator_step(user: dict = Depends(get_current_user)):
    return bridge.step(advance_minutes=15, record_telemetry=True)


@app.post("/api/simulator/scenario")
def simulator_scenario(req: ScenarioRequest, user: dict = Depends(require_admin)):
    return bridge.run_scenario(req.scenario, actor=user["username"])


# ----------------------------------------------------------------------
# Reentrenamiento Offline en PC y Despliegue Wi-Fi al ESP32 (Solo Agronomo)
# ----------------------------------------------------------------------
def _run_retrain_worker(
    df_raw: pd.DataFrame, crop_cfg: dict[str, Any], epochs: int, force_replace: bool, actor: str
) -> None:
    from ml_pipeline.retrain_pipeline import retrain_from_dataframe

    def on_progress(pct: int, msg: str) -> None:
        with _retrain_lock:
            RETRAIN_STATE["progress"] = pct
            RETRAIN_STATE["stage"] = msg

    try:
        report = retrain_from_dataframe(
            df_raw,
            crop_config=crop_cfg,
            epochs=epochs,
            force_replace=force_replace,
            progress_cb=on_progress,
        )
        if report.get("deployed_locally"):
            bridge.reload_model_live(actor=actor)
        with _retrain_lock:
            RETRAIN_STATE["running"] = False
            RETRAIN_STATE["progress"] = 100
            RETRAIN_STATE["stage"] = report.get("message", "Reentrenamiento completado.")
            RETRAIN_STATE["last_result"] = report
            RETRAIN_STATE["error"] = None
    except Exception as exc:
        with _retrain_lock:
            RETRAIN_STATE["running"] = False
            RETRAIN_STATE["progress"] = 0
            RETRAIN_STATE["stage"] = f"Error: {exc}"
            RETRAIN_STATE["error"] = str(exc)


@app.get("/api/model/retrain/status")
def get_retrain_status():
    from ml_pipeline.retrain_pipeline import has_backup_model

    with _retrain_lock:
        out = dict(RETRAIN_STATE)
    out["backup_available"] = has_backup_model()
    return out


@app.post("/api/model/retrain")
def start_retrain(req: RetrainRequest, user: dict = Depends(require_admin)):
    from ml_pipeline.retrain_pipeline import MIN_NEW_ROWS_DEMO, RECOMMENDED_PROD_ROWS

    with _retrain_lock:
        if RETRAIN_STATE["running"]:
            raise HTTPException(status_code=409, detail="Ya hay un reentrenamiento en curso.")

    try:
        if req.source == "uploaded_csv":
            if not req.csv_content or not req.csv_content.strip():
                raise HTTPException(status_code=400, detail="Debes seleccionar un archivo CSV con datos de sensores.")
            df_raw = pd.read_csv(io.StringIO(req.csv_content))
        elif req.source == "local_db":
            rows = bridge.get_telemetry_history(limit=20000)
            if len(rows) < MIN_NEW_ROWS_DEMO:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"El historial local actual tiene {len(rows)} lecturas. "
                        f"Se requieren al menos {MIN_NEW_ROWS_DEMO} lecturas (~{MIN_NEW_ROWS_DEMO / 96.0:.1f} días; "
                        f"ideal {RECOMMENDED_PROD_ROWS} = 7 días) o subir un CSV del ESP32."
                    ),
                )
            df_raw = pd.DataFrame(rows)
        else:
            raw_path = PROJECT_ROOT / "data" / "raw" / "caracas_cilantro_raw.csv"
            if not raw_path.exists():
                raise HTTPException(status_code=404, detail="Dataset base de Caracas no encontrado.")
            df_raw = pd.read_csv(raw_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo leer el CSV: {exc}") from exc

    with _retrain_lock:
        RETRAIN_STATE["running"] = True
        RETRAIN_STATE["progress"] = 5
        RETRAIN_STATE["stage"] = "Iniciando reentrenamiento TinyML INT8 en PC..."
        RETRAIN_STATE["error"] = None

    t = threading.Thread(
        target=_run_retrain_worker,
        args=(df_raw, dict(bridge.config), req.epochs, req.force_replace, user["username"]),
        daemon=True,
    )
    t.start()
    return {"status": "started", "rows_loaded": int(len(df_raw))}


@app.post("/api/model/rollback")
def rollback_previous_model(user: dict = Depends(require_admin)):
    """Restaura el modelo TinyML INT8 anterior desde el respaldo automatico."""
    from ml_pipeline.retrain_pipeline import restore_backup_model

    with _retrain_lock:
        if RETRAIN_STATE["running"]:
            raise HTTPException(status_code=409, detail="Espera a que termine el reentrenamiento en curso.")

    try:
        restored = restore_backup_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    bridge.reload_model_live(actor=user["username"])
    bridge.log_event(
        "MODEL_ROLLBACK",
        f"Modelo anterior ({restored['model_name']}, {restored['size_kb']} KB) restaurado desde respaldo.",
        actor=user["username"],
    )
    return restored


@app.post("/api/model/deploy-esp32")
def deploy_model_to_esp32(req: DeployEsp32Request, user: dict = Depends(require_admin)):
    """Envía el modelo .tflite INT8 y scaler_params.json al ESP32 vía Wi-Fi local (sin recompilar)."""
    proc_dir = PROJECT_ROOT / "data" / "processed"
    tflite_path = proc_dir / "tinyml_irrigation_int8.tflite"
    scaler_path = proc_dir / "scaler_params.json"
    if not tflite_path.exists() or not scaler_path.exists():
        raise HTTPException(status_code=404, detail="No se encontró el modelo INT8 o scaler_params.json.")

    host = req.esp32_ip.strip().replace("http://", "").replace("https://", "").rstrip("/")
    headers = {"X-Local-Pin": req.admin_pin.strip()}
    try:
        with httpx.Client(timeout=8.0) as client:
            r1 = client.post(
                f"http://{host}/api/model/upload?target=model",
                content=tflite_path.read_bytes(),
                headers={**headers, "Content-Type": "application/octet-stream"},
            )
            r1.raise_for_status()
            r2 = client.post(
                f"http://{host}/api/model/upload?target=scaler",
                content=scaler_path.read_bytes(),
                headers={**headers, "Content-Type": "application/json"},
            )
            r2.raise_for_status()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"No se pudo conectar con el ESP32 en http://{host} (verifica que estés en el Wi-Fi Invernadero_Caracas_TinyML): {exc}",
        ) from exc

    bridge.log_event(
        "MODEL_DEPLOYED",
        f"Modelo INT8 ({round(tflite_path.stat().st_size / 1024.0, 2)} KB) enviado al ESP32 ({host}) vía Wi-Fi local.",
        actor=user["username"],
    )
    return {"status": "deployed", "esp32_ip": host, "size_kb": round(tflite_path.stat().st_size / 1024.0, 2)}


# ----------------------------------------------------------------------
# Servicio Estatico de la PWA Local Offline
# ----------------------------------------------------------------------
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
