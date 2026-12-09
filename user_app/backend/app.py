"""
app.py
======
Servidor local FastAPI (100 % offline en LAN / Wi-Fi AP del invernadero) para
la gestion del Sistema Predictivo de Riego TinyML.

Mejoras de Seguridad y Arquitectura:
- Hashing criptografico PBKDF2-HMAC-SHA256 para PINs locales (sin texto plano).
- Proteccion anti-fuerza bruta (rate limiting por usuario/IP en ventana movil).
- Sesiones con tiempo de vida (TTL) e invalidacion real en servidor (`/api/auth/logout`).
- Validacion fisica estricta de umbrales y calibracion ADC (`adc_dry >= adc_wet + 200`).
- Sanitizacion contra inyeccion de formulas CSV (CSV Injection) en reportes INSAI.
- CORS restringido a origenes de red local privada (RFC 1918 / localhost).
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from user_app.backend.simulator_bridge import ESP32SimulatorBridge, PROJECT_ROOT
except ImportError:
    from simulator_bridge import ESP32SimulatorBridge, PROJECT_ROOT

FRONTEND_DIR = PROJECT_ROOT / "user_app" / "frontend"
METRICS_JSON_PATH = PROJECT_ROOT / "docs" / "metrics" / "thesis_metrics_summary.json"

SESSION_TTL_SECONDS = 8 * 3600  # 8 horas por turno operativo
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_WINDOW_SEC = 60
PBKDF2_ITERATIONS = 120_000

app = FastAPI(
    title="Invernadero Piloto Caracas - API Local TinyML",
    version="2.0.0",
    description="Gestion local 100% offline y segura de riego predictivo TinyML.",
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


def _hash_pin(pin: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return dk.hex()


def _build_user_store() -> dict[str, dict[str, Any]]:
    op_pin = os.getenv("TINYML_OPERADOR_PIN", "1234")
    adm_pin = os.getenv("TINYML_AGRONOMO_PIN", "2025")
    op_salt = secrets.token_bytes(16)
    adm_salt = secrets.token_bytes(16)
    return {
        "operador": {
            "salt": op_salt,
            "pin_hash": _hash_pin(op_pin, op_salt),
            "role": "operador",
            "display_name": "Operador de Campo",
        },
        "agronomo": {
            "salt": adm_salt,
            "pin_hash": _hash_pin(adm_pin, adm_salt),
            "role": "admin",
            "display_name": "Agrónomo / Administrador",
        },
    }


LOCAL_USERS = _build_user_store()
ACTIVE_TOKENS: dict[str, dict[str, Any]] = {}
FAILED_LOGINS: dict[str, list[float]] = {}

bridge = ESP32SimulatorBridge()


def reset_security_state() -> None:
    """Limpia bloqueos temporales de login (util para aislamiento en pruebas)."""
    FAILED_LOGINS.clear()


def _sanitize_csv_cell(value: Any) -> Any:
    """Previene CSV Formula Injection en Excel / LibreOffice Calc."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


# ----------------------------------------------------------------------
# Modelos Pydantic
# ----------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=32, examples=["operador", "agronomo"])
    pin: str = Field(..., min_length=4, max_length=32, examples=["1234", "2025"])


class ManualIrrigateRequest(BaseModel):
    duration_sec: int = Field(..., ge=5, le=600)


class ModeChangeRequest(BaseModel):
    mode: str = Field(..., pattern="^(AUTO_TINYML|MANUAL|MAINTENANCE)$")


class EmergencyRequest(BaseModel):
    active: bool


class ConfigUpdateRequest(BaseModel):
    crop_name: Optional[str] = Field(None, min_length=2, max_length=60)
    soil_opt_min: Optional[float] = Field(None, ge=25.0, le=80.0)
    soil_opt_max: Optional[float] = Field(None, ge=40.0, le=92.0)
    soil_critical: Optional[float] = Field(None, ge=15.0, le=65.0)
    hysteresis_pct: Optional[float] = Field(None, ge=0.5, le=10.0)
    drip_flow_l_min: Optional[float] = Field(None, ge=0.2, le=20.0)
    max_irrigation_sec: Optional[int] = Field(None, ge=15, le=600)
    bed_area_m2: Optional[float] = Field(None, ge=0.2, le=500.0)
    root_depth_cm: Optional[float] = Field(None, ge=5.0, le=80.0)
    adc_dry: Optional[int] = Field(None, ge=500, le=4095)
    adc_wet: Optional[int] = Field(None, ge=100, le=3800)


class ScenarioRequest(BaseModel):
    scenario: str = Field(
        ...,
        pattern="^(hot_dry_day|cloudy_humid_day|power_outage_2h|soil_sensor_fault|internet_outage|recover_normal)$",
    )


class RetrainRequest(BaseModel):
    source: str = Field("baseline_dataset", pattern="^(uploaded_csv|local_db|baseline_dataset)$")
    csv_content: Optional[str] = None
    epochs: int = Field(25, ge=5, le=60)


class DeployEsp32Request(BaseModel):
    esp32_ip: str = Field("192.168.4.1", min_length=7, max_length=64)
    admin_pin: str = Field("2025", min_length=4, max_length=32)


RETRAIN_STATE: dict[str, Any] = {
    "running": False,
    "progress": 0,
    "stage": "Listo para reentrenar con datos reales.",
    "last_result": None,
    "error": None,
}
_retrain_lock = threading.Lock()


# ----------------------------------------------------------------------
# Dependencias de Autenticacion por Roles y Expiracion (TTL)
# ----------------------------------------------------------------------
def _extract_token(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Autenticación local requerida.")
    return authorization.replace("Bearer ", "", 1).strip()


def get_current_user(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    token = _extract_token(authorization)
    session = ACTIVE_TOKENS.get(token)
    if not session:
        raise HTTPException(status_code=401, detail="Sesión inválida o cerrada.")
    if time.time() > session["expires_at"]:
        ACTIVE_TOKENS.pop(token, None)
        raise HTTPException(status_code=401, detail="La sesión expiró. Inicia sesión nuevamente.")
    return session


def require_admin(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Permiso denegado: esta acción requiere rol Administrador / Agrónomo.",
        )
    return user


# ----------------------------------------------------------------------
# Endpoints de Autenticacion y Monitoreo
# ----------------------------------------------------------------------
@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    u_key = req.username.strip().lower()
    client_host = request.client.host if request.client else "local"
    rate_key = f"{client_host}:{u_key}"

    now = time.time()
    attempts = [t for t in FAILED_LOGINS.get(rate_key, []) if now - t < LOCKOUT_WINDOW_SEC]
    if len(attempts) >= MAX_LOGIN_ATTEMPTS:
        raise HTTPException(
            status_code=429,
            detail="Demasiados intentos fallidos. Espera 60 segundos antes de volver a intentar.",
        )

    user_rec = LOCAL_USERS.get(u_key)
    pin_ok = False
    if user_rec:
        candidate_hash = _hash_pin(req.pin.strip(), user_rec["salt"])
        pin_ok = hmac.compare_digest(candidate_hash, user_rec["pin_hash"])

    if not user_rec or not pin_ok:
        attempts.append(now)
        FAILED_LOGINS[rate_key] = attempts
        raise HTTPException(status_code=401, detail="Usuario o PIN incorrecto.")

    FAILED_LOGINS.pop(rate_key, None)

    # Limpiar sesiones expiradas para evitar crecimiento en memoria
    expired = [k for k, v in ACTIVE_TOKENS.items() if now > v["expires_at"]]
    for k in expired:
        ACTIVE_TOKENS.pop(k, None)

    token = secrets.token_hex(24)
    session = {
        "username": u_key,
        "role": user_rec["role"],
        "display_name": user_rec["display_name"],
        "expires_at": now + SESSION_TTL_SECONDS,
    }
    ACTIVE_TOKENS[token] = session
    bridge.log_event("AUTH_LOGIN", f"Inicio de sesión local ({user_rec['role']})", actor=u_key)
    return {
        "token": token,
        "username": u_key,
        "role": user_rec["role"],
        "display_name": user_rec["display_name"],
        "expires_in_sec": SESSION_TTL_SECONDS,
    }


@app.post("/api/auth/logout")
def logout(authorization: Optional[str] = Header(None)):
    token = _extract_token(authorization)
    session = ACTIVE_TOKENS.pop(token, None)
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
def get_status():
    return bridge.get_status()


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
        if r.get("valve_open"):
            mins_since = 0.0
        else:
            mins_since = min(2880.0, mins_since + 15.0)
        writer.writerow(
            [
                _sanitize_csv_cell(r.get("timestamp", "")),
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
                _sanitize_csv_cell(r["timestamp"]),
                _sanitize_csv_cell(r["event_type"]),
                _sanitize_csv_cell(r["actor"]),
                _sanitize_csv_cell(r["detail"]),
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
def _run_retrain_worker(df_raw: pd.DataFrame, crop_cfg: dict[str, Any], epochs: int, actor: str) -> None:
    from ml_pipeline.retrain_pipeline import retrain_from_dataframe

    def on_progress(pct: int, msg: str) -> None:
        with _retrain_lock:
            RETRAIN_STATE["progress"] = pct
            RETRAIN_STATE["stage"] = msg

    try:
        report = retrain_from_dataframe(
            df_raw, crop_config=crop_cfg, epochs=epochs, progress_cb=on_progress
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
    with _retrain_lock:
        return dict(RETRAIN_STATE)


@app.post("/api/model/retrain")
def start_retrain(req: RetrainRequest, user: dict = Depends(require_admin)):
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
            if len(rows) < 240:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"El historial local actual tiene {len(rows)} lecturas. "
                        "Se requieren al menos 240 lecturas (~2.5 días) o subir un CSV del ESP32."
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
        args=(df_raw, dict(bridge.config), req.epochs, user["username"]),
        daemon=True,
    )
    t.start()
    return {"status": "started", "rows_loaded": int(len(df_raw))}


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
