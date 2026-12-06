"""
app.py
======
Servidor local FastAPI (100 % offline en LAN / Wi-Fi AP del invernadero) para
la gestion del Sistema Predictivo de Riego TinyML.

Funcionalidades:
- Autenticacion local por roles (Operador vs Administrador/Agronomo) sin nube.
- Panel de telemetria en tiempo real acoplado al emulador TinyML INT8.
- Control manual temporizado, selector de modo y parada de emergencia.
- Gestor persistente de parametros agronomicos (emulacion NVS ESP32).
- Bitacora de auditoria filtrable y exportacion directa a CSV (normativa INSAI).
- Laboratorio de simulacion de fallos y metricas de ahorro hidrico.
- Servicio de archivos estaticos de la PWA responsiva (`user_app/frontend/`).
"""

from __future__ import annotations

import csv
import io
import json
import secrets
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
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

app = FastAPI(
    title="Invernadero Piloto Caracas - API Local TinyML",
    version="1.0.0",
    description="Gestion 100% offline de riego predictivo TinyML para cilantro.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Credenciales locales offline (PIN / contrasena)
LOCAL_USERS = {
    "operador": {"pin": "1234", "role": "operador", "display_name": "Operador de Campo"},
    "agronomo": {"pin": "2025", "role": "admin", "display_name": "Agronomo / Administrador"},
}
ACTIVE_TOKENS: dict[str, dict[str, str]] = {}

bridge = ESP32SimulatorBridge()


# ----------------------------------------------------------------------
# Modelos Pydantic
# ----------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(..., examples=["operador", "agronomo"])
    pin: str = Field(..., examples=["1234", "2025"])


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
    adc_dry: Optional[int] = Field(None, ge=500, le=4095)
    adc_wet: Optional[int] = Field(None, ge=100, le=3500)


class ScenarioRequest(BaseModel):
    scenario: str = Field(
        ...,
        pattern="^(hot_dry_day|cloudy_humid_day|power_outage_2h|soil_sensor_fault|internet_outage|recover_normal)$",
    )


# ----------------------------------------------------------------------
# Dependencias de Autenticacion por Roles
# ----------------------------------------------------------------------
def get_current_user(authorization: Optional[str] = Header(None)) -> dict[str, str]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Autenticacion local requerida.")
    token = authorization.replace("Bearer ", "", 1).strip()
    user = ACTIVE_TOKENS.get(token)
    if not user:
        raise HTTPException(status_code=401, detail="Sesion invalida o expirada.")
    return user


def require_admin(user: dict[str, str] = Depends(get_current_user)) -> dict[str, str]:
    if user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Permiso denegado: esta accion requiere rol Administrador / Agronomo.",
        )
    return user


# ----------------------------------------------------------------------
# Endpoints de Autenticacion y Monitoreo
# ----------------------------------------------------------------------
@app.post("/api/auth/login")
def login(req: LoginRequest):
    u_key = req.username.strip().lower()
    user_rec = LOCAL_USERS.get(u_key)
    if not user_rec or user_rec["pin"] != req.pin.strip():
        raise HTTPException(status_code=401, detail="Usuario o PIN incorrecto.")
    token = secrets.token_hex(24)
    session = {
        "username": u_key,
        "role": user_rec["role"],
        "display_name": user_rec["display_name"],
    }
    ACTIVE_TOKENS[token] = session
    bridge.log_event("AUTH_LOGIN", f"Inicio de sesion local ({user_rec['role']})", actor=u_key)
    return {"token": token, **session}


@app.get("/api/status")
def get_status():
    return bridge.get_status()


@app.get("/api/telemetry/history")
def get_history(limit: int = Query(48, ge=5, le=200)):
    return {"items": bridge.get_telemetry_history(limit=limit)}


@app.get("/api/metrics/thesis")
def get_thesis_metrics():
    if not METRICS_JSON_PATH.exists():
        return {"available": False}
    return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# Endpoints de Control Operativo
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
            detail="Los umbrales deben cumplir: critico < optimo_min < optimo_max.",
        )
    return bridge.update_config(payload, actor=user["username"])


# ----------------------------------------------------------------------
# Bitacora de Auditoria y Exportacion CSV (Normativa INSAI)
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
        writer.writerow([r["id"], r["timestamp"], r["event_type"], r["actor"], r["detail"], r["liters_applied"]])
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
