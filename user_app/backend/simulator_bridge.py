"""
simulator_bridge.py
===================
Emulador en tiempo real del microcontrolador ESP32 con ejecucion nativa del
modelo TinyML cuantizado INT8 (`tinyml_irrigation_int8.tflite`), persistencia
de configuracion NVS (JSON), bitacora auditada en SQLite y escenarios de prueba
(dia caluroso seco, dia nublado humedo, corte electrico de 2 h, fallo de sensor
y corte de internet).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "greenhouse_audit.db"
NVS_CONFIG_PATH = BACKEND_DIR / "esp32_nvs_config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "crop_name": "Cilantro (Coriandrum sativum)",
    "soil_opt_min": 55.0,
    "soil_opt_max": 75.0,
    "soil_critical": 42.0,
    "hysteresis_pct": 3.0,
    "drip_flow_l_min": 1.8,
    "max_irrigation_sec": 180,
    "adc_dry": 3150,
    "adc_wet": 1280,
    "mode": "AUTO_TINYML",
}


class ESP32SimulatorBridge:
    """Puente emulador del nodo ESP32 con TinyML INT8, FSM, Fail-Safe y SQLite."""

    def __init__(self, db_path: Path = DB_PATH, nvs_path: Path = NVS_CONFIG_PATH) -> None:
        self.db_path = Path(db_path)
        self.nvs_path = Path(nvs_path)
        self._lock = threading.RLock()

        # Cargar parametros de escalado y modelo TinyML INT8
        self.scaler = json.loads((PROC_DIR / "scaler_params.json").read_text(encoding="utf-8"))
        self.mean = np.array(self.scaler["mean"], dtype=np.float32)
        self.std = np.array(self.scaler["std"], dtype=np.float32)
        self.y_reg_mean = float(self.scaler["y_reg_mean"])
        self.y_reg_std = float(self.scaler["y_reg_std"])

        self.tflite_path = PROC_DIR / "tinyml_irrigation_int8.tflite"
        self.interpreter = tf.lite.Interpreter(model_path=str(self.tflite_path))
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()[0]
        out_dets = self.interpreter.get_output_details()
        self.reg_det = next(d for d in out_dets if d["shape"][-1] == 1)
        self.cls_det = next(d for d in out_dets if d["shape"][-1] == 3)

        # Configuracion persistente (NVS)
        self.config: dict[str, Any] = self._load_nvs_config()

        # Estado fisico y FSM simulados
        self.sim_time = datetime.now(timezone(timedelta(hours=-4)))  # Hora Caracas (VET)
        self.scenario = "normal_caracas"
        self.internet_connected = False  # 100% offline-first por diseno
        self.soil_sensor_fault = False
        self.fault_streak = 0
        self.fsm_state = "IDLE_MONITORING"

        self.soil_moisture_pct = 58.5
        self.air_temp_c = 27.4
        self.air_humidity_pct = 64.0
        self.evapotranspiration_idx = 0.72
        self.mins_since_irrigation = 90.0

        # Actuador
        self.valve_open = False
        self.emergency_stopped = False
        self.valve_target_sec = 0
        self.valve_reason = "INIT_SAFE_CLOSED"
        self.total_liters_applied = 0.0

        # Ultima inferencia
        self.last_prediction: dict[str, Any] = {
            "predicted_soil_60m": 55.8,
            "decision": 0,
            "decision_label": "No Regar",
            "class_probs": [0.85, 0.14, 0.01],
            "latency_ms": 1.65,
            "valid": False,
        }

        # Ventana deslizante de 4 lecturas
        self.window_buf: list[np.ndarray] = []

        self._init_db()
        # Pre-cargar 4 pasos iniciales para tener prediccion activa desde el arranque
        for _ in range(4):
            self.step(advance_minutes=15, record_telemetry=True)

    # ------------------------------------------------------------------
    # Persistencia NVS y SQLite
    # ------------------------------------------------------------------
    def _load_nvs_config(self) -> dict[str, Any]:
        if self.nvs_path.exists():
            try:
                saved = json.loads(self.nvs_path.read_text(encoding="utf-8"))
                cfg = DEFAULT_CONFIG.copy()
                cfg.update(saved)
                return cfg
            except Exception:
                pass
        self._save_nvs_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()

    def _save_nvs_config(self, cfg: dict[str, Any]) -> None:
        self.nvs_path.parent.mkdir(parents=True, exist_ok=True)
        self.nvs_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    soil_moisture_pct REAL,
                    predicted_soil_60m REAL,
                    air_temp_c REAL,
                    air_humidity_pct REAL,
                    et_idx REAL,
                    decision INTEGER,
                    valve_open INTEGER,
                    fsm_state TEXT,
                    scenario TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    liters_applied REAL DEFAULT 0.0
                )
                """
            )
            conn.commit()

    def log_event(
        self, event_type: str, detail: str, actor: str = "ESP32_TINYML", liters: float = 0.0
    ) -> None:
        ts = self.sim_time.isoformat(timespec="seconds")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO audit_logs (timestamp, event_type, actor, detail, liters_applied) VALUES (?, ?, ?, ?, ?)",
                (ts, event_type, actor, detail, round(float(liters), 3)),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Motor TinyML INT8 en tiempo real
    # ------------------------------------------------------------------
    def _run_tinyml_int8(self) -> dict[str, Any]:
        win = np.stack(self.window_buf, axis=0)
        win_norm = (win - self.mean) / self.std

        in_scale, in_zp = self.in_det["quantization"]
        q_in = np.clip(np.round(win_norm[np.newaxis, :, :] / in_scale + in_zp), -128, 127).astype(np.int8)

        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.in_det["index"], q_in)
        self.interpreter.invoke()
        host_ms = (time.perf_counter() - t0) * 1000.0

        raw_reg = self.interpreter.get_tensor(self.reg_det["index"])[0][0]
        raw_cls = self.interpreter.get_tensor(self.cls_det["index"])[0]

        reg_scale, reg_zp = self.reg_det["quantization"]
        cls_scale, cls_zp = self.cls_det["quantization"]

        pred_60m = ((float(raw_reg) - reg_zp) * reg_scale) * self.y_reg_std + self.y_reg_mean
        pred_60m = float(np.clip(pred_60m, 15.0, 90.0))

        cls_probs = (raw_cls.astype(np.float32) - cls_zp) * cls_scale
        cls_probs = np.clip(cls_probs, 0.0, 1.0)
        if cls_probs.sum() > 0:
            cls_probs = cls_probs / cls_probs.sum()

        decision = int(np.argmax(cls_probs))
        labels = {0: "No Regar", 1: "Riego Preventivo Corto", 2: "Riego Profundo"}

        return {
            "predicted_soil_60m": round(pred_60m, 2),
            "decision": decision,
            "decision_label": labels[decision],
            "class_probs": [round(float(p), 3) for p in cls_probs],
            "latency_ms": round(max(0.05, host_ms), 3),
            "est_esp32_latency_ms": round(max(1.2, host_ms * 16.0), 2),
            "valid": True,
        }

    # ------------------------------------------------------------------
    # Paso de simulacion fisica y FSM
    # ------------------------------------------------------------------
    def _compute_microclimate(self) -> tuple[float, float, float]:
        hour = self.sim_time.hour + self.sim_time.minute / 60.0
        diurnal = math.sin(2.0 * math.pi * (hour - 8.2) / 24.0)
        solar = (
            max(0.0, math.sin(math.pi * (hour - 6.25) / 12.25))
            if 6.25 <= hour <= 18.5
            else 0.0
        )

        if self.scenario == "hot_dry_day":
            temp = min(34.0, 30.5 + 3.2 * max(0.0, diurnal))
            rh = max(45.0, 50.0 - 5.0 * max(0.0, diurnal))
            solar_eff = max(0.55, solar)
        elif self.scenario == "cloudy_humid_day":
            temp = max(18.0, 20.5 + 1.8 * diurnal)
            rh = min(92.0, 86.0 - 4.0 * diurnal)
            solar_eff = solar * 0.25
        else:
            temp = float(np.clip(25.2 + 5.6 * diurnal, 18.0, 34.0))
            rh = float(np.clip(70.5 - 15.5 * diurnal, 45.0, 92.0))
            solar_eff = solar * 0.85

        svp = 0.6108 * math.exp((17.27 * temp) / (temp + 237.3))
        vpd = max(0.05, svp * (1.0 - rh / 100.0))
        et = float(np.clip(1.05 * (0.48 * solar_eff + 0.34 * vpd + 0.012 * max(temp - 15.0, 0.0)), 0.04, 1.6))
        return round(temp, 2), round(rh, 2), round(et, 4)

    def step(self, advance_minutes: int = 15, record_telemetry: bool = True) -> dict[str, Any]:
        with self._lock:
            self.sim_time += timedelta(minutes=advance_minutes)
            temp, rh, et = self._compute_microclimate()
            self.air_temp_c = temp
            self.air_humidity_pct = rh
            self.evapotranspiration_idx = et

            # Dinamica de perdida de humedad del sustrato
            steps_eq = advance_minutes / 15.0
            avail = float(np.clip((self.soil_moisture_pct - 20.0) / 55.0, 0.25, 1.25))
            evap_loss = 0.88 * et * avail * steps_eq
            drainage = 0.22 * max(0.0, self.soil_moisture_pct - 76.0) * steps_eq
            self.soil_moisture_pct = float(np.clip(self.soil_moisture_pct - evap_loss - drainage, 22.0, 85.0))

            # Verificar fallo de sensor (Fail-Safe obligatorio)
            if self.soil_sensor_fault:
                self.fault_streak += 1
                self.valve_open = False
                self.fsm_state = "FAIL_SAFE"
                self.valve_reason = "SENSOR_FAIL_SAFE"
                if self.fault_streak == 1:
                    self.log_event(
                        "SENSOR_FAULT",
                        "Desconexion o deriva del sensor de suelo detectada. Valvula cerrada en modo FAIL_SAFE.",
                    )
                return self.get_status()

            self.fault_streak = 0
            if self.emergency_stopped:
                self.valve_open = False
                self.fsm_state = "EMERGENCY_STOP"
            else:
                # Actualizar ventana deslizante y ejecutar inferencia TinyML INT8
                hour = self.sim_time.hour + self.sim_time.minute / 60.0
                feat = np.array(
                    [
                        self.soil_moisture_pct,
                        self.air_temp_c,
                        self.air_humidity_pct,
                        self.evapotranspiration_idx,
                        min(2880.0, self.mins_since_irrigation),
                        math.sin(2.0 * math.pi * hour / 24.0),
                        math.cos(2.0 * math.pi * hour / 24.0),
                    ],
                    dtype=np.float32,
                )
                self.window_buf.append(feat)
                if len(self.window_buf) > 4:
                    self.window_buf.pop(0)

                if len(self.window_buf) == 4:
                    self.last_prediction = self._run_tinyml_int8()

                # Politica de actuacion automatica TinyML
                self.valve_open = False
                if self.config["mode"] == "AUTO_TINYML" and self.last_prediction["valid"]:
                    pred_60m = self.last_prediction["predicted_soil_60m"]
                    dec = self.last_prediction["decision"]
                    opt_min = float(self.config["soil_opt_min"])
                    crit = float(self.config["soil_critical"])
                    hyst = float(self.config["hysteresis_pct"])

                    if self.mins_since_irrigation >= 30.0 and self.soil_moisture_pct <= (opt_min + hyst):
                        if dec == 2 or pred_60m < (crit + 2.0):
                            self._apply_irrigation_pulse(95, "TINYML_DEEP", "ESP32_TINYML")
                        elif dec == 1 and pred_60m < opt_min:
                            self._apply_irrigation_pulse(45, "TINYML_PREVENTIVE", "ESP32_TINYML")
                        else:
                            self.fsm_state = "IDLE_MONITORING"
                            self.mins_since_irrigation += advance_minutes
                    else:
                        self.fsm_state = "IDLE_MONITORING"
                        self.mins_since_irrigation += advance_minutes
                else:
                    self.fsm_state = "IDLE_MONITORING"
                    self.mins_since_irrigation += advance_minutes

            if record_telemetry:
                self._insert_telemetry()
            return self.get_status()

    def _apply_irrigation_pulse(self, duration_sec: int, reason: str, actor: str) -> float:
        max_sec = int(self.config["max_irrigation_sec"])
        clamped = min(max(1, int(duration_sec)), max_sec)
        liters = round((float(self.config["drip_flow_l_min"]) / 60.0) * clamped, 3)

        self.valve_open = True
        self.valve_target_sec = clamped
        self.valve_reason = reason
        self.fsm_state = "IRRIGATING"
        self.total_liters_applied = round(self.total_liters_applied + liters, 3)
        self.soil_moisture_pct = float(min(78.0, self.soil_moisture_pct + liters * 2.1))
        self.mins_since_irrigation = 0.0

        self.log_event(
            event_type="TINYML_IRRIGATION" if actor == "ESP32_TINYML" else "MANUAL_IRRIGATION",
            detail=f"{reason} ({clamped}s, flujo {self.config['drip_flow_l_min']} L/min)",
            actor=actor,
            liters=liters,
        )
        return liters

    def _insert_telemetry(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO telemetry (
                    timestamp, soil_moisture_pct, predicted_soil_60m, air_temp_c,
                    air_humidity_pct, et_idx, decision, valve_open, fsm_state, scenario
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.sim_time.isoformat(timespec="seconds"),
                    None if self.soil_sensor_fault else round(self.soil_moisture_pct, 2),
                    self.last_prediction["predicted_soil_60m"],
                    self.air_temp_c,
                    self.air_humidity_pct,
                    self.evapotranspiration_idx,
                    self.last_prediction["decision"],
                    1 if self.valve_open else 0,
                    self.fsm_state,
                    self.scenario,
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Acciones de control y escenarios de laboratorio
    # ------------------------------------------------------------------
    def manual_irrigate(self, duration_sec: int, actor: str) -> dict[str, Any]:
        with self._lock:
            if self.emergency_stopped:
                raise ValueError("Sistema en PARADA DE EMERGENCIA. Libere la parada antes de regar.")
            if self.soil_sensor_fault:
                raise ValueError("Sistema en FAIL_SAFE por fallo de sensor de suelo.")
            liters = self._apply_irrigation_pulse(duration_sec, "MANUAL_OVERRIDE", actor)
            self._insert_telemetry()
            return {"status": "ok", "liters_applied": liters, "duration_sec": self.valve_target_sec}

    def stop_valve(self, actor: str) -> dict[str, Any]:
        with self._lock:
            self.valve_open = False
            self.valve_reason = "MANUAL_STOP"
            if not self.emergency_stopped and not self.soil_sensor_fault:
                self.fsm_state = "IDLE_MONITORING"
            self.log_event("VALVE_STOP", "Cierre manual de electrovalvula", actor=actor)
            return {"status": "stopped"}

    def set_emergency_stop(self, active: bool, actor: str) -> dict[str, Any]:
        with self._lock:
            self.emergency_stopped = active
            if active:
                self.valve_open = False
                self.fsm_state = "EMERGENCY_STOP"
                self.valve_reason = "EMERGENCY_STOP"
                self.log_event("EMERGENCY_STOP", "Parada de emergencia activada por usuario", actor=actor)
            else:
                self.fsm_state = "FAIL_SAFE" if self.soil_sensor_fault else "IDLE_MONITORING"
                self.valve_reason = "EMERGENCY_CLEARED"
                self.log_event("EMERGENCY_CLEAR", "Parada de emergencia liberada", actor=actor)
            return {"emergency_stopped": self.emergency_stopped, "fsm_state": self.fsm_state}

    def update_config(self, updates: dict[str, Any], actor: str) -> dict[str, Any]:
        with self._lock:
            for k, v in updates.items():
                if k in self.config and v is not None:
                    self.config[k] = v
            self._save_nvs_config(self.config)
            self.log_event(
                "CONFIG_UPDATED",
                f"Parametros actualizados (Cultivo: {self.config['crop_name']}, Opt: {self.config['soil_opt_min']}-{self.config['soil_opt_max']}%)",
                actor=actor,
            )
            return self.config.copy()

    def run_scenario(self, scenario_name: str, actor: str) -> dict[str, Any]:
        with self._lock:
            if scenario_name == "hot_dry_day":
                self.scenario = "hot_dry_day"
                self.soil_sensor_fault = False
                self.soil_moisture_pct = min(self.soil_moisture_pct, 52.0)
                self.log_event("SCENARIO", "Escenario inyectado: Dia caluroso seco en Caracas", actor=actor)
                for _ in range(3):
                    self.step(15, record_telemetry=True)
            elif scenario_name == "cloudy_humid_day":
                self.scenario = "cloudy_humid_day"
                self.soil_sensor_fault = False
                self.soil_moisture_pct = max(self.soil_moisture_pct, 63.0)
                self.log_event("SCENARIO", "Escenario inyectado: Dia nublado humedo", actor=actor)
                for _ in range(2):
                    self.step(15, record_telemetry=True)
            elif scenario_name == "power_outage_2h":
                # Simula corte electrico de 2 horas: valvula cerrada, perdida natural, recuperacion NVS
                self.valve_open = False
                self.log_event("POWER_OUTAGE", "Corte electrico simulado de 2 horas (valvula cerrada segura)", actor=actor)
                self.sim_time += timedelta(hours=2)
                self.soil_moisture_pct = max(36.0, self.soil_moisture_pct - 5.8)
                self.mins_since_irrigation += 120.0
                # Recargar configuracion desde NVS (verificando persistencia)
                self.config = self._load_nvs_config()
                self.log_event(
                    "POWER_RECOVERY",
                    "Reinicio automatico tras corte de 2h: configuracion NVS y RTC restaurados.",
                    actor="ESP32_NVS",
                )
                self.step(15, record_telemetry=True)
            elif scenario_name == "soil_sensor_fault":
                self.soil_sensor_fault = True
                self.step(15, record_telemetry=True)
            elif scenario_name == "internet_outage":
                self.internet_connected = False
                self.log_event(
                    "INTERNET_OUTAGE",
                    "Corte de internet simulado: sistema continua 100% operativo en Edge AI / LAN local.",
                    actor=actor,
                )
                self.step(15, record_telemetry=True)
            elif scenario_name == "recover_normal":
                self.scenario = "normal_caracas"
                self.soil_sensor_fault = False
                self.emergency_stopped = False
                self.fsm_state = "IDLE_MONITORING"
                self.log_event("SYSTEM_RECOVER", "Condiciones normales restauradas", actor=actor)
                self.step(15, record_telemetry=True)
            else:
                raise ValueError(f"Escenario desconocido: {scenario_name}")
            return self.get_status()

    # ------------------------------------------------------------------
    # Consultas de estado, historial y bitacora
    # ------------------------------------------------------------------
    def get_status(self) -> dict[str, Any]:
        with self._lock:
            adc_dry = int(self.config["adc_dry"])
            adc_wet = int(self.config["adc_wet"])
            raw_adc = (
                4095
                if self.soil_sensor_fault
                else int(adc_dry - (self.soil_moisture_pct / 100.0) * (adc_dry - adc_wet))
            )
            return {
                "timestamp": self.sim_time.isoformat(timespec="seconds"),
                "fsm_state": self.fsm_state,
                "mode": self.config["mode"],
                "scenario": self.scenario,
                "offline_mode": True,
                "internet_connected": self.internet_connected,
                "sensors": {
                    "soil_moisture_pct": None if self.soil_sensor_fault else round(self.soil_moisture_pct, 2),
                    "air_temp_c": self.air_temp_c,
                    "air_humidity_pct": self.air_humidity_pct,
                    "evapotranspiration_idx": self.evapotranspiration_idx,
                    "raw_soil_adc": raw_adc,
                    "soil_sensor_ok": not self.soil_sensor_fault,
                },
                "tinyml": self.last_prediction,
                "actuator": {
                    "valve_open": self.valve_open,
                    "emergency_stopped": self.emergency_stopped,
                    "target_duration_sec": self.valve_target_sec,
                    "total_liters_applied": self.total_liters_applied,
                    "reason": self.valve_reason,
                },
                "config": self.config,
            }

    def get_telemetry_history(self, limit: int = 48) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM telemetry ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_audit_logs(
        self,
        event_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if event_type and event_type != "ALL":
            clauses.append("event_type = ?")
            params.append(event_type)
        if date_from:
            clauses.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("timestamp <= ?")
            params.append(date_to + "T23:59:59")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM audit_logs {where_sql} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
        return [dict(r) for r in rows]
