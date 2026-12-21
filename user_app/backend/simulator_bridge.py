"""
simulator_bridge.py
===================
Emulador en tiempo real del microcontrolador ESP32 con ejecucion nativa del
modelo TinyML cuantizado INT8 (`tinyml_irrigation_int8.tflite`), filtrado causal
identico al C++, dosificacion hidraulica por area/profundidad con infiltracion
gradual, adaptacion real multi-cultivo, proteccion antifungica nocturna,
persistencia NVS (JSON) y bitacora auditada en SQLite.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.agronomy_physics import (
    CausalSensorFilter,
    compute_et_index,
    compute_optimal_pulse_seconds,
    compute_solar_norm,
    evaluate_agronomic_decision,
    moisture_gain_pct_from_liters,
    soil_evap_loss_per_step,
)

PROC_DIR = PROJECT_ROOT / "data" / "processed"
logger = logging.getLogger(__name__)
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
    "bed_area_m2": 1.0,
    "root_depth_cm": 20.0,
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

        self._reload_model_and_scaler()

        # Configuracion persistente (NVS)
        self.config: dict[str, Any] = self._load_nvs_config()

        # Estado fisico y FSM simulados
        self.sim_time = datetime.now(timezone(timedelta(hours=-4)))  # Hora Caracas (VET)
        self.scenario = "normal_caracas"
        self.internet_connected = False  # 100% offline-first por diseno
        self.soil_sensor_fault = False
        self.fault_streak = 0
        self.fsm_state = "IDLE_MONITORING"

        self.true_soil_moisture_pct = 59.0
        self.soil_moisture_pct = 59.0
        self.pending_infiltration_pct = 0.0  # Agua infiltrandose gradualmente a zona radicular
        self.air_temp_c = 27.4
        self.air_humidity_pct = 64.0
        self.evapotranspiration_idx = 0.72
        self.mins_since_irrigation = 90.0

        # Filtro causal en tiempo real identico al ESP32
        self.soil_filter = CausalSensorFilter(5.0, 98.0, spike_threshold=6.5, q=0.08, r=0.45)

        # Actuador con temporizador real de cierre
        self.valve_open = False
        self.emergency_stopped = False
        self.valve_target_sec = 0
        self.valve_opened_mono = 0.0
        self.valve_reason = "INIT_SAFE_CLOSED"
        self.total_liters_applied = 0.0

        # Ultima inferencia con explicabilidad
        self.last_prediction: dict[str, Any] = {
            "predicted_soil_60m": 56.2,
            "decision": 0,
            "effective_decision": 0,
            "decision_label": "No Regar",
            "confidence_pct": 92.0,
            "explanation": "Humedad dentro del rango óptimo del cultivo.",
            "class_probs": [0.88, 0.11, 0.01],
            "latency_ms": 0.12,
            "est_esp32_latency_ms": 1.85,
            "valid": False,
        }

        self.window_buf: list[np.ndarray] = []

        self._init_db()
        for _ in range(4):
            self.step(advance_minutes=15, record_telemetry=True)

    def _reload_model_and_scaler(self) -> None:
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
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Archivo NVS local corrupto o ilegible (%s); restaurando defaults.", exc)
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
    # Temporizador en tiempo real del actuador
    # ------------------------------------------------------------------
    def _sync_valve_timer(self) -> tuple[int, int]:
        """
        Actualiza el estado de la valvula segun el tiempo real transcurrido.
        Retorna (active_duration_sec, remaining_sec).
        """
        if not self.valve_open:
            return 0, 0
        elapsed = int(max(0.0, time.monotonic() - self.valve_opened_mono))
        if elapsed >= self.valve_target_sec:
            self.valve_open = False
            self.valve_target_sec = 0
            self.valve_reason = "INIT_SAFE_CLOSED"
            if not self.emergency_stopped and not self.soil_sensor_fault:
                self.fsm_state = "IDLE_MONITORING"
            return 0, 0
        return elapsed, max(0, self.valve_target_sec - elapsed)

    # ------------------------------------------------------------------
    # Motor TinyML INT8 en tiempo real + Explicabilidad Agronomica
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

        raw_decision = int(np.argmax(cls_probs))
        probs_list = [round(float(p), 3) for p in cls_probs]

        agro_eval = evaluate_agronomic_decision(
            current_soil_pct=self.soil_moisture_pct,
            predicted_soil_60m=pred_60m,
            tinyml_decision=raw_decision,
            class_probs=probs_list,
            et_idx=self.evapotranspiration_idx,
            air_temp_c=self.air_temp_c,
            mins_since_irrigation=self.mins_since_irrigation,
            config=self.config,
        )

        return {
            "predicted_soil_60m": round(pred_60m, 2),
            "decision": agro_eval["effective_decision"],
            "raw_tinyml_class": raw_decision,
            "decision_label": agro_eval["decision_label"],
            "confidence_pct": agro_eval["confidence_pct"],
            "explanation": agro_eval["explanation"],
            "should_irrigate": agro_eval["should_irrigate"],
            "pulse_type": agro_eval["pulse_type"],
            "class_probs": probs_list,
            "latency_ms": round(max(0.05, host_ms), 3),
            "est_esp32_latency_ms": round(max(1.2, host_ms * 16.0), 2),
            "valid": True,
        }

    # ------------------------------------------------------------------
    # Paso de simulacion fisica, infiltracion gradual y FSM
    # ------------------------------------------------------------------
    def _compute_microclimate(self) -> tuple[float, float, float]:
        hour = self.sim_time.hour + self.sim_time.minute / 60.0
        diurnal = math.sin(2.0 * math.pi * (hour - 8.2) / 24.0)

        if self.scenario == "hot_dry_day":
            temp = min(34.0, 30.5 + 3.2 * max(0.0, diurnal))
            rh = max(45.0, 50.0 - 5.0 * max(0.0, diurnal))
            solar_eff = max(0.55, float(compute_solar_norm(hour, 0.0)))
        elif self.scenario == "cloudy_humid_day":
            temp = max(18.0, 20.5 + 1.8 * diurnal)
            rh = min(92.0, 86.0 - 4.0 * diurnal)
            solar_eff = float(compute_solar_norm(hour, 0.75))
        else:
            temp = float(np.clip(25.2 + 5.6 * diurnal, 18.0, 34.0))
            rh = float(np.clip(70.5 - 15.5 * diurnal, 45.0, 92.0))
            solar_eff = float(compute_solar_norm(hour, 0.20))

        et = float(compute_et_index(temp, rh, solar_eff))
        return round(temp, 2), round(rh, 2), round(et, 4)

    def step(self, advance_minutes: int = 15, record_telemetry: bool = True) -> dict[str, Any]:
        with self._lock:
            # Al avanzar 15 min simulados, cualquier pulso corto previo ya concluyo fisicamente
            if self.valve_open and advance_minutes >= 5:
                self.valve_open = False
                self.valve_target_sec = 0
                self.valve_reason = "INIT_SAFE_CLOSED"

            self.sim_time += timedelta(minutes=advance_minutes)
            temp, rh, et = self._compute_microclimate()
            self.air_temp_c = temp
            self.air_humidity_pct = rh
            self.evapotranspiration_idx = et

            # 1. Infiltracion gradual del agua aplicada recientemente + perdida por ET
            steps_eq = advance_minutes / 15.0
            infiltrated_now = 0.0
            if self.pending_infiltration_pct > 0.05:
                infiltrated_now = self.pending_infiltration_pct * min(1.0, 0.72 * steps_eq)
                self.pending_infiltration_pct = max(0.0, self.pending_infiltration_pct - infiltrated_now)

            loss = soil_evap_loss_per_step(self.true_soil_moisture_pct, et, steps_eq=steps_eq)
            self.true_soil_moisture_pct = float(
                np.clip(self.true_soil_moisture_pct + infiltrated_now - loss, 22.0, 85.0)
            )

            # 2. Verificar fallo de sensor (Fail-Safe obligatorio)
            if self.soil_sensor_fault:
                self.fault_streak += 1
                self.valve_open = False
                self.fsm_state = "FAIL_SAFE"
                self.valve_reason = "SENSOR_FAIL_SAFE"
                if self.fault_streak == 1:
                    self.log_event(
                        "SENSOR_FAULT",
                        "Desconexión o deriva del sensor de suelo detectada. Válvula cerrada en modo FAIL_SAFE.",
                    )
                if record_telemetry:
                    self._insert_telemetry(irrigated_this_step=False)
                return self.get_status()

            # Lectura filtrada causalmente (con ligero ruido realista de ADC ±0.15 %)
            filtered_soil, _ = self.soil_filter.update(
                self.true_soil_moisture_pct, allow_step_jump=(infiltrated_now > 1.0)
            )
            self.soil_moisture_pct = round(filtered_soil, 2)
            self.fault_streak = 0
            irrigated_this_step = False

            if self.emergency_stopped:
                self.valve_open = False
                self.fsm_state = "EMERGENCY_STOP"
            else:
                # 3. Actualizar ventana deslizante y ejecutar inferencia TinyML INT8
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

                # 4. Politica de actuacion automatica TinyML con dosis hidraulica adaptativa
                if self.config["mode"] == "AUTO_TINYML" and self.last_prediction["valid"]:
                    if self.last_prediction.get("should_irrigate"):
                        is_deep = self.last_prediction["pulse_type"] == "TINYML_DEEP"
                        opt_sec, _ = compute_optimal_pulse_seconds(
                            self.soil_moisture_pct,
                            self.last_prediction["predicted_soil_60m"],
                            self.config,
                            deep=is_deep,
                        )
                        self._apply_irrigation_pulse(
                            opt_sec,
                            self.last_prediction["pulse_type"],
                            "ESP32_TINYML",
                        )
                        irrigated_this_step = True
                    else:
                        self.fsm_state = "IDLE_MONITORING"
                        self.mins_since_irrigation += advance_minutes
                else:
                    self.fsm_state = "IDLE_MONITORING"
                    self.mins_since_irrigation += advance_minutes

            if record_telemetry:
                self._insert_telemetry(irrigated_this_step=irrigated_this_step)
            return self.get_status()

    def _apply_irrigation_pulse(self, duration_sec: int, reason: str, actor: str) -> float:
        max_sec = int(self.config["max_irrigation_sec"])
        clamped = min(max(1, int(duration_sec)), max_sec)
        liters = round((float(self.config["drip_flow_l_min"]) / 60.0) * clamped, 3)

        self.valve_open = True
        self.valve_target_sec = clamped
        self.valve_opened_mono = time.monotonic()
        self.valve_reason = reason
        self.fsm_state = "IRRIGATING"
        self.total_liters_applied = round(self.total_liters_applied + liters, 3)

        # Infiltracion fisica: 60% alcanza el bulbo superior de inmediato y 40% percola gradualmente
        total_gain_pct = moisture_gain_pct_from_liters(
            liters,
            bed_area_m2=float(self.config.get("bed_area_m2", 1.0)),
            root_depth_cm=float(self.config.get("root_depth_cm", 20.0)),
        )
        immediate_gain = 0.60 * total_gain_pct
        delayed_gain = 0.40 * total_gain_pct

        self.true_soil_moisture_pct = float(min(80.0, self.true_soil_moisture_pct + immediate_gain))
        self.pending_infiltration_pct = float(min(18.0, self.pending_infiltration_pct + delayed_gain))
        filtered_soil, _ = self.soil_filter.update(self.true_soil_moisture_pct, allow_step_jump=True)
        self.soil_moisture_pct = round(filtered_soil, 2)
        self.mins_since_irrigation = 0.0

        # Sincronizar el ultimo paso de la ventana para reflejar el riego aplicado
        if self.window_buf:
            self.window_buf[-1][0] = self.soil_moisture_pct
            self.window_buf[-1][4] = 0.0

        self.log_event(
            event_type="TINYML_IRRIGATION" if actor == "ESP32_TINYML" else "MANUAL_IRRIGATION",
            detail=(
                f"{reason} ({clamped}s · {liters:.2f} L en cama {self.config.get('bed_area_m2', 1.0)} m²)"
            ),
            actor=actor,
            liters=liters,
        )
        return liters

    def _insert_telemetry(self, irrigated_this_step: bool = False) -> None:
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
                    1 if (self.valve_open or irrigated_this_step) else 0,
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
            if self.config.get("mode") == "MAINTENANCE":
                raise ValueError(
                    "Sistema en modo MANTENIMIENTO (riego bloqueado). Cambie a modo Manual o Automático."
                )
            liters = self._apply_irrigation_pulse(duration_sec, "MANUAL_OVERRIDE", actor)
            if len(self.window_buf) == 4:
                self.last_prediction = self._run_tinyml_int8()
            self._insert_telemetry(irrigated_this_step=True)
            return {"status": "ok", "liters_applied": liters, "duration_sec": self.valve_target_sec}

    def stop_valve(self, actor: str) -> dict[str, Any]:
        with self._lock:
            self.valve_open = False
            self.valve_target_sec = 0
            self.valve_reason = "MANUAL_STOP"
            if not self.emergency_stopped and not self.soil_sensor_fault:
                self.fsm_state = "IDLE_MONITORING"
            self.log_event("VALVE_STOP", "Cierre manual de electroválvula", actor=actor)
            return {"status": "stopped"}

    def set_emergency_stop(self, active: bool, actor: str) -> dict[str, Any]:
        with self._lock:
            self.emergency_stopped = active
            if active:
                self.valve_open = False
                self.valve_target_sec = 0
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
            if len(self.window_buf) == 4 and not self.soil_sensor_fault:
                self.last_prediction = self._run_tinyml_int8()
            self.log_event(
                "CONFIG_UPDATED",
                (
                    f"Parámetros NVS actualizados (Cultivo: {self.config['crop_name']}, "
                    f"Ópt: {self.config['soil_opt_min']}-{self.config['soil_opt_max']}%, "
                    f"Área: {self.config['bed_area_m2']} m²)"
                ),
                actor=actor,
            )
            return self.config.copy()

    def run_scenario(self, scenario_name: str, actor: str) -> dict[str, Any]:
        with self._lock:
            if scenario_name == "hot_dry_day":
                self.scenario = "hot_dry_day"
                self.soil_sensor_fault = False
                self.true_soil_moisture_pct = min(self.true_soil_moisture_pct, 52.0)
                self.log_event("SCENARIO", "Escenario inyectado: Día caluroso seco en Caracas", actor=actor)
                for _ in range(3):
                    self.step(15, record_telemetry=True)
            elif scenario_name == "cloudy_humid_day":
                self.scenario = "cloudy_humid_day"
                self.soil_sensor_fault = False
                self.true_soil_moisture_pct = max(self.true_soil_moisture_pct, 63.0)
                self.log_event("SCENARIO", "Escenario inyectado: Día nublado húmedo", actor=actor)
                for _ in range(2):
                    self.step(15, record_telemetry=True)
            elif scenario_name == "power_outage_2h":
                self.valve_open = False
                self.valve_target_sec = 0
                self.log_event("POWER_OUTAGE", "Corte eléctrico simulado de 2 horas (válvula cerrada segura)", actor=actor)
                self.sim_time += timedelta(hours=2)
                self.true_soil_moisture_pct = max(36.0, self.true_soil_moisture_pct - 5.8)
                self.pending_infiltration_pct = 0.0
                self.mins_since_irrigation += 120.0
                self.config = self._load_nvs_config()
                self.log_event(
                    "POWER_RECOVERY",
                    "Reinicio automático tras corte de 2h: configuración NVS y RTC restaurados.",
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
                    "Corte de internet simulado: sistema continúa 100% operativo en Edge AI / LAN local.",
                    actor=actor,
                )
                self.step(15, record_telemetry=True)
            elif scenario_name == "recover_normal":
                self.scenario = "normal_caracas"
                self.soil_sensor_fault = False
                self.fault_streak = 0
                self.emergency_stopped = False
                self.fsm_state = "IDLE_MONITORING"
                if not self.valve_open:
                    self.valve_reason = "INIT_SAFE_CLOSED"
                self.log_event("SYSTEM_RECOVER", "Condiciones normales restauradas", actor=actor)
                self.step(15, record_telemetry=True)
            else:
                raise ValueError(f"Escenario desconocido: {scenario_name}")
            return self.get_status()

    # ------------------------------------------------------------------
    # Consultas de estado, historial y bitacora
    # ------------------------------------------------------------------
    def get_status(self, include_history: bool = False, history_limit: int = 36) -> dict[str, Any]:
        with self._lock:
            active_sec, remaining_sec = self._sync_valve_timer()
            if not self.valve_open and not self.emergency_stopped and not self.soil_sensor_fault:
                if self.valve_reason in ("SENSOR_FAIL_SAFE", "EMERGENCY_STOP"):
                    self.valve_reason = "INIT_SAFE_CLOSED"
            adc_dry = int(self.config["adc_dry"])
            adc_wet = int(self.config["adc_wet"])
            span = max(1, adc_dry - adc_wet)
            raw_adc = (
                4095
                if self.soil_sensor_fault
                else int(adc_dry - (self.soil_moisture_pct / 100.0) * span)
            )
            quant_info = {}
            q_path = PROC_DIR / "quantization_report.json"
            if q_path.exists():
                try:
                    q_data = json.loads(q_path.read_text(encoding="utf-8"))
                    quant_info = {
                        "model_name": q_data.get("model_name", "TinyML_MLP"),
                        "size_kb": q_data.get("int8", {}).get("size_kb"),
                        "tensor_arena_kb": q_data.get("int8", {}).get("tensor_arena_kb", 12.0),
                        "accuracy": q_data.get("int8", {}).get("accuracy"),
                        "rmse_pct": q_data.get("int8", {}).get("rmse_pct"),
                        "r2": q_data.get("int8", {}).get("r2"),
                        "est_esp32_latency_ms": q_data.get("int8", {}).get("est_esp32_latency_ms"),
                        "retrained_at_utc": q_data.get("retrained_at_utc"),
                        "backup_available": (PROC_DIR / "backup" / "tinyml_irrigation_int8.tflite").exists(),
                    }
                except (OSError, json.JSONDecodeError) as exc:
                    logger.warning("No se pudo leer quantization_report.json: %s", exc)
            payload: dict[str, Any] = {
                "timestamp": self.sim_time.isoformat(timespec="seconds"),
                "device_mode": "pc_simulator",
                "fsm_state": self.fsm_state,
                "mode": self.config["mode"],
                "scenario": self.scenario,
                "offline_mode": True,
                "internet_connected": self.internet_connected,
                "demo_mode": os.getenv("TINYML_DEMO_MODE", "1") != "0",
                "model_info": quant_info,
                "sensors": {
                    "soil_moisture_pct": None if self.soil_sensor_fault else round(self.soil_moisture_pct, 2),
                    "pending_infiltration_pct": round(self.pending_infiltration_pct, 2),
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
                    "active_duration_sec": active_sec,
                    "remaining_sec": remaining_sec,
                    "target_duration_sec": self.valve_target_sec,
                    "total_liters_applied": self.total_liters_applied,
                    "reason": self.valve_reason,
                },
                "config": self.config,
            }
            if include_history:
                payload["history"] = self.get_telemetry_history(limit=history_limit)
            return payload

    def get_telemetry_history(self, limit: int = 48) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM telemetry ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def reload_model_live(self, actor: str = "agronomo") -> dict[str, Any]:
        """Recarga el modelo TinyML INT8 y escalador Z-score en caliente y recalcula el pronostico al instante."""
        with self._lock:
            self._reload_model_and_scaler()
            # `self.window_buf` almacena lecturas fisicas crudas (sin normalizar): reevaluamos de inmediato
            if len(self.window_buf) == 4 and not self.soil_sensor_fault:
                self.last_prediction = self._run_tinyml_int8()
            self.log_event(
                "MODEL_UPDATED",
                f"Nuevo modelo TinyML INT8 ({round(self.tflite_path.stat().st_size / 1024.0, 2)} KB) recargado en vivo.",
                actor=actor,
            )
            return self.get_status()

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
