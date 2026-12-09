"""
agronomy_physics.py
===================
Modulo unico de fisica agronomica, hidraulica de goteo, infiltracion gradual
y filtrado causal de sensores compartido entre:
  - Generacion de dataset (`01_data_generator.py`)
  - Preprocesamiento causal (`02_eda_preprocess.py`)
  - Evaluacion de ahorro hidrico (`05_evaluate_metrics.py`)
  - Emulador en tiempo real (`user_app/backend/simulator_bridge.py`)

Elimina la duplicacion de ecuaciones y garantiza paridad matematica con el
firmware C++17 del ESP32 (`sensor_manager.cpp` / `main.cpp`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
import numpy as np


# Constantes hidraulicas del sustrato horticola en camas piloto de Caracas
DRIP_EFFICIENCY = 0.90          # Eficiencia de aplicacion por micro-goteo (90 %)
WETTED_STRIP_FRACTION = 0.2143  # Fraccion humedecida efectiva bajo cinta de goteo
FIELD_CAPACITY_PCT = 76.0       # Capacidad de campo del sustrato (%)
NIGHT_ET_FUNGAL_LIMIT = 0.22    # Umbral nocturno de baja ET para prevencion fungica


def compute_vpd_kpa(temp_c: np.ndarray | float, rh_pct: np.ndarray | float) -> np.ndarray | float:
    """Calcula el Deficit de Presion de Vapor (VPD en kPa) mediante ecuacion de Tetens."""
    svp = 0.6108 * np.exp((17.27 * np.asarray(temp_c)) / (np.asarray(temp_c) + 237.3))
    avp = svp * (np.asarray(rh_pct) / 100.0)
    vpd = np.clip(svp - avp, 0.05, 5.0)
    if np.isscalar(temp_c) and np.isscalar(rh_pct):
        return float(vpd)
    return vpd


def compute_solar_norm(
    hour_of_day: np.ndarray | float, cloud_cover: np.ndarray | float = 0.0
) -> np.ndarray | float:
    """Radiacion solar normalizada para Caracas (~10.5° N: 06:15 a 18:30)."""
    h = np.asarray(hour_of_day)
    raw = np.sin(np.pi * (h - 6.25) / 12.25)
    solar = np.where((h >= 6.25) & (h <= 18.5), np.maximum(0.0, raw), 0.0)
    solar = solar * (1.0 - 0.65 * np.asarray(cloud_cover))
    if np.isscalar(hour_of_day) and np.isscalar(cloud_cover):
        return float(solar)
    return solar


def compute_et_index(
    temp_c: np.ndarray | float,
    rh_pct: np.ndarray | float,
    solar_norm: np.ndarray | float,
    kc_crop: float = 1.05,
) -> np.ndarray | float:
    """Indice fisico de evapotranspiracion (ET_idx) para invernadero en Caracas."""
    vpd = compute_vpd_kpa(temp_c, rh_pct)
    t = np.asarray(temp_c)
    et_idx = kc_crop * (
        0.48 * np.asarray(solar_norm) + 0.34 * np.asarray(vpd) + 0.012 * np.maximum(t - 15.0, 0.0)
    )
    clipped = np.clip(et_idx, 0.04, 1.60)
    if np.isscalar(temp_c) and np.isscalar(rh_pct) and np.isscalar(solar_norm):
        return float(clipped)
    return clipped


def soil_evap_loss_per_step(soil_pct: float, et_idx: float, steps_eq: float = 1.0) -> float:
    """
    Perdida de humedad volumetrica (%) en `steps_eq` intervalos de 15 minutos,
    incluyendo disponibilidad radicular y percolacion por encima de capacidad de campo.
    """
    availability = float(np.clip((soil_pct - 20.0) / 55.0, 0.25, 1.25))
    et_loss = 0.88 * et_idx * availability * steps_eq
    drainage = 0.22 * max(0.0, soil_pct - FIELD_CAPACITY_PCT) * steps_eq
    return float(et_loss + drainage)


def moisture_gain_pct_from_liters(
    liters: float,
    bed_area_m2: float = 1.0,
    root_depth_cm: float = 20.0,
    efficiency: float = DRIP_EFFICIENCY,
) -> float:
    """
    Incremento fisico de humedad volumetrica (%) producido por `liters` litros
    en una cama de area `bed_area_m2` y profundidad radicular `root_depth_cm`.
    Para 1.0 m2 y 20 cm -> ~2.10 % por litro aplicado.
    """
    area = max(0.2, float(bed_area_m2))
    depth = max(5.0, float(root_depth_cm))
    wetted_volume_liters = WETTED_STRIP_FRACTION * 10.0 * area * depth
    return float((100.0 * efficiency * max(0.0, liters)) / wetted_volume_liters)


def compute_optimal_pulse_seconds(
    current_soil_pct: float,
    predicted_soil_60m: float,
    config: dict[str, Any],
    deep: bool = False,
) -> tuple[int, float]:
    """
    Calcula la dosis hidraulica exacta (duracion en segundos y volumen en litros)
    requerida para reponer la humedad proyectada sin saturar el sustrato,
    adaptandose al area de cultivo, profundidad radicular y caudal de goteros.
    """
    opt_min = float(config.get("soil_opt_min", 55.0))
    opt_max = float(config.get("soil_opt_max", 75.0))
    area_m2 = max(0.2, float(config.get("bed_area_m2", 1.0)))
    depth_cm = max(5.0, float(config.get("root_depth_cm", 20.0)))
    flow_l_min = max(0.2, float(config.get("drip_flow_l_min", 1.8)))
    max_sec = int(config.get("max_irrigation_sec", 180))

    # Objetivo de reposicion: banda media-baja para preventivo, banda media para profundo
    target_pct = (
        min(opt_max - 3.0, opt_min + 0.55 * (opt_max - opt_min))
        if deep
        else min(opt_max - 5.0, opt_min + 0.30 * (opt_max - opt_min))
    )
    baseline = min(current_soil_pct, predicted_soil_60m)
    deficit_pct = max(3.5 if not deep else 7.5, target_pct - baseline)
    # No superar nunca capacidad de campo
    deficit_pct = min(deficit_pct, max(2.0, FIELD_CAPACITY_PCT - current_soil_pct))

    pct_per_liter = moisture_gain_pct_from_liters(1.0, area_m2, depth_cm)
    liters_needed = deficit_pct / max(0.05, pct_per_liter)
    raw_sec = int(round((liters_needed / flow_l_min) * 60.0))
    clamped_sec = max(15, min(raw_sec, max_sec))
    actual_liters = round((flow_l_min / 60.0) * clamped_sec, 3)
    return clamped_sec, actual_liters


def evaluate_agronomic_decision(
    current_soil_pct: float,
    predicted_soil_60m: float,
    tinyml_decision: int,
    class_probs: list[float],
    et_idx: float,
    air_temp_c: float,
    mins_since_irrigation: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Evalua la politica de riego combinando la prediccion TinyML INT8 con los
    umbrales dinamicos del cultivo en NVS (adaptacion real multi-cultivo) y
    proteccion fitosanitaria nocturna contra hongos radiculares.

    Retorna diccionario con:
      - should_irrigate (bool)
      - pulse_type ('NONE' | 'TINYML_PREVENTIVE' | 'TINYML_DEEP')
      - effective_decision (0, 1, 2 adaptado al cultivo activo)
      - confidence_pct (float)
      - explanation (str en lenguaje claro para el operador/agronomo)
    """
    opt_min = float(config.get("soil_opt_min", 55.0))
    opt_max = float(config.get("soil_opt_max", 75.0))
    crit = float(config.get("soil_critical", 42.0))
    hyst = float(config.get("hysteresis_pct", 3.0))
    cooldown_ok = mins_since_irrigation >= 30.0

    drop_60m = max(0.0, current_soil_pct - predicted_soil_60m)
    raw_conf = float(max(class_probs)) * 100.0 if class_probs else 90.0

    # Adaptacion multi-cultivo: si los umbrales NVS difieren del cilantro base (55/42),
    # la cabeza fisica `predicted_soil_60m` guia la frontera exacta del cultivo actual.
    is_default_cilantro = abs(opt_min - 55.0) <= 1.5 and abs(crit - 42.0) <= 1.5

    if current_soil_pct < crit or predicted_soil_60m < (crit + 2.0) or (
        is_default_cilantro and tinyml_decision == 2
    ):
        eff_dec = 2
    elif predicted_soil_60m < opt_min or (
        is_default_cilantro and tinyml_decision == 1 and predicted_soil_60m < (opt_min + 1.0)
    ):
        eff_dec = 1
    else:
        eff_dec = 0

    # Confianza ajustada por distancia fisica al umbral
    margin = abs(predicted_soil_60m - (crit + 2.0 if eff_dec == 2 else opt_min))
    geom_conf = min(99.0, 78.0 + 4.2 * margin)
    confidence = round(0.6 * raw_conf + 0.4 * geom_conf, 1) if is_default_cilantro else round(geom_conf, 1)

    # Verificar bloqueos fisicos (cooldown, histeresis, proteccion nocturna fungica)
    if eff_dec == 0:
        return {
            "should_irrigate": False,
            "pulse_type": "NONE",
            "effective_decision": 0,
            "decision_label": "No Regar",
            "confidence_pct": confidence,
            "explanation": (
                f"Con {air_temp_c:.1f} °C la humedad bajará ~{drop_60m:.1f} % en 1 hora "
                f"(quedando en {predicted_soil_60m:.1f} %, dentro del rango ideal {opt_min:.0f}–{opt_max:.0f} %)."
            ),
        }

    if not cooldown_ok:
        wait_left = int(max(1, round(30.0 - mins_since_irrigation)))
        return {
            "should_irrigate": False,
            "pulse_type": "NONE",
            "effective_decision": eff_dec,
            "decision_label": "En absorción (espera)",
            "confidence_pct": confidence,
            "explanation": (
                f"Riego reciente hace {int(mins_since_irrigation)} min. Esperando {wait_left} min "
                "para que el agua termine de infiltrarse en las raíces."
            ),
        }

    if current_soil_pct > (opt_min + hyst) and eff_dec == 1:
        return {
            "should_irrigate": False,
            "pulse_type": "NONE",
            "effective_decision": 0,
            "decision_label": "No Regar (Histéresis)",
            "confidence_pct": confidence,
            "explanation": (
                f"La humedad actual ({current_soil_pct:.1f} %) aún tiene margen seguro sobre {opt_min:.0f} %. "
                "Se evita sobre-regar."
            ),
        }

    # Proteccion fitosanitaria nocturna (evita Pythium/Fusarium en noches humedas)
    if eff_dec == 1 and et_idx < NIGHT_ET_FUNGAL_LIMIT and current_soil_pct >= (crit + 7.0):
        return {
            "should_irrigate": False,
            "pulse_type": "NONE",
            "effective_decision": 0,
            "decision_label": "Pausa Nocturna Antifúngica",
            "confidence_pct": confidence,
            "explanation": (
                f"Evaporación nocturna muy baja (ET {et_idx:.2f}) y humedad segura ({current_soil_pct:.1f} %). "
                "Se pospone el riego preventivo hasta el amanecer para prevenir hongos."
            ),
        }

    if eff_dec == 2:
        return {
            "should_irrigate": True,
            "pulse_type": "TINYML_DEEP",
            "effective_decision": 2,
            "decision_label": "Riego Profundo",
            "confidence_pct": confidence,
            "explanation": (
                f"Pronóstico crítico ({predicted_soil_60m:.1f} % en 1 h, límite {crit:.0f} %) con {air_temp_c:.1f} °C. "
                "Se requiere reposición profunda inmediata."
            ),
        }

    return {
        "should_irrigate": True,
        "pulse_type": "TINYML_PREVENTIVE",
        "effective_decision": 1,
        "decision_label": "Riego Preventivo Corto",
        "confidence_pct": confidence,
        "explanation": (
            f"Con {air_temp_c:.1f} °C se evaporará ~{drop_60m:.1f} % en 1 h (bajando a {predicted_soil_60m:.1f} %, "
            f"debajo del mínimo ideal de {opt_min:.0f} %). Se anticipa micro-pulso preventivo."
        ),
    }


@dataclass
class CausalSensorFilter:
    """
    Filtro causal identico al ejecutado en tiempo real por el ESP32 (`sensor_manager.cpp`):
      1. Validacion de rango fisico.
      2. Mediana movil causal sobre anillo de lecturas crudas validas (ventana = 3):
         elimina el 100 % de picos espureos aislados sin mirar muestras futuras y
         jamas se bloquea ante cambios reales sostenidos.
      3. Retencion acotada ante perdida puntual de paquete + Filtro de Kalman 1D
         con enganche rapido ante pulsos reales de riego (evita retrasar escalones).
    """

    low_bound: float
    high_bound: float
    spike_threshold: float = 5.0
    q: float = 0.14
    r: float = 0.35
    raw_ring: list[float] = field(default_factory=list)
    x_est: float = 0.0
    p_est: float = 1.0
    initialized: bool = False
    missing_streak: int = 0

    def update(self, raw_value: float | None, allow_step_jump: bool = False) -> tuple[float, bool]:
        """Procesa una lectura cruda y retorna (valor_filtrado, lectura_valida)."""
        if raw_value is None or (isinstance(raw_value, float) and math.isnan(raw_value)):
            self.missing_streak += 1
            if self.initialized and self.missing_streak <= 4:
                return self.x_est, True
            return float("nan"), False

        val = float(raw_value)
        if val < self.low_bound or val > self.high_bound:
            self.missing_streak += 1
            if self.initialized and self.missing_streak <= 4:
                return self.x_est, True
            return float("nan"), False

        self.missing_streak = 0

        if not self.initialized:
            self.initialized = True
            self.x_est = val
            self.raw_ring = [val, val, val]
            return val, True

        # Si acaba de ocurrir un riego real y hay escalon positivo razonable (< 32%),
        # sincronizar el anillo crudo de inmediato para no introducir retardo de 1 paso
        if allow_step_jump and 3.0 < (val - self.x_est) < 32.0:
            self.raw_ring = [val, val, val]
            self.x_est = val
            self.p_est = 0.5
            return float(self.x_est), True

        self.raw_ring.append(val)
        if len(self.raw_ring) > 3:
            self.raw_ring.pop(0)

        med_val = float(np.median(self.raw_ring))
        # Filtro Hampel causal: solo sustituye por la mediana si hay pico espureo (> umbral),
        # evitando el retardo de fase de 15 min durante el secado monotono normal
        effective_val = med_val if abs(val - med_val) > self.spike_threshold else val

        if abs(effective_val - self.x_est) > self.spike_threshold:
            self.x_est = effective_val
            self.p_est = 0.5
            return float(self.x_est), True

        # Actualizacion estandar Kalman 1D causal
        self.p_est += self.q
        k_gain = self.p_est / (self.p_est + self.r)
        self.x_est += k_gain * (effective_val - self.x_est)
        self.p_est *= 1.0 - k_gain
        return float(self.x_est), True
