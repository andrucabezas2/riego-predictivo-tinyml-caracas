"""
01_data_generator.py
====================
Simulador fisico-agronomico calibrado para el microclima de un invernadero piloto
en Caracas, Venezuela (~900 m s.n.m.) enfocado en el cultivo de cilantro
(Coriandrum sativum).

Genera 90 dias de datos con muestreo cada 15 minutos (8.640 registros):
- Temperatura ambiental: 18 °C - 34 °C (ciclo diurno + ondas sinopticas).
- Humedad relativa: 45 % - 92 % (correlacion inversa con temperatura).
- Indice de evapotranspiracion (basado en VPD y radiacion solar diurna).
- Balance hidrico del sustrato para cilantro (optimo 55-75 %, estres < 42 %).
- Variables objetivo:
    * predicted_soil_moisture_60m (regresion a +60 min sin intervencion).
    * irrigation_needed (clasificacion: 0=No regar, 1=Preventivo corto, 2=Profundo).
- Inyeccion realista de ruido de sensores (deriva termica, picos espureos y
  perdida de paquetes) para validar las rutinas de limpieza del pipeline.

Autor: Proyecto de Tesis - Ingenieria en Sistemas (TinyML Riego Caracas)
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Constantes fisicas y agronomicas (Caracas / Cilantro)
DAYS = 90
INTERVAL_MIN = 15
STEPS_PER_DAY = (24 * 60) // INTERVAL_MIN  # 96
TOTAL_STEPS = DAYS * STEPS_PER_DAY  # 8640
HORIZON_STEPS = 4  # 4 * 15 min = 60 minutos

SOIL_OPTIMAL_MIN = 55.0
SOIL_OPTIMAL_MAX = 75.0
SOIL_CRITICAL_STRESS = 42.0
SOIL_PREVENTIVE_THRESHOLD = 55.0
SOIL_DEEP_THRESHOLD = 44.0

RANDOM_SEED = 42


def compute_vpd_kpa(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Calcula el Deficit de Presion de Vapor (VPD en kPa) con ecuacion de Tetens."""
    svp = 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    avp = svp * (rh_pct / 100.0)
    return np.clip(svp - avp, 0.05, 5.0)


def compute_et_index(
    temp_c: np.ndarray, rh_pct: np.ndarray, solar_norm: np.ndarray
) -> np.ndarray:
    """
    Calcula un indice de evapotranspiracion (ET_idx) calibrado para invernadero
    en Caracas (0.05 en noches humedas hasta ~1.45 en mediodias secos calurosos).
    """
    vpd = compute_vpd_kpa(temp_c, rh_pct)
    # Coeficiente de cultivo Kc promedio de Coriandrum sativum ~ 1.05
    kc_cilantro = 1.05
    et_idx = kc_cilantro * (0.48 * solar_norm + 0.34 * vpd + 0.012 * np.maximum(temp_c - 15.0, 0.0))
    return np.clip(et_idx, 0.04, 1.60)


def soil_evap_loss_per_step(soil_pct: float, et_idx: float) -> float:
    """
    Perdida de humedad volumetrica del sustrato (%) en un paso de 15 minutos.
    Incluye factor de disponibilidad hidrica y drenaje gravitacional por encima
    de capacidad de campo (~76 %).
    """
    availability = np.clip((soil_pct - 20.0) / 55.0, 0.25, 1.25)
    et_loss = 0.88 * et_idx * availability
    drainage = 0.22 * max(0.0, soil_pct - 76.0)
    return float(et_loss + drainage)


def simulate_caracas_greenhouse(seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta la simulacion fisico-agronomica de 90 dias y retorna:
      1. df_raw: dataset con ruido realista de sensores (deriva, picos, NaNs).
      2. df_clean_truth: referencia fisica limpia (ground truth) para auditoria.
    """
    rng = np.random.default_rng(seed)

    # Extra pasos al final para calcular horizonte exacto de +60 min
    n_sim = TOTAL_STEPS + HORIZON_STEPS
    timestamps = pd.date_range(
        start="2025-01-01 00:00:00", periods=n_sim, freq=f"{INTERVAL_MIN}min"
    )

    t_hours = np.arange(n_sim) * (INTERVAL_MIN / 60.0)
    hour_of_day = t_hours % 24.0
    day_of_sim = t_hours / 24.0

    # 1. Ondas sinopticas multi-dia (alternancia entre dias soleados secos y nublados humedos)
    synoptic_wave = (
        0.55 * np.sin(2 * np.pi * day_of_sim / 11.0 + 0.4)
        + 0.35 * np.sin(2 * np.pi * day_of_sim / 4.7 + 1.8)
        + 0.15 * np.cos(2 * np.pi * day_of_sim / 27.0)
    )
    cloud_cover = np.clip(0.35 - 0.28 * synoptic_wave + rng.normal(0, 0.08, n_sim), 0.0, 0.90)

    # 2. Radiacion solar normalizada (Caracas ~10.5° N: amanecer ~06:15, atardecer ~18:30)
    solar_raw = np.sin(np.pi * (hour_of_day - 6.25) / 12.25)
    solar_norm = np.where((hour_of_day >= 6.25) & (hour_of_day <= 18.5), np.maximum(0.0, solar_raw), 0.0)
    solar_norm = solar_norm * (1.0 - 0.65 * cloud_cover)

    # 3. Temperatura del aire dentro del invernadero en Caracas (18 °C - 34 °C)
    diurnal_temp = -np.cos(2 * np.pi * (hour_of_day - 5.2) / 24.0)  # min ~05:12, max ~17:12->ajustado
    diurnal_temp = np.sin(2 * np.pi * (hour_of_day - 8.2) / 24.0)  # min ~02:12, max ~14:12
    air_temp_true = (
        25.2
        + 5.8 * diurnal_temp
        + 1.9 * synoptic_wave
        + 1.4 * solar_norm
        + rng.normal(0, 0.25, n_sim)
    )
    air_temp_true = np.clip(air_temp_true, 18.0, 34.0)

    # 4. Humedad relativa del aire (45 % - 92 %, inversa a la temperatura)
    air_rh_true = (
        71.0
        - 16.5 * diurnal_temp
        - 7.5 * synoptic_wave
        + 8.0 * cloud_cover
        + rng.normal(0, 0.8, n_sim)
    )
    air_rh_true = np.clip(air_rh_true, 45.0, 92.0)

    # 5. Indice de evapotranspiracion
    et_true = compute_et_index(air_temp_true, air_rh_true, solar_norm)

    # 6. Dinamica de humedad del sustrato con politica de riego mixta realista
    # (mezcla de riegos oportunos, tardios y dias sin riego para cubrir todo el espacio de estados)
    soil_true = np.zeros(n_sim, dtype=np.float64)
    time_since_irr = np.zeros(n_sim, dtype=np.float64)
    irrigation_applied_pct = np.zeros(n_sim, dtype=np.float64)

    soil_true[0] = 66.0
    mins_since = 120.0

    # Variacion periodica del umbral de disparo historico para tener muestras balanceadas
    # de las 3 clases (0: No regar, 1: Preventivo, 2: Profundo)
    for i in range(1, n_sim):
        loss = soil_evap_loss_per_step(soil_true[i - 1], et_true[i - 1])
        next_soil = soil_true[i - 1] - loss + rng.normal(0, 0.08)

        # Determinar politica de riego historica variada por bloque de dias
        block = (i // (STEPS_PER_DAY * 3)) % 3
        irr_boost = 0.0
        if block == 0:
            # Operacion preventiva moderada
            if next_soil < 52.5 and rng.random() < 0.45:
                irr_boost = rng.uniform(14.0, 20.0)
        elif block == 1:
            # Operacion reactiva tardia (genera eventos de clase 2 y estres)
            if next_soil < 41.5 and rng.random() < 0.65:
                irr_boost = rng.uniform(22.0, 30.0)
        else:
            # Temporizador fijo (07:00 y 16:00)
            if abs(hour_of_day[i] - 7.0) < 0.01 or abs(hour_of_day[i] - 16.0) < 0.01:
                irr_boost = rng.uniform(12.0, 18.0)

        # Limite fisico de saturacion del sustrato
        if irr_boost > 0.0:
            next_soil = min(84.0, next_soil + irr_boost)
            mins_since = 0.0
            irrigation_applied_pct[i] = irr_boost
        else:
            mins_since += INTERVAL_MIN

        soil_true[i] = np.clip(next_soil, 24.0, 85.0)
        time_since_irr[i] = min(mins_since, 2880.0)

    # 7. Calculo exacto de variables objetivo (horizonte +60 min SIN intervencion nueva)
    pred_soil_60m = np.zeros(TOTAL_STEPS, dtype=np.float64)
    irrigation_needed = np.zeros(TOTAL_STEPS, dtype=np.int32)

    for i in range(TOTAL_STEPS):
        s_proj = soil_true[i]
        for h in range(HORIZON_STEPS):
            s_proj -= soil_evap_loss_per_step(s_proj, et_true[i + h])
        s_proj = float(np.clip(s_proj, 20.0, 85.0))
        pred_soil_60m[i] = s_proj

        # Reglas agronomicas de decision para cilantro (Coriandrum sativum)
        if s_proj < SOIL_DEEP_THRESHOLD or soil_true[i] < SOIL_CRITICAL_STRESS:
            irrigation_needed[i] = 2  # Riego profundo
        elif s_proj < SOIL_PREVENTIVE_THRESHOLD:
            irrigation_needed[i] = 1  # Riego preventivo corto
        else:
            irrigation_needed[i] = 0  # No regar

    # Recortar a los 8.640 registros exactos (90 dias)
    df_truth = pd.DataFrame(
        {
            "timestamp": timestamps[:TOTAL_STEPS],
            "soil_moisture_pct": np.round(soil_true[:TOTAL_STEPS], 3),
            "air_temp_c": np.round(air_temp_true[:TOTAL_STEPS], 3),
            "air_humidity_pct": np.round(air_rh_true[:TOTAL_STEPS], 3),
            "evapotranspiration_idx": np.round(et_true[:TOTAL_STEPS], 4),
            "time_since_last_irrigation_min": np.round(time_since_irr[:TOTAL_STEPS], 1),
            "predicted_soil_moisture_60m": np.round(pred_soil_60m, 3),
            "irrigation_needed": irrigation_needed,
        }
    )

    # 8. Inyeccion de ruido realista de sensores (para data/raw/)
    df_raw = df_truth.copy()

    # 8a. Ruido blanco de medicion + ligera deriva termica en sensor capacitivo de suelo
    thermal_drift = 0.06 * (air_temp_true[:TOTAL_STEPS] - 25.0)
    df_raw["soil_moisture_pct"] = (
        df_truth["soil_moisture_pct"] + thermal_drift + rng.normal(0, 0.45, TOTAL_STEPS)
    )
    df_raw["air_temp_c"] = df_truth["air_temp_c"] + rng.normal(0, 0.18, TOTAL_STEPS)
    df_raw["air_humidity_pct"] = df_truth["air_humidity_pct"] + rng.normal(0, 0.65, TOTAL_STEPS)

    # 8b. Picos espureos (outliers por interferencia EMI / lectura ADC defectuosa: ~1.5%)
    n_spikes = int(0.015 * TOTAL_STEPS)
    spike_idx_soil = rng.choice(TOTAL_STEPS, size=n_spikes, replace=False)
    spike_vals = rng.choice([-35.0, 35.0, 99.9, -15.0], size=n_spikes)
    df_raw.loc[spike_idx_soil, "soil_moisture_pct"] = np.where(
        spike_vals == 99.9,
        118.0,  # lectura fuera de rango fisico
        df_raw.loc[spike_idx_soil, "soil_moisture_pct"] + spike_vals,
    )

    spike_idx_temp = rng.choice(TOTAL_STEPS, size=n_spikes // 2, replace=False)
    df_raw.loc[spike_idx_temp, "air_temp_c"] += rng.choice([-18.0, 22.0], size=n_spikes // 2)

    # 8c. Perdida ocasional de paquetes (NaN: ~1.2% por canal)
    n_missing = int(0.012 * TOTAL_STEPS)
    for col in ["soil_moisture_pct", "air_temp_c", "air_humidity_pct"]:
        miss_idx = rng.choice(TOTAL_STEPS, size=n_missing, replace=False)
        df_raw.loc[miss_idx, col] = np.nan

    # Recalcular ET_idx observado con lecturas ruidosas (donde no sean NaN)
    valid_et = df_raw["air_temp_c"].notna() & df_raw["air_humidity_pct"].notna()
    solar_obs = solar_norm[:TOTAL_STEPS]
    df_raw.loc[valid_et, "evapotranspiration_idx"] = np.round(
        compute_et_index(
            np.clip(df_raw.loc[valid_et, "air_temp_c"].to_numpy(), 10.0, 50.0),
            np.clip(df_raw.loc[valid_et, "air_humidity_pct"].to_numpy(), 10.0, 100.0),
            solar_obs[valid_et.to_numpy()],
        ),
        4,
    )
    df_raw.loc[~valid_et, "evapotranspiration_idx"] = np.nan

    return df_raw, df_truth


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generando dataset fisico-agronomico (Caracas / Cilantro - 90 dias, 8.640 registros)...")
    df_raw, df_truth = simulate_caracas_greenhouse()

    raw_path = raw_dir / "caracas_cilantro_raw.csv"
    truth_path = raw_dir / "caracas_cilantro_ground_truth.csv"

    df_raw.to_csv(raw_path, index=False)
    df_truth.to_csv(truth_path, index=False)

    class_counts = df_truth["irrigation_needed"].value_counts().sort_index().to_dict()
    logger.info("Dataset crudo guardado en: %s (%d filas)", raw_path, len(df_raw))
    logger.info("Ground truth guardado en: %s", truth_path)
    logger.info("Distribucion de clases (0=No, 1=Preventivo, 2=Profundo): %s", class_counts)
    logger.info(
        "NaNs inyectados -> soil: %d, temp: %d, hum: %d",
        df_raw["soil_moisture_pct"].isna().sum(),
        df_raw["air_temp_c"].isna().sum(),
        df_raw["air_humidity_pct"].isna().sum(),
    )


if __name__ == "__main__":
    main()
