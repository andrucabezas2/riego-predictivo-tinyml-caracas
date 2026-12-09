/**
 * @file sensor_manager.cpp
 * @brief Lectura sincronizada de sensores, calibracion dinamica ADC, filtro
 *        Hampel causal (anillo crudo de 3 muestras) + Kalman 1D sin retardo
 *        ante pulsos reales de riego, y deteccion de fallos de sensores.
 */

#include "config.h"
#include "system_types.h"
#include <cmath>

#if !SIMULATION_MODE
#include <DHT.h>
static DHT g_dht(PIN_DHT_DATA, DHT22);
#endif

namespace SensorManager {

namespace {
struct CausalHampelKalman {
    float raw_ring[3] = {60.0f, 60.0f, 60.0f};
    float x = 60.0f;
    float p = 1.0f;
    float q = 0.14f;
    float r = 0.35f;
    float spike_thresh = 5.0f;
    bool initialized = false;

    static float median3(float a, float b, float c) {
        if (a > b) { float t = a; a = b; b = t; }
        if (b > c) { b = c; }
        return (a > b) ? a : b;
    }

    float update(float val, bool allow_step_jump) {
        if (!initialized) {
            x = val;
            raw_ring[0] = raw_ring[1] = raw_ring[2] = val;
            initialized = true;
            return x;
        }
        if (allow_step_jump && (val - x) > 3.0f && (val - x) < 32.0f) {
            raw_ring[0] = raw_ring[1] = raw_ring[2] = val;
            x = val;
            p = 0.5f;
            return x;
        }
        raw_ring[0] = raw_ring[1];
        raw_ring[1] = raw_ring[2];
        raw_ring[2] = val;

        float med = median3(raw_ring[0], raw_ring[1], raw_ring[2]);
        float eff = (fabsf(val - med) > spike_thresh) ? med : val;

        if (fabsf(eff - x) > spike_thresh) {
            x = eff;
            p = 0.5f;
            return x;
        }
        p += q;
        float k = p / (p + r);
        x += k * (eff - x);
        p *= (1.0f - k);
        return x;
    }
};

CausalHampelKalman g_soil_filter;
uint8_t g_fault_streak    = 0;
bool    g_sim_soil_fault  = false;
bool    g_sim_env_fault   = false;
float   g_sim_soil_state  = 63.0f;

float computeVpdKpa(float temp_c, float rh_pct) {
    float svp = 0.6108f * expf((17.27f * temp_c) / (temp_c + 237.3f));
    float avp = svp * (rh_pct / 100.0f);
    return fmaxf(0.05f, fminf(5.0f, svp - avp));
}

float computeEtIndex(float temp_c, float rh_pct, uint32_t epoch_val) {
    float hour_local = epochToLocalHourCaracas(epoch_val);
    float solar_norm = 0.0f;
    if (hour_local >= 6.25f && hour_local <= 18.5f) {
        solar_norm = fmaxf(0.0f, sinf(PI * (hour_local - 6.25f) / 12.25f));
    }
    float vpd = computeVpdKpa(temp_c, rh_pct);
    float et = 1.05f * (0.48f * solar_norm + 0.34f * vpd + 0.012f * fmaxf(temp_c - 15.0f, 0.0f));
    return fmaxf(0.04f, fminf(1.60f, et));
}
} // namespace

void begin() {
#if !SIMULATION_MODE
    analogReadResolution(12);
    pinMode(PIN_SOIL_ADC, INPUT);
    g_dht.begin();
#endif
    g_fault_streak = 0;
    Serial.println("[SENSOR] Modulo de sensores inicializado (Filtro Hampel-Kalman causal).");
}

void injectFault(bool soil_fault, bool env_fault) {
    g_sim_soil_fault = soil_fault;
    g_sim_env_fault = env_fault;
}

uint8_t consecutiveFaultCount() {
    return g_fault_streak;
}

SensorReading readSynchronized(const AgronomicConfig& cfg, uint32_t now_epoch, bool recent_irrigation) {
    SensorReading out{};
    out.epoch_utc = now_epoch;

    float raw_soil_pct = NAN;
    float raw_temp = NAN;
    float raw_hum = NAN;
    int   adc_val = 0;

#if SIMULATION_MODE
    float hour_local = epochToLocalHourCaracas(now_epoch);
    float diurnal = sinf(2.0f * PI * (hour_local - 8.2f) / 24.0f);
    raw_temp = g_sim_env_fault ? NAN : (25.5f + 5.5f * diurnal + (random(-20, 21) / 100.0f));
    raw_hum  = g_sim_env_fault ? NAN : (70.0f - 15.0f * diurnal + (random(-50, 51) / 100.0f));

    if (!g_sim_soil_fault) {
        ActuatorStatus act = ActuatorCtrl::getStatus();
        if (act.valve_open) {
            g_sim_soil_state = fminf(78.0f, g_sim_soil_state + 2.5f);
        } else {
            g_sim_soil_state = fmaxf(28.0f, g_sim_soil_state - 0.65f);
        }
        raw_soil_pct = g_sim_soil_state + (random(-35, 36) / 100.0f);
        int span = (cfg.adc_dry - cfg.adc_wet) >= MIN_ADC_CALIB_SPAN ? (cfg.adc_dry - cfg.adc_wet) : MIN_ADC_CALIB_SPAN;
        adc_val = static_cast<int>(cfg.adc_dry - (raw_soil_pct / 100.0f) * span);
    } else {
        adc_val = 4095;
        raw_soil_pct = -5.0f;
    }
#else
    long adc_sum = 0;
    for (int i = 0; i < 5; ++i) {
        adc_sum += analogRead(PIN_SOIL_ADC);
        delay(5);
    }
    adc_val = static_cast<int>(adc_sum / 5);

    if (adc_val > 50 && adc_val < 4040 && (cfg.adc_dry - cfg.adc_wet) >= MIN_ADC_CALIB_SPAN) {
        raw_soil_pct = 100.0f * static_cast<float>(cfg.adc_dry - adc_val) /
                       static_cast<float>(cfg.adc_dry - cfg.adc_wet);
    }
    raw_temp = g_dht.readTemperature();
    raw_hum  = g_dht.readHumidity();
#endif

    out.raw_soil_adc = adc_val;
    out.soil_sensor_ok = !isnan(raw_soil_pct) &&
                         raw_soil_pct >= VALID_SOIL_MIN &&
                         raw_soil_pct <= VALID_SOIL_MAX;
    out.env_sensor_ok  = !isnan(raw_temp) && !isnan(raw_hum) &&
                         raw_temp >= VALID_TEMP_MIN && raw_temp <= VALID_TEMP_MAX &&
                         raw_hum >= VALID_HUM_MIN && raw_hum <= VALID_HUM_MAX;

    if (out.soil_sensor_ok) {
        out.soil_moisture_pct = g_soil_filter.update(raw_soil_pct, recent_irrigation);
    } else {
        out.soil_moisture_pct = NAN;
    }

    if (out.env_sensor_ok) {
        out.air_temp_c = raw_temp;
        out.air_humidity_pct = raw_hum;
        out.evapotranspiration_idx = computeEtIndex(raw_temp, raw_hum, now_epoch);
    } else {
        out.air_temp_c = NAN;
        out.air_humidity_pct = NAN;
        out.evapotranspiration_idx = 0.5f;
    }

    out.valid = out.soil_sensor_ok && out.env_sensor_ok;
    if (out.valid) {
        g_fault_streak = 0;
    } else if (g_fault_streak < 255) {
        g_fault_streak++;
    }
    return out;
}

} // namespace SensorManager
