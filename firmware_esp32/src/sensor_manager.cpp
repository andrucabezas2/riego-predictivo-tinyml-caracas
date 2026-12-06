/**
 * @file sensor_manager.cpp
 * @brief Lectura sincronizada de sensores, calibracion dinamica ADC, filtro de
 *        mediana + Kalman 1D y deteccion de desconexion/deriva de sensores.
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
struct Kalman1D {
    float x = 60.0f;
    float p = 2.0f;
    float q = 0.08f; // Ruido de proceso
    float r = 0.65f; // Ruido de medicion
    bool initialized = false;

    float update(float z) {
        if (!initialized) {
            x = z;
            initialized = true;
            return x;
        }
        p += q;
        float k = p / (p + r);
        x += k * (z - x);
        p *= (1.0f - k);
        return x;
    }
};

constexpr int MEDIAN_WIN = 5;
float g_soil_ring[MEDIAN_WIN] = {0};
int   g_ring_count = 0;
int   g_ring_idx   = 0;

Kalman1D g_soil_kalman;
uint8_t  g_fault_streak = 0;
bool     g_sim_soil_fault = false;
bool     g_sim_env_fault  = false;
float    g_sim_soil_state = 63.0f;

float medianOfArray(const float* arr, int n) {
    float tmp[MEDIAN_WIN];
    for (int i = 0; i < n; ++i) tmp[i] = arr[i];
    // Insertion sort (n <= 5, O(1) en ESP32)
    for (int i = 1; i < n; ++i) {
        float key = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > key) {
            tmp[j + 1] = tmp[j];
            --j;
        }
        tmp[j + 1] = key;
    }
    return tmp[n / 2];
}

float computeVpdKpa(float temp_c, float rh_pct) {
    float svp = 0.6108f * expf((17.27f * temp_c) / (temp_c + 237.3f));
    float avp = svp * (rh_pct / 100.0f);
    float vpd = svp - avp;
    return fmaxf(0.05f, fminf(5.0f, vpd));
}

float computeEtIndex(float temp_c, float rh_pct, uint32_t epoch_utc) {
    // Estimar hora local Caracas (UTC-4)
    float hour_local = fmodf(((epoch_utc % 86400UL) / 3600.0f) + 20.0f, 24.0f);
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
    g_ring_count = 0;
    g_ring_idx = 0;
    g_fault_streak = 0;
    Serial.println("[SENSOR] Modulo de sensores inicializado.");
}

void injectFault(bool soil_fault, bool env_fault) {
    g_sim_soil_fault = soil_fault;
    g_sim_env_fault = env_fault;
}

uint8_t consecutiveFaultCount() {
    return g_fault_streak;
}

SensorReading readSynchronized(const AgronomicConfig& cfg, uint32_t now_epoch) {
    SensorReading out{};
    out.epoch_utc = now_epoch;

    float raw_soil_pct = NAN;
    float raw_temp = NAN;
    float raw_hum = NAN;
    int   adc_val = 0;

#if SIMULATION_MODE
    // Simulacion fisica local de microclima de Caracas para pruebas sin hardware
    float hour_local = fmodf(((now_epoch % 86400UL) / 3600.0f) + 20.0f, 24.0f);
    float diurnal = sinf(2.0f * PI * (hour_local - 8.2f) / 24.0f);
    raw_temp = g_sim_env_fault ? NAN : (25.5f + 5.5f * diurnal + (random(-20, 21) / 100.0f));
    raw_hum  = g_sim_env_fault ? NAN : (70.0f - 15.0f * diurnal + (random(-50, 51) / 100.0f));

    if (!g_sim_soil_fault) {
        // Dinamica simple de secado + recarga cuando la valvula esta abierta
        ActuatorStatus act = ActuatorCtrl::getStatus();
        if (act.valve_open) {
            g_sim_soil_state = fminf(78.0f, g_sim_soil_state + 2.5f);
        } else {
            g_sim_soil_state = fmaxf(28.0f, g_sim_soil_state - 0.65f);
        }
        raw_soil_pct = g_sim_soil_state + (random(-35, 36) / 100.0f);
        adc_val = static_cast<int>(
            cfg.adc_dry - (raw_soil_pct / 100.0f) * (cfg.adc_dry - cfg.adc_wet)
        );
    } else {
        adc_val = 4095; // Circuito abierto simulado
        raw_soil_pct = -5.0f;
    }
#else
    // Promedio de 5 lecturas rapidas ADC para mitigar ruido electrico
    long adc_sum = 0;
    for (int i = 0; i < 5; ++i) {
        adc_sum += analogRead(PIN_SOIL_ADC);
        delay(5);
    }
    adc_val = static_cast<int>(adc_sum / 5);

    // Deteccion de cortocircuito (ADC ~ 0) o cable desconectado (ADC ~ 4095)
    if (adc_val > 50 && adc_val < 4040 && cfg.adc_dry != cfg.adc_wet) {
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
        // Filtro de mediana movil + filtro Kalman 1D
        g_soil_ring[g_ring_idx] = raw_soil_pct;
        g_ring_idx = (g_ring_idx + 1) % MEDIAN_WIN;
        if (g_ring_count < MEDIAN_WIN) g_ring_count++;
        float med_soil = medianOfArray(g_soil_ring, g_ring_count);
        out.soil_moisture_pct = g_soil_kalman.update(med_soil);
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
    } else {
        if (g_fault_streak < 255) g_fault_streak++;
    }
    return out;
}

} // namespace SensorManager
