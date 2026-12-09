#ifndef CONFIG_H
#define CONFIG_H

// ============================================================================
// Configuracion de Hardware, Seguridad Local y Parametros Agronomicos
// Invernadero Piloto en Caracas - Cultivo: Cilantro (Coriandrum sativum)
// ============================================================================

#include <Arduino.h>

// Habilitar modo simulacion para pruebas completas via puerto Serial sin
// requerir sensores fisicos conectados (0 = Hardware Real, 1 = Simulacion)
#ifndef SIMULATION_MODE
#define SIMULATION_MODE 1
#endif

// --- Mapa de Pines ESP32 ---
constexpr uint8_t PIN_SOIL_ADC        = 34; // Sensor capacitivo humedad de suelo (ADC1_CH6)
constexpr uint8_t PIN_DHT_DATA        = 4;  // Sensor DHT22 temperatura/humedad ambiental
constexpr uint8_t PIN_VALVE_RELAY     = 26; // Rele de electrovalvula/bomba
constexpr uint8_t PIN_LED_STATUS      = 2;  // LED integrado de diagnostico
constexpr uint8_t PIN_I2C_SDA         = 21; // Bus I2C para RTC DS3231 / BME280
constexpr uint8_t PIN_I2C_SCL         = 22;
constexpr bool    RELAY_ACTIVE_HIGH   = true;

// --- Red Wi-Fi Local Offline y Credenciales Locales ---
constexpr char WIFI_AP_SSID[]         = "Invernadero_Caracas_TinyML";
constexpr char WIFI_AP_PASS[]         = "Cilantro2025!";
constexpr uint16_t LOCAL_API_PORT     = 80;
constexpr char LOCAL_OPERATOR_PIN[]   = "1234";
constexpr char LOCAL_ADMIN_PIN[]      = "2025";

// El DS3231 se sincroniza a la hora local de compilacion en Caracas (VET, UTC-4)
constexpr bool RTC_USES_LOCAL_VET     = true;

// --- Tiempos de Muestreo, Watchdog de Hardware y Rotacion Flash ---
#if SIMULATION_MODE
constexpr uint32_t SAMPLE_INTERVAL_MS = 5000UL;   // 5 s en simulacion serial
#else
constexpr uint32_t SAMPLE_INTERVAL_MS = 900000UL; // 15 min (900.000 ms) en campo
#endif
constexpr uint32_t CONTROL_TICK_MS    = 500UL;    // Ciclo FSM y watchdog de actuador
constexpr uint32_t HW_WDT_TIMEOUT_S   = 15UL;     // Watchdog hardware ESP32 (cierre seguro ante cuelgue)
constexpr size_t   MAX_AUDIT_LOG_BYTES= 131072UL; // Rotacion automatica LittleFS a 128 KB

// --- Calibracion por Defecto del Sensor Capacitivo (ADC 12-bit: 0..4095) ---
constexpr int DEFAULT_ADC_DRY         = 3150;     // 0 % humedad (aire seco)
constexpr int DEFAULT_ADC_WET         = 1280;     // 100 % humedad (sustrato saturado)
constexpr int MIN_ADC_CALIB_SPAN      = 200;      // Margen minimo (adc_dry - adc_wet)

// --- Parametros Agronomicos e Hidraulicos por Defecto (Cilantro) ---
constexpr float DEFAULT_SOIL_OPT_MIN  = 55.0f;    // Humedad optima minima (%)
constexpr float DEFAULT_SOIL_OPT_MAX  = 75.0f;    // Humedad optima maxima (%)
constexpr float DEFAULT_SOIL_CRITICAL = 42.0f;    // Punto critico de estres hidrico (%)
constexpr float DEFAULT_HYSTERESIS    = 3.0f;     // Banda muerta de histeresis (%)
constexpr float DEFAULT_FLOW_L_MIN    = 1.8f;     // Caudal total linea de goteo (L/min)
constexpr float DEFAULT_BED_AREA_M2   = 1.0f;     // Area de cama de cultivo (m2)
constexpr float DEFAULT_ROOT_DEPTH_CM = 20.0f;    // Profundidad efectiva radicular (cm)
constexpr float DRIP_EFFICIENCY       = 0.90f;    // Eficiencia de micro-goteo (90 %)
constexpr float WETTED_STRIP_FRAC     = 0.2143f;  // Fraccion de volumen humedecido
constexpr float FIELD_CAPACITY_PCT    = 76.0f;    // Capacidad de campo del sustrato (%)
constexpr float NIGHT_ET_FUNGAL_LIMIT = 0.22f;    // Pausa antifungica nocturna si ET < 0.22
constexpr uint32_t DEFAULT_MAX_IRR_S  = 180UL;    // Watchdog maximo de riego continuo (3 min)
constexpr uint32_t COOLDOWN_MIN       = 30UL;     // Espera minima entre riegos automaticos

// --- Limites Fisicos para Deteccion de Fallos de Sensores ---
constexpr float VALID_SOIL_MIN        = 5.0f;
constexpr float VALID_SOIL_MAX        = 98.0f;
constexpr float VALID_TEMP_MIN        = 10.0f;
constexpr float VALID_TEMP_MAX        = 48.0f;
constexpr float VALID_HUM_MIN         = 15.0f;
constexpr float VALID_HUM_MAX         = 100.0f;
constexpr uint8_t MAX_CONSECUTIVE_FAULTS = 3;

// --- Memoria Tensor Arena para TFLite Micro (< 16 KB obligatorio) ---
constexpr size_t TFLM_TENSOR_ARENA_SIZE = 12 * 1024; // 12 KB estaticos en SRAM

inline float epochToLocalHourCaracas(uint32_t epoch_val) {
    float h = (epoch_val % 86400UL) / 3600.0f;
    return RTC_USES_LOCAL_VET ? h : fmodf(h + 20.0f, 24.0f);
}

#endif // CONFIG_H
