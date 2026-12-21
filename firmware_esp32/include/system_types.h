#ifndef SYSTEM_TYPES_H
#define SYSTEM_TYPES_H

// ============================================================================
// Tipos de Datos Compartidos y Sincronizacion Thread-Safe (FreeRTOS ESP32)
// ============================================================================

#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

enum class OperatingMode : uint8_t {
    AUTO_TINYML = 0,
    MANUAL      = 1,
    MAINTENANCE = 2
};

enum class SystemFSMState : uint8_t {
    BOOT_RECOVERY   = 0,
    IDLE_MONITORING = 1,
    TINYML_INFER    = 2,
    IRRIGATING      = 3,
    FAIL_SAFE       = 4,
    EMERGENCY_STOP  = 5
};

enum class IrrigationClass : uint8_t {
    NO_IRRIGATION     = 0,
    PREVENTIVE_SHORT  = 1,
    DEEP_IRRIGATION   = 2
};

struct SensorReading {
    uint32_t epoch_utc;
    float soil_moisture_pct;
    float air_temp_c;
    float air_humidity_pct;
    float evapotranspiration_idx;
    int   raw_soil_adc;
    bool  soil_sensor_ok;
    bool  env_sensor_ok;
    bool  valid;
};

struct TinyMLPrediction {
    float predicted_soil_60m;
    IrrigationClass decision;
    float class_probs[3];
    uint32_t latency_us;
    bool valid;
};

struct AgronomicConfig {
    char crop_name[32];
    float soil_opt_min;
    float soil_opt_max;
    float soil_critical;
    float hysteresis_pct;
    float drip_flow_l_min;
    float bed_area_m2;
    float root_depth_cm;
    uint32_t max_irrigation_sec;
    int adc_dry;
    int adc_wet;
    OperatingMode mode;
};

struct ActuatorStatus {
    bool valve_open;
    bool emergency_stopped;
    uint32_t active_duration_sec;
    uint32_t target_duration_sec;
    float session_liters;
    float total_liters_applied;
    uint32_t last_irrigation_epoch;
    char reason[48];
};

// Prototipos de modulos
namespace SensorManager {
    void begin();
    SensorReading readSynchronized(const AgronomicConfig& cfg, uint32_t now_epoch, bool recent_irrigation = false);
    void injectFault(bool soil_fault, bool env_fault);
    uint8_t consecutiveFaultCount();
}

namespace TinyMLEngine {
    bool begin();
    bool reloadFromLittleFS();
    bool isUsingDynamicModel();
    size_t activeModelBytes();
    bool pushReading(const SensorReading& reading, float time_since_irr_min);
    bool isWindowReady();
    TinyMLPrediction runInference();
    size_t arenaUsedBytes();
}

namespace ActuatorCtrl {
    void begin();
    void startIrrigation(uint32_t duration_sec, const char* reason, const AgronomicConfig& cfg, uint32_t now_epoch);
    void stopIrrigation(const char* reason, uint32_t now_epoch);
    void triggerEmergencyStop(uint32_t now_epoch);
    void clearEmergencyStop();
    void update(const AgronomicConfig& cfg, uint32_t now_epoch);
    ActuatorStatus getStatus();
    void restoreTotalLiters(float liters, uint32_t last_epoch);
}

namespace StorageRTC {
    void begin();
    uint32_t getEpochNow();
    bool isRtcHealthy();
    void loadConfig(AgronomicConfig& cfg);
    void saveConfig(const AgronomicConfig& cfg);
    void saveRuntimeState(float total_liters, uint32_t last_irr_epoch, bool power_loss_flag);
    void loadRuntimeState(float& total_liters, uint32_t& last_irr_epoch);
    void appendAuditLog(uint32_t epoch, const char* event_type, const char* detail, float liters);
    void appendTelemetryRow(const SensorReading& r, float time_since_irr_min);
    void formatIsoTimestamp(uint32_t epoch, char* out_buf, size_t out_len);
    String readRecentLogsJson(size_t max_lines = 40);
    String readTelemetryHistoryJson(size_t max_lines = 36);
}

namespace LocalAPI {
    void begin(AgronomicConfig* cfg_ptr, SensorReading* last_reading_ptr,
               TinyMLPrediction* last_pred_ptr, SystemFSMState* fsm_state_ptr,
               SemaphoreHandle_t state_mutex);
}

#endif // SYSTEM_TYPES_H
