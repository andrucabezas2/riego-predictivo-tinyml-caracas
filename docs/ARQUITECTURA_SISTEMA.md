# Arquitectura del Sistema Predictivo de Riego Automatizado con TinyML

**Trabajo Especial de Grado:** *Sistema Predictivo de Riego Automatizado con Tecnología TinyML para un Invernadero Piloto en Caracas*  
**Cultivo objetivo:** Cilantro (*Coriandrum sativum*) — adaptable multi-cultivo en NVS  
**Enfoque arquitectónico:** 100 % Local (*Edge AI / Offline-First*), alineado al Decreto N.° 3.390 (Software Libre).

---

## 1. Diagrama de Bloques de Hardware (Nodo Edge ESP32)

```mermaid
flowchart LR
    subgraph SENSORES["Adquisicion de Campo (Invernadero)"]
        S1["Sensor Capacitivo Humedad Suelo<br/>(ADC1_CH6 / GPIO 34)"]
        S2["Sensor Ambiental DHT22 / BME280<br/>(Temp + HR / GPIO 4 o I2C)"]
        S3["Reloj Tiempo Real DS3231 RTC<br/>(Bus I2C GPIO 21/22 + Bateria CR2032)"]
    end

    subgraph ESP32["Microcontrolador ESP32 (Procesamiento 100% Local)"]
        SM["SensorManager<br/>Filtro Hampel Causal + Kalman 1D"]
        TFLM["Motor TinyML INT8 (TFLite Micro)<br/>TinyML_MLP 7.05 KB Flash / 12 KB Arena (~1.42 ms)"]
        FSM["Maquina de Estados Finitos (FSM)<br/>Dosificacion Dinamica + Antifungico + Watchdog"]
        NVS["Persistencia No Volatil<br/>NVS (Config) + LittleFS (PWA + CSV + Modelo OTA)"]
        AP["Servidor REST + Wi-Fi AP Local<br/>SSID: Invernadero_Caracas_TinyML"]
    end

    subgraph ACTUADORES["Control Hidraulico"]
        REL["Modulo Rele Optoacoplado<br/>(GPIO 26)"]
        VAL["Electrovalvula 12V (NC) / Bomba<br/>Linea de Micro-Goteo"]
    end

    subgraph USUARIO["Gestion Local Offline (LAN / AP)"]
        PWA["PWA Modular Responsiva (Movil / PC)<br/>Operador y Agronomo"]
    end

    S1 --> SM
    S2 --> SM
    S3 --> SM
    SM --> TFLM
    TFLM --> FSM
    FSM <--> NVS
    FSM --> REL --> VAL
    AP <--> FSM
    AP <--> NVS
    PWA <-->|"HTTP/JSON Unificado (Sin Internet)"| AP
```

---

## 2. Flujo del Pipeline TinyML Causal v3 (Entrenamiento, Reentrenamiento MLOps y Despliegue INT8)

```mermaid
flowchart TD
    P["agronomy_physics.py + tflite_utils.py<br/>Nucleo Unico DRY: Fisica Climatica, Filtro Causal,<br/>Arquitecturas Keras, Cuantizacion INT8 y Headers C++17"] --> A
    P --> B
    P --> D
    P --> F
    P --> J

    A["01_data_generator.py<br/>Simulador Fisico-Agronomico Caracas<br/>90 dias / 8.640 registros (15 min) + Ruido"] --> B["02_eda_preprocess.py<br/>Filtrado 100% Causal Hampel + Kalman 1D<br/>Ventanas 4x7 (1h) + Z-Score"]
    B --> C["scaler_params.h / scaler_params.json<br/>Constantes exactas Z-Score (C++17 y Python)"]
    B --> D["03_train_model.py<br/>Comparativa Multitarea:<br/>MLP vs Conv1D vs LSTM"]
    D --> E["Modelo Ganador Float32<br/>TinyML_MLP (1.672 params, RMSE 0.63%)"]
    E --> F["04_quantize_tflm.py<br/>Full Integer Quantization INT8<br/>(Representative Dataset Caracas)"]
    F --> G["tinyml_irrigation_int8.tflite<br/>7.05 KB (< 40 KB) | Caida Acc: 0.077% | ~1.42 ms"]
    G --> H["model_data.h + LittleFS /model.tflite<br/>Respaldo de fabrica + Actualizacion Wi-Fi validada"]
    G --> I["05_evaluate_metrics.py<br/>Graficos 300 DPI + Simulacion 30 dias<br/>Ahorro Hidrico: 31.2% vs Temporizador"]
    G --> J["user_app + retrain_pipeline.py<br/>Campeon vs. Retador · Replay Climatico sin Fuga<br/>Veto Recall Clase 2 (2%) · Rollback Atomico"]
```

---

## 3. Máquina de Estados Finitos (FSM) del Firmware ESP32

```mermaid
stateDiagram-v2
    [*] --> BOOT_RECOVERY: Encendido / Reinicio
    BOOT_RECOVERY --> IDLE_MONITORING: Carga NVS + RTC + Modelo INT8 (LittleFS o Fabrica) OK
    BOOT_RECOVERY --> FAIL_SAFE: Error critico TFLM

    IDLE_MONITORING --> TINYML_INFER: Ventana 4 lecturas lista (cada 15 min)
    IDLE_MONITORING --> IRRIGATING: Comando Riego Manual Temporizado
    IDLE_MONITORING --> FAIL_SAFE: >= 3 fallos consecutivos de sensor
    IDLE_MONITORING --> EMERGENCY_STOP: Boton Parada de Emergencia

    TINYML_INFER --> IRRIGATING: Dosis dinamica Preventiva (Clase 1) o Profunda (Clase 2)
    TINYML_INFER --> IDLE_MONITORING: No regar (Clase 0 / Cooldown / Histeresis / Pausa Antifungica)

    IRRIGATING --> IDLE_MONITORING: Tiempo calculado o Watchdog alcanzado
    IRRIGATING --> FAIL_SAFE: Desconexion de sensor durante riego
    IRRIGATING --> EMERGENCY_STOP: Parada de Emergencia inmediata

    FAIL_SAFE --> IDLE_MONITORING: Sensores recuperados en rango fisico
    EMERGENCY_STOP --> IDLE_MONITORING: Liberacion manual por Operador/Admin
```

---

## 4. Diagrama de Casos de Uso (Aplicación Web Local Offline)

```mermaid
flowchart LR
    OP(["Operador de Campo<br/>(PIN Local PBKDF2)"])
    AG(["Agronomo / Administrador<br/>(PIN Local PBKDF2)"])

    subgraph APP["PWA Modular Local Offline (PC y Movil)"]
        UC1["Monitorear Humedad Real,<br/>Pronostico +60 min y Explicacion IA"]
        UC2["Activar Riego Manual<br/>Temporizado con Watchdog"]
        UC3["Activar / Liberar<br/>Parada de Emergencia"]
        UC4["Consultar y Exportar<br/>Bitacora CSV (INSAI) y Telemetria"]
        UC5["Editar Cultivo, Area/Raiz<br/>y Calibracion ADC (NVS)"]
        UC6["Cambiar Modo Operacion<br/>(TinyML / Manual / Mant.)"]
        UC7["Reentrenar IA en PC y<br/>Actualizar ESP32 por Wi-Fi Local"]
        UC8["Ejecutar Laboratorio de<br/>Simulacion de Clima y Fallos"]
    end

    OP --> UC1
    OP --> UC2
    OP --> UC3
    OP --> UC4

    AG --> UC1
    AG --> UC2
    AG --> UC3
    AG --> UC4
    AG --> UC5
    AG --> UC6
    AG --> UC7
    AG --> UC8
```
