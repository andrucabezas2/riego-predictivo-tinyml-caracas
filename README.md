<div align="center">

# 🌱 Sistema Predictivo de Riego Automatizado con TinyML (ESP32)

### *Edge AI 100 % Local y Offline-First para un Invernadero Piloto de Cilantro en Caracas*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite Micro](https://img.shields.io/badge/TinyML-TFLite%20Micro%20INT8-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite/microcontrollers)
[![ESP32](https://img.shields.io/badge/Hardware-ESP32%20(C%2B%2B17)-E7352C?style=for-the-badge&logo=espressif&logoColor=white)](https://www.espressif.com/)
[![FastAPI](https://img.shields.io/badge/API%20Local-FastAPI%20%2B%20PWA-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Offline First](https://img.shields.io/badge/Arquitectura-100%25%20Offline-2E7D32?style=for-the-badge)](#por-qué-se-hace)

**Predice la humedad del suelo a +60 minutos directamente dentro de un microcontrolador ESP32, sin internet ni nube, logrando un 32.4 % de ahorro de agua y cero estrés hídrico.**

[¿Qué hace?](#-qué-hace-este-proyecto) •
[Demo en Vivo](#-demo-visual-de-la-aplicación-web-offline-pwa) •
[¿Por qué?](#-por-qué-se-hace) •
[Reentrenar IA](#-reentrenamiento-de-ia-en-pc-y-actualización-wi-fi) •
[Paso a Producción](#-paso-a-producción-invernadero-real-web-pc-y-móvil) •
[Estructura](#-estructura-del-proyecto)

</div>

---

## 📌 Tabla de Contenidos

1. [¿Qué hace este proyecto?](#-qué-hace-este-proyecto)
2. [¿Por qué se hace?](#-por-qué-se-hace)
3. [¿Cómo funciona?](#%EF%B8%8F-cómo-funciona)
4. [Elección del Modelo TinyML](#-elección-del-modelo-tinyml)
5. [Resultados Verificados](#-resultados-verificados)
6. [Reentrenamiento de IA en PC y Actualización Wi-Fi](#-reentrenamiento-de-ia-en-pc-y-actualización-wi-fi)
7. [Paso a Producción (Invernadero Real: Web PC y Móvil)](#-paso-a-producción-invernadero-real-web-pc-y-móvil)
8. [Cómo aplicarlo en un invernadero o huerto real](#-cómo-aplicarlo-en-un-invernadero-o-huerto-real)
9. [Aplicación Web Local (PWA) y Seguridad](#-aplicación-web-local-pwa-y-seguridad)
10. [Estructura del Proyecto](#-estructura-del-proyecto)
11. [Pruebas Automatizadas](#-pruebas-automatizadas)

---

## 🌿 ¿Qué hace este proyecto?

Este proyecto es un **sistema completo de riego inteligente** pensado para el cultivo de **cilantro (*Coriandrum sativum*)** en un invernadero piloto en **Caracas, Venezuela**.

A diferencia de un riego tradicional que solo enciende el agua a horas fijas o espera a que la tierra ya esté seca, este sistema:

1. **Mide** constantemente la humedad del suelo, la temperatura y la humedad del aire.
2. **Limpia el ruido** de los sensores con filtros matemáticos (Mediana + Filtro de Kalman 1D) para evitar lecturas falsas.
3. **Predice el futuro (+60 minutos)** usando una red neuronal diminuta (**TinyML**) que corre **dentro del propio microcontrolador ESP32** en menos de 2 milisegundos.
4. **Decide automáticamente** si debe:
   - `Clase 0` — **No regar** (la humedad se mantendrá en zona óptima).
   - `Clase 1` — **Riego preventivo corto (45 s)** antes de que el sustrato pierda demasiada agua.
   - `Clase 2` — **Riego profundo (95 s)** cuando se proyecta una caída fuerte de humedad.
5. **Se controla desde el celular o PC sin internet**, gracias a una aplicación web local (**PWA**) conectada al Wi-Fi propio del invernadero, con roles de usuario, parada de emergencia y exportación de bitácoras en CSV para trazabilidad fitosanitaria (**INSAI**).

---

## 🎬 Demo Visual de la Aplicación Web Offline (PWA)

Recorrido real por el sistema ejecutándose **100 % local** (panel en vivo, inicio de sesión por PIN, riego manual temporizado, parada de emergencia, ajustes NVS, bitácora CSV INSAI y simulación de fallo de sensor `FAIL_SAFE`):

<div align="center">
  <img src="docs/media/demo_pwa.gif" alt="Demostración animada de la PWA de riego predictivo TinyML" width="90%" />
</div>

> 🎥 **Video demo de respaldo (MP4 en alta resolución, ~42 s con subtítulos explicativos):**  
> Puedes verlo o descargarlo directamente desde [**`docs/media/demo_sistema_tinyml.mp4`**](docs/media/demo_sistema_tinyml.mp4) *(ideal para presentaciones o defensa sin depender de conexión en vivo).*

<details>
<summary>🖼️ Ver capturas individuales de cada pantalla (clic para desplegar)</summary>

| Panel Operativo en Vivo (TinyML) | Riego Manual Temporizado |
| :---: | :---: |
| ![Panel Operativo](docs/media/screenshots/03_panel_operativo.png) | ![Riego Manual](docs/media/screenshots/04_riego_manual.png) |

| Parada de Emergencia | Cultivo, Plantillas y Calibración NVS |
| :---: | :---: |
| ![Parada de Emergencia](docs/media/screenshots/05_parada_emergencia.png) | ![Cultivo y Ajustes](docs/media/screenshots/06_cultivo_ajustes.png) |

| Bitácora INSAI y Exportación CSV | Gestión de Modelo IA y Reentrenamiento PC |
| :---: | :---: |
| ![Bitácora INSAI](docs/media/screenshots/07_historial_insai.png) | ![Modelo IA y Reentrenamiento](docs/media/screenshots/09_modelo_ia_reentrenar.png) |

| Laboratorio de Fallos (`FAIL_SAFE`) y Ahorro | |
| :---: | :---: |
| ![Laboratorio Fail-Safe](docs/media/screenshots/08_pruebas_failsafe.png) | |

</details>

---

## 🎯 ¿Por qué se hace?

El riego convencional en invernaderos urbanos y periurbanos presenta cuatro problemas reales que este sistema resuelve de raíz:

| Problema tradicional | Solución en este proyecto |
| :--- | :--- |
| **Desperdicio de agua por temporizadores fijos:** riega aunque esté nublado o la tierra siga húmeda, causando encharcamiento y pudrición radicular. | **Riego predictivo TinyML:** ahorra **32.4 % de agua** y elimina el 100 % de los episodios de sobre-riego (`0` pasos sobre 76 % de humedad). |
| **Estrés hídrico con controles reactivos simples:** esperar a que el suelo baje de un umbral hace que la planta sufra mientras el agua infiltra. | **Anticipación a +60 min:** aplica micro-pulsos preventivos y mantiene el cilantro en su rango óptimo (55–75 %) el **80.52 % del tiempo**, con **0 eventos de estrés (< 42 %)**. |
| **Dependencia de internet y servicios pagos en la nube:** si se cae el Wi-Fi o la conexión externa, muchos sistemas IoT dejan de funcionar. | **100 % Local (*Edge AI / Offline-First*):** la inteligencia artificial vive en el ESP32. No requiere internet, ni suscripciones, ni servidores externos (Software Libre — Decreto N.° 3.390). |
| **Cortes eléctricos y fallos de sensores:** un sensor desconectado o un apagón puede dejar una válvula abierta e inundar el cultivo. | **Resiliencia industrial:** electroválvula normalmente cerrada (NC), reloj RTC con batería (DS3231), memoria no volátil (NVS), *watchdog* de 3 min y estado automático `FAIL_SAFE` ante fallos de sensor. |

---

## ⚙️ ¿Cómo funciona?

El sistema combina **ciencia de datos (Python)** para entrenar el cerebro de IA con **electrónica embebida (ESP32 / C++17)** para ejecutarlo en el campo:

```mermaid
flowchart LR
    subgraph CAMPO["1. Sensores en el Invernadero"]
        S1["Humedad de Suelo<br/>(Sensor Capacitivo)"]
        S2["Temp. y Humedad Aire<br/>(DHT22 / BME280)"]
        S3["Hora Exacta<br/>(RTC DS3231 + Pila)"]
    end

    subgraph ESP32["2. Cerebro Local (ESP32 - Sin Internet)"]
        F["Filtro Mediana<br/>+ Kalman 1D"]
        AI["Modelo TinyML INT8<br/>Conv1D (9.15 KB Flash)<br/>Predice +60 min en ~1.89 ms"]
        FSM["Máquina de Estados (FSM)<br/>Reglas + Watchdog + Fail-Safe"]
        MEM["Memoria NVS + Bitácora CSV"]
        WIFI["Wi-Fi Local (Access Point)<br/>Invernadero_Caracas_TinyML"]
    end

    subgraph RIEGO["3. Control Hidráulico"]
        REL["Módulo Relé"] --> VAL["Electroválvula 12V (NC)<br/>Línea de Micro-Goteo"]
    end

    subgraph APP["4. Usuario (Celular / PC)"]
        PWA["Aplicación Web Offline (PWA)<br/>Monitoreo, Control y CSV INSAI"]
    end

    S1 & S2 & S3 --> F --> AI --> FSM
    FSM <--> MEM
    FSM --> REL
    WIFI <--> FSM
    PWA <-->|"HTTP / JSON en LAN"| WIFI
```

### El ciclo paso a paso cada 15 minutos
1. **Lectura y filtrado:** El ESP32 lee los sensores y elimina picos eléctricos o valores imposibles.
2. **Ventana temporal (`4 × 7`):** Guarda las últimas 4 mediciones (1 hora completa) junto con la hora del día (codificada con seno/coseno para entender el ciclo solar) y la tendencia de secado.
3. **Inferencia TinyML INT8:** Normaliza los datos (Z-Score) y ejecuta la red neuronal `Conv1D` en enteros de 8 bits.
4. **Decisión segura (FSM):** Antes de abrir la electroválvula, la Máquina de Estados verifica que no haya parada de emergencia, que los sensores estén sanos, que se haya cumplido el tiempo de enfriamiento (*cooldown* de 30 min) y que el pulso no exceda el límite de seguridad (*watchdog*).
5. **Registro:** Cada riego, fallo o recuperación eléctrica queda guardado con fecha y hora exacta.

---

## 🧠 Elección del Modelo TinyML

Para no elegir una red neuronal "a ciegas", el pipeline ([ml_pipeline/03_train_model.py](ml_pipeline/03_train_model.py)) diseña y entrena desde cero **3 arquitecturas multitarea** (regresión + clasificación simultánea) sobre un dataset físico-agronómico de **90 días (8.640 registros)** del clima de Caracas:

| Arquitectura | Parámetros | RMSE (+60 min) | R² | Accuracy (3 clases) | F1-Macro | Despliegue TFLM INT8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `TinyML_MLP` | 1.672 | **1.0502 %** | **0.9784** | 92.37 % | 0.8962 | Compatible |
| **`TinyML_Conv1D`** 🏆 | **1.364** | 1.0727 % | 0.9775 | **94.76 %** | **0.9302** | **Ganador (Nativo ESP32)** |
| `TinyML_LSTM` | 1.876 | 1.1196 % | 0.9755 | 96.45 % | 0.9584 | Solo referencia académica |

### ¿Por qué ganó `TinyML_Conv1D`?
- **Es la más liviana** (`1.364` parámetros) y captura muy bien la velocidad de secado del sustrato en la ventana de 1 hora.
- **Supera ampliamente al MLP** en la decisión de riego (+2.39 % en *accuracy* y +0.034 en *F1-Macro*).
- **A diferencia de la LSTM**, usa únicamente operadores 100 % nativos en **TensorFlow Lite Micro INT8**, evitando sobrecarga de memoria y errores de cuantización en el ESP32.

### Presupuesto de Hardware tras Cuantizar a INT8
| Métrica | Float32 | Cuantizado INT8 | Límite de Tesis | Estado |
| :--- | :---: | :---: | :---: | :---: |
| **Tamaño en Flash** | 11.15 KB | **9.15 KB** | < 40 KB | ✅ Cumple |
| **RAM (Tensor Arena)** | — | **12.0 KB** | < 16 KB | ✅ Cumple |
| **Accuracy (3 clases)** | 94.76 % | **94.45 %** | Caída < 2 % (**0.31 %**) | ✅ Cumple |
| **RMSE / R² (+60 min)** | 1.07 % / 0.9775 | **1.10 % / 0.9764** | Alta fidelidad física | ✅ Cumple |
| **Latencia en ESP32** | — | **~1.89 ms** | < 50 ms (Tiempo real) | ✅ Cumple |

---

## 📊 Resultados Verificados

En una simulación continua de **30 días en Caracas**, el controlador predictivo TinyML se comparó contra un temporizador fijo tradicional y contra un control reactivo por umbral:

| Estrategia de Riego | Consumo Total (L/m²) | Promedio Diario (L/m²) | Estrés Hídrico (< 42 %) | Tiempo en Zona Óptima (55–75 %) | Sobre-riego (> 76 %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Temporizador Fijo** | 750.0 | 25.0 | 0 | 84.24 % | 273 pasos |
| **Reactivo por Umbral** | 495.0 | 16.5 | 0 | 54.31 % | 0 pasos |
| **Predictivo TinyML (INT8)** | **507.0** | **16.9** | **0** | **80.52 %** | **0 pasos** |

> 💡 **Resumen:** **32.4 % menos agua** que el temporizador fijo, **0 episodios de sobre-riego**, **0 horas de estrés hídrico** y **+26.2 % más tiempo en zona óptima** frente al riego reactivo simple.

<details>
<summary>📈 Ver gráficas generadas por el pipeline (clic para desplegar)</summary>

| Curvas de Entrenamiento | Humedad Real vs. Predicha (+60 min) |
| :---: | :---: |
| ![Curvas de entrenamiento](docs/metrics/01_training_loss_curves.png) | ![Humedad real vs predicha](docs/metrics/02_moisture_actual_vs_predicted.png) |

| Matriz de Confusión (INT8) | Comparativa de Ahorro Hídrico (30 días) |
| :---: | :---: |
| ![Matriz de confusión INT8](docs/metrics/03_confusion_matrix_int8.png) | ![Ahorro hídrico](docs/metrics/04_water_savings_comparison.png) |

</details>

---

## 🔄 Reentrenamiento de IA en PC y Actualización Wi-Fi

Un microcontrolador **ESP32** está optimizado para **inferencia** (~1.9 ms y 12 KB RAM), pero por sus límites físicos de SRAM y CPU no ejecuta *backpropagation* (entrenamiento completo). Por ello, este proyecto implementa el flujo estándar de la industria **TinyML**: *el ESP32 recolecta datos reales 24/7, la PC del Agrónomo reentrena en ~20 s y envía el modelo actualizado por Wi-Fi local sin recompilar código C++*.

```mermaid
flowchart LR
    ESP["1. ESP32 en Invernadero<br/>Graba /telemetry.csv en LittleFS"] -->|"Descarga CSV<br/>(Wi-Fi Local)"| PC["2. PC del Agrónomo (PWA)<br/>Pestaña 🧠 Modelo IA"]
    PC -->|"retrain_pipeline.py<br/>02 → 03 → 04 (~20 s)"| VAL["3. Compuertas de Calidad<br/>Flash < 40 KB · Caída INT8 < 2.5 %<br/>Respaldo automático"]
    VAL -->|"POST /api/model/upload<br/>(Wi-Fi Local, sin cables)"| ESP2["4. ESP32 Recarga en Caliente<br/>/model.tflite + /scaler.json"]
```

### ¿Cómo lo usa el Agrónomo en 3 pasos?
1. **Descargar datos reales:** En la pestaña **🧠 Modelo IA**, pulsa **`⬇️ Descargar Datos de Sensores (CSV)`** (`GET /api/telemetry/export.csv`).
2. **Reentrenar en PC con respaldo seguro:** Sube el CSV (mínimo 240 lecturas de 15 min) y pulsa **`🧠 Iniciar Reentrenamiento TinyML INT8`**. El sistema limpia el ruido con [agronomy_physics.py](ml_pipeline/agronomy_physics.py), entrena `TinyML_Conv1D`, cuantiza a INT8, verifica las compuertas de calidad y respalda el modelo previo en `data/processed/backup/`.
3. **Enviar al ESP32 por Wi-Fi local:** Conectado al Wi-Fi `Invernadero_Caracas_TinyML`, pulsa **`📡 Enviar al ESP32`** (`192.168.4.1`). El ESP32 guarda `/model.tflite` y `/scaler.json` en LittleFS y recarga el motor TinyML al instante (si algo fallara, vuelve automáticamente al modelo de fábrica en `model_data.h`).

<div align="center">
  <img src="docs/media/screenshots/09_modelo_ia_reentrenar.png" alt="Pestaña Modelo IA y Reentrenamiento en PC" width="90%" />
</div>

---

## 🏭 Paso a Producción (Invernadero Real: Web PC y Móvil)

En la fase de **producción**, el ESP32 trabaja **100 % autónomo sin PC ni internet** y sirve la propia aplicación web (PWA) directamente desde su memoria **LittleFS**. Cuando la PWA detecta `device_mode = "esp32_production"`, **oculta automáticamente** el emulador (`⏩ +15 min`, `▶️ Auto` y la pestaña `🧪 Pruebas y Ahorro`) y muestra una interfaz limpia de campo.

### Así se ve la aplicación en Producción

#### 💻 Vista Web en PC / Laptop (conectada al Wi-Fi del ESP32)
| Panel Operativo en Producción (`Hora RTC`) | Pestaña Modelo IA en Producción (Descarga CSV) |
| :---: | :---: |
| ![Producción PC Panel](docs/media/screenshots/prod_pc_panel.png) | ![Producción PC Modelo IA](docs/media/screenshots/prod_pc_modelo_ia.png) |

#### 📱 Vista Móvil en Teléfono del Operador (Responsiva / PWA Offline)
| Monitoreo en Vivo desde el Celular | Controles de Riego, Emergencia y Gráfica |
| :---: | :---: |
| <img src="docs/media/screenshots/prod_movil_panel.png" alt="Producción Móvil Panel" width="320" /> | <img src="docs/media/screenshots/prod_movil_control.png" alt="Producción Móvil Control" width="320" /> |

### Checklist paso a paso para pasar a Producción
1. **Desactivar modo simulación en el firmware:**
   En `firmware_esp32/include/config.h` y `firmware_esp32/platformio.ini`, cambia `SIMULATION_MODE` a `0` y personaliza `WIFI_AP_PASS`, `LOCAL_OPERATOR_PIN` y `LOCAL_ADMIN_PIN`.
2. **Preparar la PWA dentro de LittleFS del ESP32:**
   Copia `user_app/frontend/index.html` a `firmware_esp32/data/index.html` y el resto de estáticos (`app.js`, `styles.css`, `manifest.json`, `sw.js`) a `firmware_esp32/data/static/`, luego súbelos a la Flash del ESP32:
   ```bash
   cd firmware_esp32
   pio run --target uploadfs
   ```
3. **Compilar y cargar el firmware C++17:**
   ```bash
   pio run --target upload
   ```
4. **Conectar y calibrar en campo:**
   Conecta tu celular o laptop al Wi-Fi `Invernadero_Caracas_TinyML`, abre **`http://192.168.4.1`**, inicia sesión como **Agrónomo**, calibra `adc_dry` (seco) y `adc_wet` (saturado) en **⚙️ Cultivo y Ajustes** y guarda en NVS. ¡El sistema queda operando 24/7 sin internet ni PC!

---

## 🚀 Cómo aplicarlo en un invernadero o huerto real

Puedes usar este proyecto de **dos maneras**: probarlo completo en tu computadora **sin comprar nada** (modo simulación) o montarlo físicamente en un invernadero real.

---

### Opción A: Probarlo ahora mismo en tu PC (sin hardware)

**Requisitos:** Python 3.10 o superior.

1. **Clona el repositorio e instala dependencias:**
   ```bash
   git clone https://github.com/andrucabezas2/riego-predictivo-tinyml-caracas.git
   cd riego-predictivo-tinyml-caracas
   pip install -r requirements.txt
   ```

2. **(Opcional) Regenerar datos, entrenar, cuantizar y evaluar todo desde cero:**
   *(El repositorio ya incluye el modelo entrenado y cuantizado, pero puedes reproducirlo paso a paso)*
   ```bash
   python ml_pipeline/01_data_generator.py
   python ml_pipeline/02_eda_preprocess.py
   python ml_pipeline/03_train_model.py
   python ml_pipeline/04_quantize_tflm.py
   python ml_pipeline/05_evaluate_metrics.py
   ```

3. **Levanta la aplicación web local con el emulador del ESP32:**
   ```bash
   uvicorn user_app.backend.app:app --host 0.0.0.0 --port 8000
   ```
   Abre en tu navegador: **`http://localhost:8000`** (o `http://<IP-DE-TU-PC>:8000` desde un teléfono en la misma red Wi-Fi).

---

### Opción B: Instalarlo físicamente en un invernadero real

#### 1. Lista de materiales (Hardware de bajo costo)
- 1 × Microcontrolador **ESP32 DevKit v1**
- 1 × **Sensor capacitivo de humedad de suelo** (v1.2 / v2.0, resistente a corrosión)
- 1 × Sensor ambiental **DHT22** (o BME280)
- 1 × Módulo de reloj en tiempo real **DS3231 RTC** con batería CR2032
- 1 × **Módulo relé optoacoplado** (1 canal)
- 1 × **Electroválvula solenoide 12V Normalmente Cerrada (NC)** (o mini bomba de riego) + fuente de 12V y línea de micro-goteo

#### 2. Esquema visual de cableado y mapa de conexiones

<div align="center">
  <img src="docs/media/esquema_cableado_esp32.svg" alt="Esquema de cableado del ESP32 con sensores y electroválvula" width="95%" />
</div>

*Pines verificados según [`firmware_esp32/include/config.h`](firmware_esp32/include/config.h):*

| Componente | Pin del ESP32 | Notas |
| :--- | :---: | :--- |
| Sensor Capacitivo Humedad Suelo | **GPIO 34** (`ADC1_CH6`) | Entrada analógica 12-bit (`0..4095`) |
| Sensor Ambiental DHT22 | **GPIO 4** | Datos digitales |
| Reloj RTC DS3231 (SDA / SCL) | **GPIO 21 / GPIO 22** | Bus I2C |
| Módulo Relé (Electroválvula) | **GPIO 26** | Activo en `HIGH` (`RELAY_ACTIVE_HIGH = true`) |
| LED de Diagnóstico | **GPIO 2** | LED integrado en la placa |

#### 3. Compilar y cargar el firmware al ESP32
1. Instala [PlatformIO](https://platformio.org/) (en VS Code o CLI).
2. Abre `firmware_esp32/include/config.h` y cambia el modo de simulación a hardware real:
   ```cpp
   #define SIMULATION_MODE 0   // 0 = Hardware Real | 1 = Simulación por Serial
   ```
   *(Asegúrate también de actualizar `-DSIMULATION_MODE=0` en `firmware_esp32/platformio.ini`.)*
3. Compila y sube el código por USB:
   ```bash
   cd firmware_esp32
   pio run --target upload
   ```

#### 4. Calibración rápida del sensor en campo (3 minutos)
Cada sustrato y sensor tiene pequeñas variaciones eléctricas, así que calibra una sola vez desde la PWA:
1. Sostén el sensor **seco al aire** y anota el valor `raw_soil_adc` → guárdalo como `adc_dry` (por defecto `3150`).
2. Sumerge la zona activa del sensor en **sustrato saturado de agua** y anota el valor → guárdalo como `adc_wet` (por defecto `1280`).
3. Presiona **Guardar** en la pestaña **Cultivo y Parámetros**: los valores se almacenan en la memoria no volátil (**NVS**) del ESP32 y sobreviven a cortes eléctricos.

#### 5. ¿Cómo adaptarlo a otro cultivo o a otra ciudad?
- **Ajuste rápido (sin reentrenar):** Desde la interfaz web (rol *Agrónomo*) puedes modificar los umbrales de humedad óptima (`soil_opt_min`, `soil_opt_max`), el punto crítico, la histéresis, el caudal de goteros (`L/min`) y el *watchdog* máximo.
- **Adaptación completa (reentrenamiento):** Edita los parámetros climáticos y agronómicos en `ml_pipeline/01_data_generator.py` (o reemplaza `data/raw/caracas_cilantro_raw.csv` con datos reales de tu zona) y vuelve a ejecutar los scripts `02` → `05`. Los archivos `scaler_params.h` y `model_data.h` del ESP32 se regeneran automáticamente.

---

## 📱 Aplicación Web Local (PWA) y Seguridad

Cuando el ESP32 está en campo, crea su propia red Wi-Fi local (sin internet):
- **SSID:** `Invernadero_Caracas_TinyML`
- **Clave por defecto:** `Cilantro2025!` *(cámbiala en `firmware_esp32/include/config.h` antes de desplegar en producción)*

### Roles locales integrados
| Rol | Usuario | PIN por defecto | Capacidades |
| :--- | :---: | :---: | :--- |
| **Operador de Campo** | `operador` | `1234` | Ver telemetría en vivo y predicción +60 min, activar riego manual temporizado, accionar/liberar **Parada de Emergencia**, consultar y descargar bitácora **CSV (INSAI)**. |
| **Agrónomo / Admin** | `agronomo` | `2025` | Todo lo del Operador + cambiar modo (`AUTO_TINYML` / `MANUAL` / `MAINTENANCE`), editar umbrales/calibración ADC (NVS) y usar el **Laboratorio de Simulación de Fallos**. |

---

## 📂 Estructura del Proyecto

```text
riego-predictivo-tinyml-caracas/
├── ml_pipeline/              # Pipeline de IA (Python): física agronómica, entrenamiento, INT8 y reentrenamiento
│   ├── agronomy_physics.py   # Módulo único de física climática, hidráulica, reglas y filtro causal
│   ├── 01_data_generator.py
│   ├── 02_eda_preprocess.py
│   ├── 03_train_model.py
│   ├── 04_quantize_tflm.py
│   ├── 05_evaluate_metrics.py
│   └── retrain_pipeline.py   # Orquestador seguro de reentrenamiento con compuertas y respaldo
├── data/                     # Datasets crudos, procesados, modelos (.keras / .tflite) y reportes JSON
│   ├── raw/
│   └── processed/
├── firmware_esp32/           # Proyecto PlatformIO (C++17) para el microcontrolador ESP32
│   ├── platformio.ini
│   ├── include/              # Pines, tipos, scaler_params.h y model_data.h (autogenerados)
│   └── src/                  # FSM (main.cpp), sensores, motor TFLM, actuadores, RTC/NVS y API local
├── user_app/                 # Aplicación Web Offline-First (PWA) + Emulador de ESP32
│   ├── backend/              # Servidor FastAPI, emulador TinyML INT8, config NVS y SQLite
│   └── frontend/             # Interfaz responsiva HTML/CSS/JS + Service Worker offline
├── docs/                     # Documentación de arquitectura, manual técnico, gráficas y multimedia
│   ├── ARQUITECTURA_SISTEMA.md
│   ├── MANUAL_TECNICO.md
│   ├── metrics/              # Gráficas 300 DPI y resumen JSON de métricas
│   └── media/                # Esquema de cableado SVG, GIF demo, video MP4 y capturas PWA
├── tests/                    # Suite de pruebas automatizadas (pytest)
│   └── test_pipeline.py
└── requirements.txt          # Dependencias Python
```

---

## ✅ Pruebas Automatizadas

El proyecto incluye una suite de pruebas unitarias y de integración que valida la integridad de los datos, los límites de memoria y precisión del modelo INT8, las cabeceras C++ del ESP32 y los endpoints/roles/seguridad de la API:

```bash
pytest tests/test_pipeline.py -v
```

---

## 📚 Documentación Adicional

- **[Arquitectura del Sistema](docs/ARQUITECTURA_SISTEMA.md):** diagramas de hardware, flujo TinyML, máquina de estados (FSM) y casos de uso.
- **[Manual Técnico y Guía de Operación](docs/MANUAL_TECNICO.md):** guía detallada de instalación, calibración y operación diaria.

---

<div align="center">
  <sub>Trabajo Especial de Grado · Sistema Predictivo de Riego Automatizado con Tecnología TinyML para un Invernadero Piloto en Caracas (<i>Coriandrum sativum</i>) · Enfoque 100 % Local y Software Libre (Decreto N.° 3.390).</sub>
</div>
