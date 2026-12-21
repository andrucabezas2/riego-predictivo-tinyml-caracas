<div align="center">

# 🌱 Sistema Predictivo de Riego Automatizado con TinyML (ESP32)

### *Edge AI 100 % Local y Offline-First para un Invernadero Piloto de Cilantro en Caracas*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite Micro](https://img.shields.io/badge/TinyML-TFLite%20Micro%20INT8-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite/microcontrollers)
[![ESP32](https://img.shields.io/badge/Hardware-ESP32%20(C%2B%2B17)-E7352C?style=for-the-badge&logo=espressif&logoColor=white)](https://www.espressif.com/)
[![FastAPI](https://img.shields.io/badge/API%20Local-FastAPI%20%2B%20PWA%20ES6-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Offline First](https://img.shields.io/badge/Arquitectura-100%25%20Offline-2E7D32?style=for-the-badge)](#por-qué-se-hace)

**Predice la humedad del suelo a +60 minutos directamente dentro de un microcontrolador ESP32 (`7.05 KB` Flash, `~1.42 ms`), sin internet ni nube, logrando un 31.2 % de ahorro de agua y cero estrés hídrico.**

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
2. [Demo Visual de la Aplicación Web Offline (PWA)](#-demo-visual-de-la-aplicación-web-offline-pwa)
3. [¿Por qué se hace?](#-por-qué-se-hace)
4. [¿Cómo funciona?](#%EF%B8%8F-cómo-funciona)
5. [Elección del Modelo TinyML](#-elección-del-modelo-tinyml)
6. [Resultados Verificados](#-resultados-verificados)
7. [Reentrenamiento de IA en PC y Actualización Wi-Fi](#-reentrenamiento-de-ia-en-pc-y-actualización-wi-fi)
8. [Paso a Producción (Invernadero Real: Web PC y Móvil)](#-paso-a-producción-invernadero-real-web-pc-y-móvil)
9. [Cómo aplicarlo en un invernadero o huerto real](#-cómo-aplicarlo-en-un-invernadero-o-huerto-real)
10. [Aplicación Web Local (PWA) y Seguridad](#-aplicación-web-local-pwa-y-seguridad)
11. [Estructura del Proyecto](#-estructura-del-proyecto)
12. [Pruebas Automatizadas](#-pruebas-automatizadas)

---

## 🌿 ¿Qué hace este proyecto?

Este proyecto es un **sistema completo de riego inteligente** diseñado para el cultivo de **cilantro (*Coriandrum sativum*)** en un invernadero piloto en **Caracas, Venezuela** (y adaptable a otros cultivos como lechuga o albahaca desde la memoria NVS).

A diferencia de un riego tradicional que solo enciende el agua a horas fijas o espera a que la tierra ya esté seca, este sistema:

1. **Mide** constantemente la humedad del suelo, la temperatura y la humedad del aire.
2. **Limpia el ruido de forma 100 % causal** (filtro Hampel de mediana móvil + Filtro de Kalman 1D sin sesgo temporal) para eliminar picos eléctricos sin retrasar pulsos reales de riego.
3. **Predice el futuro (+60 minutos)** usando una red neuronal ultracompacta (**`TinyML_MLP` INT8 de `7.05 KB`**) que corre **dentro del propio microcontrolador ESP32** en **`~1.42 ms`**.
4. **Calcula la dosis hidráulica exacta y decide automáticamente** entre 3 niveles, combinando la predicción de la IA con reglas agronómicas ([agronomy_physics.py](ml_pipeline/agronomy_physics.py)):
   - `Clase 0` — **No regar** (o activar *pausa nocturna antifúngica* / *histéresis* / *cooldown* de infiltración).
   - `Clase 1` — **Riego preventivo corto** (calcula dinámicamente los segundos y litros exactos según área de cama, profundidad de raíz y caudal de goteros antes de caer del rango ideal).
   - `Clase 2` — **Riego profundo** (reposición inmediata cuando se proyecta cercanía al umbral crítico).
5. **Se controla desde celular o PC sin internet**, con una **PWA modular estilo AgroLab Precision** (barra lateral oscura en escritorio, barra inferior nativa en móvil, medidor circular en vivo, **Modo Claro y Modo Oscuro en 1 clic**, gráficas Retina/HiDPI y exportación CSV sanitizada para **INSAI**).

---

## 🎬 Demo Visual de la Aplicación Web Offline (PWA)

Recorrido real por el sistema ejecutándose **100 % local** (panel en vivo, acceso cifrado PBKDF2, riego manual con cuenta regresiva, parada de emergencia, ajustes NVS con validación instantánea, bitácora INSAI, gestión/reentrenamiento del modelo IA y simulación de fallo `FAIL_SAFE`):

<div align="center">
  <img src="docs/media/demo_pwa.gif" alt="Demostración animada de la PWA de riego predictivo TinyML" width="90%" />
</div>

> 🎥 **Video demo de respaldo (MP4 en alta resolución con subtítulos explicativos):**  
> Puedes verlo o descargarlo directamente desde [**`docs/media/demo_sistema_tinyml.mp4`**](docs/media/demo_sistema_tinyml.mp4) *(ideal para presentaciones o defensa sin depender de conexión en vivo).*

<details>
<summary>🖼️ Ver capturas individuales de cada pantalla (clic para desplegar)</summary>

| Panel AgroLab Claro (Sidebar + Anillo Circular) | Modo Oscuro Esmeralda OLED (1 Clic) |
| :---: | :---: |
| ![Panel Operativo](docs/media/screenshots/03_panel_operativo.png) | ![Modo Oscuro](docs/media/screenshots/10_modo_oscuro.png) |

| Riego Manual Temporizado | Parada de Emergencia |
| :---: | :---: |
| ![Riego Manual](docs/media/screenshots/04_riego_manual.png) | ![Parada de Emergencia](docs/media/screenshots/05_parada_emergencia.png) |

| Cultivo, Plantillas y Calibración NVS | Bitácora INSAI y Exportación CSV |
| :---: | :---: |
| ![Cultivo y Ajustes](docs/media/screenshots/06_cultivo_ajustes.png) | ![Bitácora INSAI](docs/media/screenshots/07_historial_insai.png) |

| Gestión de Modelo IA y Reentrenamiento PC | Laboratorio de Fallos (`FAIL_SAFE`) y Ahorro |
| :---: | :---: |
| ![Modelo IA y Reentrenamiento](docs/media/screenshots/09_modelo_ia_reentrenar.png) | ![Laboratorio Fail-Safe](docs/media/screenshots/08_pruebas_failsafe.png) |

</details>

---

## 🎯 ¿Por qué se hace?

El riego convencional en invernaderos urbanos y periurbanos presenta cuatro problemas reales que este sistema resuelve de raíz:

| Problema tradicional | Solución en este proyecto |
| :--- | :--- |
| **Desperdicio de agua por temporizadores fijos:** riega aunque esté nublado o la tierra siga húmeda, causando encharcamiento y hongos (*Pythium* / *Fusarium*). | **Riego predictivo TinyML:** ahorra **31.2 % de agua** (`516` vs. `750 L/m²`) y elimina el 100 % de los episodios de sobre-riego (`0` pasos > 76 % frente a `273` del temporizador). |
| **Estrés hídrico con controles reactivos simples:** esperar a que el suelo baje de un umbral hace que la planta pase casi la mitad del tiempo fuera de su zona ideal (`54.31 %`). | **Anticipación a +60 min:** aplica micro-pulsos preventivos y mantiene el cilantro en su rango óptimo (55–75 %) el **80.14 % del tiempo**, con **0 eventos de estrés (< 42 %)**. |
| **Dependencia de internet y servicios pagos en la nube:** si se cae la conexión externa, muchos sistemas IoT quedan inutilizados. | **100 % Local (*Edge AI / Offline-First*):** la IA vive en el ESP32. No requiere internet, ni suscripciones, ni servidores externos (Software Libre — Decreto N.° 3.390). |
| **Cortes eléctricos y fallos de sensores:** un sensor desconectado o un apagón puede dejar una válvula abierta e inundar el cultivo. | **Resiliencia industrial:** electroválvula normalmente cerrada (NC), reloj RTC con batería (DS3231), memoria NVS, *watchdog* hardware/software y estado `FAIL_SAFE` automático. |

---

## ⚙️ ¿Cómo funciona?

El sistema combina **ciencia de datos (Python)** para entrenar el cerebro de IA con **electrónica embebida (ESP32 / C++17)** para ejecutarlo de forma autónoma en el campo:

```mermaid
flowchart LR
    subgraph CAMPO["1. Sensores en el Invernadero"]
        S1["Humedad de Suelo<br/>(Sensor Capacitivo)"]
        S2["Temp. y Humedad Aire<br/>(DHT22 / BME280)"]
        S3["Hora Exacta<br/>(RTC DS3231 + Pila)"]
    end

    subgraph ESP32["2. Cerebro Local (ESP32 - Sin Internet)"]
        F["Filtro Hampel Causal<br/>+ Kalman 1D"]
        AI["Modelo TinyML_MLP INT8<br/>(7.05 KB Flash / 12 KB RAM)<br/>Predice +60 min en ~1.42 ms"]
        FSM["Máquina de Estados (FSM)<br/>Dosis Dinámica + Antifúngico + Watchdog"]
        MEM["NVS + LittleFS<br/>(PWA + CSV + Modelo OTA)"]
        WIFI["Wi-Fi Local (Access Point)<br/>Invernadero_Caracas_TinyML"]
    end

    subgraph RIEGO["3. Control Hidráulico"]
        REL["Módulo Relé"] --> VAL["Electroválvula 12V (NC)<br/>Línea de Micro-Goteo"]
    end

    subgraph APP["4. Usuario (Celular / PC)"]
        PWA["PWA Modular Offline<br/>Monitoreo, Ajustes e INSAI"]
    end

    S1 & S2 & S3 --> F --> AI --> FSM
    FSM <--> MEM
    FSM --> REL
    WIFI <--> FSM
    PWA <-->|"HTTP / JSON Unificado en LAN"| WIFI
```

### El ciclo autónomo cada 15 minutos
1. **Lectura y filtrado causal:** El ESP32 lee los sensores y suprime picos eléctricos sin mirar muestras futuras ni retrasar escalones reales de riego.
2. **Ventana temporal (`4 × 7`):** Reúne la última hora (4 pasos × 7 variables: humedad de suelo, temperatura, HR, índice ET, minutos desde último riego y ciclo solar `sin/cos`).
3. **Inferencia TinyML INT8:** Normaliza con Z-Score y ejecuta `TinyML_MLP` en enteros de 8 bits en `~1.42 ms`.
4. **Política híbrida segura (IA + Física):** Combina la predicción a +60 min con los umbrales NVS del cultivo activo, verificando *cooldown* (30 min), histéresis, pausa nocturna antifúngica (`ET < 0.22`) y *watchdog* máximo antes de accionar el relé.
5. **Trazabilidad:** Guarda cada evento en `/audit_log.csv` (INSAI) y cada lectura en `/telemetry.csv` con rotación automática en LittleFS.

---

## 🧠 Elección del Modelo TinyML

En [ml_pipeline/03_train_model.py](ml_pipeline/03_train_model.py) se diseñan y entrenan desde cero **3 arquitecturas multitarea** (regresión +60 min y clasificación en 3 clases simultáneamente) sobre el dataset causal de **90 días (8.640 registros)** del microclima de Caracas ([data/processed/model_comparison.json](data/processed/model_comparison.json)):

| Arquitectura | Parámetros | RMSE (+60 min) | R² | Accuracy (3 clases) | F1-Macro | Despliegue TFLM INT8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TinyML_MLP`** 🏆 | 1.672 | **0.6282 %** | **0.9923** | **94.37 %** | **0.9200** | **Ganador (Nativo ESP32)** |
| `TinyML_Conv1D` | **1.364** | 0.6972 % | 0.9905 | 94.06 % | 0.9139 | Compatible |
| `TinyML_LSTM` | 1.876 | 0.8459 % | 0.9860 | 94.76 % | 0.9264 | Solo referencia académica |

### ¿Por qué ganó `TinyML_MLP`?
- **Supera a `Conv1D` en todas las métricas predictivas** tras el filtrado causal Hampel-Kalman: menor error RMSE (`0.63 %` vs. `0.70 %`), mayor ajuste físico (`R² = 0.9923`), mayor *Accuracy* (`94.37 %`) y mejor *F1-Macro* (`0.9200`).
- **Es más compacto y rápido en TensorFlow Lite Micro INT8:** Al utilizar únicamente operadores `Flatten` + `FullyConnected` sin sobrecarga de grafos convolucionales ni estados recurrentes (LSTM), el archivo cuantizado final pesa apenas **`7.05 KB`** y se ejecuta en **`~1.42 ms`** en el ESP32.

### Presupuesto de Hardware tras Cuantizar a INT8 ([quantization_report.json](data/processed/quantization_report.json))
| Métrica | Float32 (`TinyML_MLP`) | Cuantizado INT8 (TFLM) | Límite de Tesis | Estado |
| :--- | :---: | :---: | :---: | :---: |
| **Tamaño en Flash** | 10.08 KB | **7.05 KB** | < 40 KB | ✅ Cumple |
| **RAM (Tensor Arena)** | — | **12.0 KB** | < 16 KB | ✅ Cumple |
| **Accuracy (3 clases)** | 94.37 % | **94.29 %** | Caída < 2 % (**0.077 %**) | ✅ Cumple |
| **RMSE / R² (+60 min)** | 0.63 % / 0.9923 | **0.69 % / 0.9907** | Alta fidelidad física | ✅ Cumple |
| **Latencia en ESP32** | — | **~1.42 ms** | < 50 ms (Tiempo real) | ✅ Cumple |

---

## 📊 Resultados Verificados

En una simulación continua de **30 días en Caracas** ([docs/metrics/thesis_metrics_summary.json](docs/metrics/thesis_metrics_summary.json)), el controlador predictivo TinyML INT8 se comparó frente a un temporizador fijo tradicional y frente a un control reactivo por umbral:

| Estrategia de Riego | Consumo Total (L/m²) | Promedio Diario (L/m²) | Estrés Hídrico (< 42 %) | Tiempo en Zona Óptima (55–75 %) | Sobre-riego (> 76 %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Temporizador Fijo** | 750.0 | 25.0 | 0 | 84.24 % | 273 pasos |
| **Reactivo por Umbral** | 495.0 | 16.5 | 0 | 54.31 % | 0 pasos |
| **Predictivo TinyML (INT8)** | **516.0** | **17.2** | **0** | **80.14 %** | **0 pasos** |

> 💡 **Conclusión cuantitativa:** **31.2 % de ahorro de agua** frente al temporizador fijo (`234 L/m²` ahorrados al mes), **eliminación total de los 273 episodios de sobre-riego (> 76 %)**, **0 eventos de estrés hídrico** y **+25.83 puntos porcentuales más de tiempo en zona óptima** que el control reactivo por umbral (`80.14 %` vs. `54.31 %`).

<details>
<summary>📈 Ver gráficas 300 DPI generadas por el pipeline (clic para desplegar)</summary>

| Curvas de Entrenamiento | Humedad Real vs. Predicha (+60 min) |
| :---: | :---: |
| ![Curvas de entrenamiento](docs/metrics/01_training_loss_curves.png) | ![Humedad real vs predicha](docs/metrics/02_moisture_actual_vs_predicted.png) |

| Matriz de Confusión (INT8) | Comparativa de Ahorro Hídrico (30 días) |
| :---: | :---: |
| ![Matriz de confusión INT8](docs/metrics/03_confusion_matrix_int8.png) | ![Ahorro hídrico](docs/metrics/04_water_savings_comparison.png) |

</details>

---

## 🔄 Reentrenamiento de IA en PC y Actualización Wi-Fi

Un microcontrolador **ESP32** está optimizado para **inferencia en tiempo real** (`~1.42 ms` y `12 KB` RAM), mientras que el entrenamiento con *backpropagation* requiere mayor memoria y cómputo en punto flotante. Siguiendo el estándar industrial de **TinyML**, el ESP32 recolecta lecturas reales 24/7 y la PC del Agrónomo reentrena y envía el nuevo modelo por Wi-Fi local **sin recompilar código C++**:

```mermaid
flowchart LR
    ESP["1. ESP32 en Invernadero<br/>Graba /telemetry.csv (ISO-8601)"] -->|"Descarga CSV<br/>(Wi-Fi Local)"| PC["2. PC del Agrónomo (PWA)<br/>Pestaña 🧠 Modelo TinyML"]
    PC -->|"retrain_pipeline.py<br/>MLP vs Conv1D (~20 s)"| VAL["3. Campeón vs. Retador<br/>Replay sin fuga · F1-Macro<br/>Veto Clase 2 (2 %) · Respaldo"]
    VAL -->|"POST /api/model/upload<br/>(Wi-Fi Local, sin cables)"| ESP2["4. ESP32 Recarga en Caliente<br/>/scaler.json + /model.tflite"]
```

### Flujo de 3 clics para el Agrónomo
1. **Descargar datos reales:** En la pestaña **🧠 Modelo TinyML**, pulsa **`⬇️ Descargar Datos de Sensores (CSV)`** (`GET /api/telemetry/export.csv`). El pipeline acepta tanto ese CSV de 6 columnas como un CSV mínimo de 4 columnas (`timestamp, soil_moisture_pct, air_temp_c, air_humidity_pct`, en fecha ISO-8601 o segundos Unix) o el historial SQLite local (`local_db`), ordenando fechas automáticamente, filtrando cortes eléctricos y rechazando archivos con sensores dañados (`> 20 %` fuera de rango).
2. **Reentrenar en PC con validación Campeón vs. Retador:** Sube el CSV (`≥ 240` lecturas de 15 min para pruebas en vivo; `≥ 672` lecturas = 7 días recomendado en producción) y pulsa **`🧠 Iniciar Reentrenamiento INT8`**. [retrain_pipeline.py](ml_pipeline/retrain_pipeline.py) evalúa `TinyML_MLP` vs. `TinyML_Conv1D`, cuantiza a INT8 y aplica **3 salvaguardas MLOps de invernadero** antes de reemplazar al modelo activo (además de guardar respaldo atómico completo con botón **`↩️ Restaurar Anterior`**):
   - **Mínimo configurable + margen estadístico:** `MIN_NEW_ROWS_DEMO = 240` no bloquea demostraciones cortas en vivo, pero exige un margen positivo (`+0.012`) cuando el lote nuevo tiene `< 672` lecturas y garantiza `≥ 100` ventanas de examen final.
   - **F1-Macro + Regla de Veto por Recall de Riego Profundo (Clase 2):** Prioriza `F1-Macro` sobre `Accuracy` frente a clases desbalanceadas y **rechaza automáticamente** cualquier Retador cuyo Recall en *Riego Profundo* caiga más de **2 %** respecto al Campeón, evitando falsos negativos que dejen secar el cultivo.
   - **Replay Buffer Climático sin fuga de datos:** Separa primero cronológicamente `train / val / test` (con brecha temporal de 2 h) tanto en los datos nuevos como en el banco histórico multi-clima (excluyendo timestamps solapados) y luego une cada partición por separado (`train_hist + train_new`, `val_hist + val_new`, `test_hist + test_new`), evitando el olvido catastrófico estacional con cero *data leakage*.
3. **Actualizar el ESP32 sin cables:** Conectado al Wi-Fi `Invernadero_Caracas_TinyML`, pulsa **`📡 Enviar al ESP32`** (`192.168.4.1`). El ESP32 recibe `/scaler.json` y `/model.tflite` en LittleFS, valida la integridad del binario (si fuera inválido conserva `model_data.h` de fábrica y responde `HTTP 422`) y lo activa en caliente.

<div align="center">
  <img src="docs/media/screenshots/09_modelo_ia_reentrenar.png" alt="Pestaña Modelo IA y Reentrenamiento en PC" width="90%" />
</div>

---

## 🏭 Paso a Producción (Invernadero Real: Web PC y Móvil)

En **producción**, el ESP32 opera **100 % autónomo sin ninguna PC encendida ni internet**, sirviendo la PWA directamente desde su memoria **LittleFS** con un contrato JSON unificado (`GET /api/status?include_history=1`). Al detectar `device_mode = "esp32_production"`, la interfaz **oculta automáticamente** todos los controles del simulador y adapta el diseño a escritorio o móvil:

### 💻 Vista Web en PC / Laptop (conectada al Wi-Fi del ESP32)
| Panel Operativo en Producción (`RTC`) | Pestaña Modelo IA en Producción (Descarga CSV) |
| :---: | :---: |
| ![Producción PC Panel](docs/media/screenshots/prod_pc_panel.png) | ![Producción PC Modelo IA](docs/media/screenshots/prod_pc_modelo_ia.png) |

### 📱 Vista Móvil Nativa en Teléfono del Operador (Modo Claro y Modo Oscuro)
| Monitoreo en Vivo con Anillo Circular (Claro) | Bitácora INSAI en Tarjetas (Modo Oscuro) |
| :---: | :---: |
| <img src="docs/media/screenshots/prod_movil_panel.png" alt="Producción Móvil Panel" width="320" /> | <img src="docs/media/screenshots/prod_movil_control.png" alt="Producción Móvil Control" width="320" /> |

### Checklist paso a paso para pasar a Producción
1. **Configurar credenciales y modo real en el firmware:**
   En `firmware_esp32/include/config.h` y `firmware_esp32/platformio.ini`, establece `SIMULATION_MODE = 0` y personaliza `WIFI_AP_PASS`, `LOCAL_OPERATOR_PIN` y `LOCAL_ADMIN_PIN`.
2. **Cargar la PWA en la memoria LittleFS del ESP32:**
   Copia `user_app/frontend/index.html` a `firmware_esp32/data/index.html` y el resto de archivos (`styles.css`, `app.js`, `manifest.json`, `sw.js` y la carpeta `js/`) dentro de `firmware_esp32/data/static/`, luego ejecuta:
   ```bash
   cd firmware_esp32
   pio run --target uploadfs
   ```
3. **Compilar y flashear el firmware C++17:**
   ```bash
   pio run --target upload
   ```
4. **Calibrar en campo (3 minutos):**
   Conéctate desde el celular o laptop al Wi-Fi `Invernadero_Caracas_TinyML`, entra a **`http://192.168.4.1`**, inicia sesión como **Agrónomo**, registra `adc_dry` (sensor al aire seco) y `adc_wet` (sustrato saturado) en **⚙️ Cultivo y Ajustes** y guarda en NVS.

---

## 🚀 Cómo aplicarlo en un invernadero o huerto real

### Opción A: Probarlo ahora mismo en tu PC (1 solo comando, sin hardware)

**Requisitos:** Python 3.10 o superior.

```bash
git clone https://github.com/andrucabezas2/riego-predictivo-tinyml-caracas.git
cd riego-predictivo-tinyml-caracas
pip install -r requirements.txt

# Iniciar la aplicación web local en http://localhost:8000
python run_project.py --serve
```

También puedes usar el orquestador [run_project.py](run_project.py) para ejecutar pruebas o reconstruir todo el pipeline desde cero:
```bash
python run_project.py --test         # Ejecuta toda la suite de pruebas pytest
python run_project.py --rebuild-ml   # Regenera dataset, entrena, cuantiza INT8 y crea gráficas 300 DPI
python run_project.py --production   # Inicia el servidor ocultando los atajos rápidos de PIN demo
```

---

### Opción B: Instalarlo físicamente en un invernadero real

#### 1. Lista de materiales (Hardware accesible)
- 1 × Microcontrolador **ESP32 DevKit v1**
- 1 × **Sensor capacitivo de humedad de suelo** (v1.2 / v2.0, anticorrosión)
- 1 × Sensor ambiental **DHT22** (o BME280)
- 1 × Módulo de reloj en tiempo real **DS3231 RTC** con batería CR2032
- 1 × **Módulo relé optoacoplado** (1 canal)
- 1 × **Electroválvula solenoide 12V Normalmente Cerrada (NC)** + fuente DC 12V y cinta de micro-goteo

#### 2. Esquema visual de cableado y mapa de pines

<div align="center">
  <img src="docs/media/esquema_cableado_esp32.svg" alt="Esquema de cableado del ESP32 con sensores y electroválvula" width="95%" />
</div>

*Pines verificados según [`firmware_esp32/include/config.h`](firmware_esp32/include/config.h):*

| Componente | Pin del ESP32 | Notas |
| :--- | :---: | :--- |
| Sensor Capacitivo Humedad Suelo | **GPIO 34** (`ADC1_CH6`) | Entrada analógica 12-bit (`0..4095`) |
| Sensor Ambiental DHT22 | **GPIO 4** | Datos digitales (pull-up 10 kΩ) |
| Reloj RTC DS3231 (SDA / SCL) | **GPIO 21 / GPIO 22** | Bus I2C |
| Módulo Relé (Electroválvula) | **GPIO 26** | Activo en `HIGH` (`RELAY_ACTIVE_HIGH = true`) |
| LED de Diagnóstico | **GPIO 2** | LED integrado en la placa |

---

## 📱 Aplicación Web Local (PWA) y Seguridad

- **Wi-Fi Local del ESP32:** `Invernadero_Caracas_TinyML` (clave por defecto: `Cilantro2025!`).
- **Seguridad sin nube:** Hashing criptográfico `PBKDF2-HMAC-SHA256` (120.000 iteraciones), sesiones con expiración (TTL), protección anti-fuerza bruta (`429`), escapado estricto anti-XSS en el DOM y sanitización contra *CSV Formula Injection*.

| Rol | Usuario | PIN por defecto | Capacidades |
| :--- | :---: | :---: | :--- |
| **Operador de Campo** | `operador` | `1234` | Monitoreo en vivo, pronóstico explicable +1 h, riego manual temporizado, **Parada de Emergencia** y descarga CSV de bitácora **INSAI** y telemetría. |
| **Agrónomo / Admin** | `agronomo` | `2025` | Todo lo del Operador + cambio de modo (`AUTO_TINYML` / `MANUAL` / `MAINTENANCE`), ajustes NVS (cultivo, área, raíz, caudal, ADC), **Reentrenamiento de IA + envío Wi-Fi al ESP32** y Laboratorio de Simulación. |

---

## 📂 Estructura del Proyecto

```text
riego-predictivo-tinyml-caracas/
├── run_project.py            # Orquestador único CLI (--serve, --test, --rebuild-ml, --production)
├── ml_pipeline/              # Pipeline de IA (Python): física causal, entrenamiento, INT8 y MLOps
│   ├── agronomy_physics.py   # Módulo único: física climática, hidráulica dinámica, reglas y filtro causal
│   ├── tflite_utils.py       # Núcleo compartido DRY: limpieza causal, modelos Keras, TFLite INT8 y headers C++17
│   ├── 01_data_generator.py
│   ├── 02_eda_preprocess.py
│   ├── 03_train_model.py
│   ├── 04_quantize_tflm.py
│   ├── 05_evaluate_metrics.py
│   └── retrain_pipeline.py   # Reentrenamiento Campeón vs. Retador, Replay sin fuga, Veto Clase 2 y Rollback
├── data/                     # Datasets crudos/limpios, modelos (.keras / .tflite) y reportes JSON
│   ├── raw/
│   └── processed/
├── firmware_esp32/           # Proyecto PlatformIO (C++17) para el microcontrolador ESP32
│   ├── platformio.ini
│   ├── include/              # config.h, system_types.h, scaler_params.h y model_data.h
│   └── src/                  # main.cpp (FSM), sensores, TFLM dinámico, actuadores, RTC/NVS y API REST/PWA
├── user_app/                 # Aplicación Web Offline-First (PWA Modular) + Emulador ESP32
│   ├── backend/              # FastAPI modular: app.py, security.py, schemas.py y simulator_bridge.py
│   └── frontend/             # UI responsiva PC/Móvil: index.html, styles.css, sw.js y módulos ES6 (js/*.js)
├── docs/                     # Documentación técnica, métricas 300 DPI y recursos multimedia
│   ├── ARQUITECTURA_SISTEMA.md
│   ├── MANUAL_TECNICO.md
│   ├── metrics/
│   └── media/                # Esquema SVG, GIF animado, video MP4 y capturas PC/Móvil/Producción
├── tests/                    # Suite de pruebas automatizadas (pytest)
│   └── test_pipeline.py
└── requirements.txt          # Dependencias Python
```

---

## ✅ Pruebas Automatizadas

Ejecuta las **12 suites automatizadas** (integridad causal de datos, consistencia de headers C++17, restricciones Flash/RAM/precisión INT8, física multi-cultivo, seguridad PBKDF2/CSV/RBAC, paridad de contrato ESP32 ↔ PWA, veracidad documental y ciclo MLOps completo con Replay sin fuga, Veto Recall Clase 2, CSVs desordenados/con cortes y *Rollback* atómico):

```bash
python run_project.py --test
# o directamente:
pytest tests/test_pipeline.py -v
```

---

## 📚 Documentación Adicional

- **[Arquitectura del Sistema](docs/ARQUITECTURA_SISTEMA.md):** diagramas de hardware, pipeline TinyML causal, máquina de estados (FSM) y casos de uso.
- **[Manual Técnico y Guía de Operación](docs/MANUAL_TECNICO.md):** guía detallada de instalación, calibración y operación diaria.

---

<div align="center">
  <sub>Trabajo Especial de Grado · Sistema Predictivo de Riego Automatizado con Tecnología TinyML para un Invernadero Piloto en Caracas (<i>Coriandrum sativum</i>) · Enfoque 100 % Local y Software Libre (Decreto N.° 3.390).</sub>
</div>
