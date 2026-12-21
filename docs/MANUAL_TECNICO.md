# Manual Técnico y Guía de Operación del Usuario Final

**Proyecto:** Sistema Predictivo de Riego Automatizado con Tecnología TinyML para un Invernadero Piloto en Caracas (*Coriandrum sativum*)

---

## 1. Requisitos de Entorno y Reproducibilidad (Software Libre - Decreto N.° 3.390)

- **Python:** 3.10 o superior (`requirements.txt`).
- **Firmware ESP32:** PlatformIO Core / IDE con framework Arduino (`C++17`).
- **Base de datos y reportes:** SQLite 3 (embebida, sin servidor externo) y CSV estándar UTF-8.
- **Navegador del operario:** Cualquier navegador moderno en teléfono móvil o PC conectado a la red local del invernadero (sin acceso a internet requerido).

### Instalación de dependencias Python
```bash
pip install -r requirements.txt
```

---

## 2. Ejecución del Pipeline TinyML (Etapas 1 y 2)

Puedes ejecutar todo el proyecto con el orquestador único en un solo comando:

```bash
python run_project.py --rebuild-ml   # Regenera dataset, modelo INT8 y gráficos 300 DPI
python run_project.py --test         # Ejecuta toda la suite de pruebas automatizadas (pytest)
python run_project.py --serve        # Inicia el servidor local PWA en puerto 8000
```

O ejecutar los scripts individualmente desde la raíz del repositorio:

```bash
python ml_pipeline/01_data_generator.py
python ml_pipeline/02_eda_preprocess.py
python ml_pipeline/03_train_model.py
python ml_pipeline/04_quantize_tflm.py
python ml_pipeline/05_evaluate_metrics.py
```

### Resultados verificados del modelo cuantizado INT8 Causal v3 (Capítulo VI)

| Métrica | Modelo Float32 (`TinyML_MLP`) | Modelo Cuantizado INT8 (TFLM) | Requisito de Tesis |
| :--- | :---: | :---: | :---: |
| **Tamaño en Flash** | 10.08 KB | **7.05 KB** | < 40 KB (Cumple) |
| **Tensor Arena RAM** | — | **12.0 KB** | < 16 KB (Cumple) |
| **Accuracy (3 clases)** | 94.37 % | **94.29 %** | Caída < 2 % (**0.077 %**, Cumple) |
| **F1-Score Macro** | 0.9200 | **0.9167** | Alto balance multiclase |
| **RMSE (+60 min)** | 0.63 % | **0.69 %** | Alta precisión predictiva |
| **R² (+60 min)** | 0.9923 | **0.9907** | Excelente ajuste físico |
| **Latencia estimada ESP32** | — | **~1.42 ms** | Tiempo real (< 50 ms) |

### Comparativa de Consumo Hídrico (Simulación de 30 días en Caracas)

| Estrategia de Riego | Consumo Total (L/m²) | Promedio Diario (L/m²) | Eventos de Estrés (< 42 %) | Tiempo en Zona Óptima (55–75 %) | Sobre-riego (> 76 %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Temporizador Fijo** | 750.0 | 25.0 | 0 | 84.24 % | 273 pasos |
| **Reactivo por Umbral** | 495.0 | 16.5 | 0 | 54.31 % | 0 pasos |
| **Predictivo TinyML (INT8)** | **516.0** | **17.2** | **0** | **80.14 %** | **0 pasos** |

> **Conclusión cuantitativa:** El sistema predictivo TinyML logra un **31.2 % de ahorro hídrico** frente al temporizador fijo tradicional, elimina completamente los 273 episodios de sobre-riego y mantiene el cultivo de cilantro en su rango óptimo un **80.14 %** del tiempo (frente a solo 54.31 % del control reactivo), con **cero eventos de estrés hídrico (< 42 %)** y filtrado 100 % causal Hampel-Kalman sin sesgo temporal.

---

## 3. Compilación y Calibración del Firmware ESP32 (Etapa 3)

1. Abrir la carpeta `firmware_esp32/` en PlatformIO.
2. Para pruebas de banco sin sensores físicos conectados, verificar en `include/config.h`:
   ```cpp
   #define SIMULATION_MODE 1
   ```
   A través del Monitor Serial (115200 baudios) se admiten los comandos: `STATUS`, `FAULT_SOIL`, `CLEAR_FLT`, `MANUAL`, `ESTOP` y `RESET_ESTOP`.
3. Para despliegue en el invernadero piloto con hardware real, cambiar a `#define SIMULATION_MODE 0` y compilar/cargar:
   ```bash
   cd firmware_esp32
   pio run --target upload
   ```
4. **Calibración en campo del sensor capacitivo de humedad de suelo:**
   - Leer el valor `raw_soil_adc` con el sensor completamente seco al aire → guardar como `adc_dry` (por defecto `3150`).
   - Sumergir la zona activa en agua/sustrato saturado → guardar como `adc_wet` (por defecto `1280`).
   - Guardar ambos valores desde la pestaña **Cultivo y Ajustes** de la aplicación web local (se almacenan automáticamente en la memoria no volátil NVS del ESP32).

---

## 4. Despliegue y Manual de Usuario Final (Aplicación Web Local Offline)

### Inicio del servidor local (con emulador TinyML integrado)
```bash
uvicorn user_app.backend.app:app --host 0.0.0.0 --port 8000
```
Abrir en el navegador del teléfono o PC en la red local: `http://<IP-LOCAL>:8000`

### Control de Acceso por Roles (100 % Local)
| Rol | Usuario | PIN por defecto | Permisos |
| :--- | :---: | :---: | :--- |
| **Operador de Campo** | `operador` | `1234` | Monitoreo en vivo, riego manual temporizado, parada de emergencia, consulta y descarga CSV de bitácora INSAI y telemetría. |
| **Agrónomo / Administrador** | `agronomo` | `2025` | Todos los permisos del operador + cambio de modo de operación, edición de umbrales/cama/calibración (NVS), reentrenamiento de IA en PC con actualización Wi-Fi al ESP32 y Laboratorio de Simulación. |

### Operación Diaria Recomendada
1. **Panel Operativo (`Telemetría en Vivo`):** Verifique en la barra lateral el estado `100 % Local · Sin Internet` y en la barra superior la insignia `En espera · Todo normal` (`IDLE_MONITORING`). En modo `AUTO_TINYML`, el controlador ejecuta inferencia INT8 cada 15 minutos y activa micro-pulsos preventivos sin intervención humana.
2. **Parada de Emergencia:** Ante cualquier fuga hidráulica o mantenimiento, presione el botón rojo **PARADA DE EMERGENCIA**. La electroválvula se cerrará de inmediato y el riego quedará bloqueado hasta su liberación manual.
3. **Bitácora y Trazabilidad INSAI:** En la pestaña **Bitácora INSAI**, filtre los eventos por fecha o tipo (riego automático, manual, fallos o cortes eléctricos) y pulse **Exportar CSV** para archivar el respaldo fitosanitario y de consumo de agua.
4. **Reentrenamiento Seguro (Campeón vs. Retador) y Restauración:** En la pestaña **Modelo TinyML**, descargue el CSV real de sensores (`>= 240` lecturas para pruebas en vivo; `>= 672` recomendado en producción) y ejecute el reentrenamiento INT8 en PC. El sistema aplica Replay Buffer climático sin fuga de datos, prioriza `F1-Macro`, veta cualquier caída mayor al `2 %` en el Recall de *Riego Profundo*, respalda el modelo previo (restaurable en 1 clic con **Restaurar Anterior**) y permite enviarlo por Wi-Fi local al ESP32 (`192.168.4.1`) sin recompilar C++.
5. **Resiliencia ante Cortes Eléctricos:** Si ocurre una interrupción del suministro eléctrico, la electroválvula permanece normalmente cerrada (NC). Al restablecerse la energía, el ESP32 recupera automáticamente la configuración de cultivo desde la memoria NVS, sincroniza la hora con el RTC DS3231 y registra el evento `POWER_RECOVERY`.

---

## 5. Ejecución de Pruebas Automatizadas

```bash
pytest tests/test_pipeline.py -v
```
