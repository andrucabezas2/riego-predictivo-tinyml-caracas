// Estado centralizado y diccionarios de dominio de la PWA Offline
export const state = {
  token: localStorage.getItem("tinyml_token") || null,
  role: localStorage.getItem("tinyml_role") || null,
  username: localStorage.getItem("tinyml_user") || null,
  config: null,
  demoMode: true,
  productionView: new URLSearchParams(window.location.search).get("mode") === "production",
  activeTab: "panel",
  telemetryItems: [],
  valveCountdown: { open: false, remaining: 0, target: 0 },
  autoSimTimer: null,
  retrainPollTimer: null,
  connectionOk: true,
  lastSyncMs: 0,
  configDirty: false,
};

export const FSM_LABELS = {
  IDLE_MONITORING: "En espera · Todo normal",
  TINYML_INFER: "Analizando con TinyML...",
  IRRIGATING: "Regando cultivo ahora",
  FAIL_SAFE: "Modo Seguro · Revisar sensor",
  EMERGENCY_STOP: "Parada de Emergencia",
  BOOT_RECOVERY: "Iniciando sistema...",
};

export const REASON_LABELS = {
  INIT_SAFE_CLOSED: "En reposo (cerrada)",
  TINYML_PREVENTIVE: "Riego preventivo automático",
  TINYML_DEEP: "Riego profundo automático",
  MANUAL_OVERRIDE: "Riego manual en curso",
  MANUAL_STOP: "Cerrada manualmente",
  TARGET_OR_WATCHDOG_REACHED: "Ciclo completado (cerrada)",
  SENSOR_FAIL_SAFE: "Bloqueada por fallo de sensor",
  EMERGENCY_STOP: "Detenida por emergencia",
  EMERGENCY_CLEARED: "Lista para operar",
};

export const EVENT_LABELS = {
  TINYML_IRRIGATION: { text: "Riego Automático", cls: "ev-auto" },
  MANUAL_IRRIGATION: { text: "Riego Manual", cls: "ev-manual" },
  IRRIGATION_END: { text: "Fin de Riego", cls: "ev-auto" },
  VALVE_STOP: { text: "Cierre de Válvula", cls: "" },
  SENSOR_FAULT: { text: "Fallo de Sensor", cls: "ev-danger" },
  SENSOR_RECOVERED: { text: "Sensor Recuperado", cls: "ev-auto" },
  POWER_OUTAGE: { text: "Corte Eléctrico", cls: "ev-warn" },
  POWER_RECOVERY: { text: "Recuperación Eléctrica", cls: "ev-auto" },
  EMERGENCY_STOP: { text: "Parada Emergencia", cls: "ev-danger" },
  EMERGENCY_CLEAR: { text: "Emergencia Liberada", cls: "ev-auto" },
  CONFIG_UPDATED: { text: "Ajustes Guardados", cls: "ev-manual" },
  MODEL_UPDATED: { text: "IA Actualizada", cls: "ev-auto" },
  MODEL_ROLLBACK: { text: "Respaldo IA", cls: "ev-warn" },
  MODEL_DEPLOYED: { text: "IA Enviada ESP32", cls: "ev-manual" },
  SYSTEM_BOOT: { text: "Arranque Sistema", cls: "" },
  AUTH_LOGIN: { text: "Inicio de Sesión", cls: "" },
  AUTH_LOGOUT: { text: "Cierre de Sesión", cls: "" },
  SCENARIO: { text: "Prueba Simulada", cls: "ev-warn" },
  INTERNET_OUTAGE: { text: "Sin Internet (Offline)", cls: "ev-warn" },
  SYSTEM_RECOVER: { text: "Operación Normal", cls: "ev-auto" },
};

export function clearLocalSession() {
  state.token = null;
  state.role = null;
  state.username = null;
  localStorage.removeItem("tinyml_token");
  localStorage.removeItem("tinyml_role");
  localStorage.removeItem("tinyml_user");
}
