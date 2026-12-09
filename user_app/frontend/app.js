// Aplicacion Web Progresiva (PWA) Local 100% Offline - v2 Auditada (Explicabilidad IA + UX Guiada)
const state = {
  token: localStorage.getItem("tinyml_token") || null,
  role: localStorage.getItem("tinyml_role") || null,
  username: localStorage.getItem("tinyml_user") || null,
  config: null,
  demoMode: true,
  productionView: new URLSearchParams(window.location.search).get("mode") === "production",
  telemetryItems: [],
  valveCountdown: { open: false, remaining: 0, target: 0 },
  autoSimTimer: null,
  retrainPollTimer: null,
};

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/static/sw.js").catch(() => {});
}

const FSM_LABELS = {
  IDLE_MONITORING: "En espera · Todo normal",
  TINYML_INFER: "Analizando con TinyML...",
  IRRIGATING: "Regando cultivo ahora",
  FAIL_SAFE: "Modo Seguro · Revisar sensor",
  EMERGENCY_STOP: "Parada de Emergencia",
  BOOT_RECOVERY: "Iniciando sistema...",
};

const REASON_LABELS = {
  INIT_SAFE_CLOSED: "En reposo (cerrada)",
  TINYML_PREVENTIVE: "Riego preventivo automático",
  TINYML_DEEP: "Riego profundo automático",
  MANUAL_OVERRIDE: "Riego manual en curso",
  MANUAL_STOP: "Cerrada manualmente",
  SENSOR_FAIL_SAFE: "Bloqueada por fallo de sensor",
  EMERGENCY_STOP: "Detenida por emergencia",
  EMERGENCY_CLEARED: "Lista para operar",
};

const EVENT_LABELS = {
  TINYML_IRRIGATION: { text: "Riego Automático", cls: "ev-auto" },
  MANUAL_IRRIGATION: { text: "Riego Manual", cls: "ev-manual" },
  VALVE_STOP: { text: "Cierre de Válvula", cls: "" },
  SENSOR_FAULT: { text: "Fallo de Sensor", cls: "ev-danger" },
  POWER_OUTAGE: { text: "Corte Eléctrico", cls: "ev-warn" },
  POWER_RECOVERY: { text: "Recuperación Eléctrica", cls: "ev-auto" },
  EMERGENCY_STOP: { text: "Parada Emergencia", cls: "ev-danger" },
  EMERGENCY_CLEAR: { text: "Emergencia Liberada", cls: "ev-auto" },
  CONFIG_UPDATED: { text: "Ajustes Guardados", cls: "ev-manual" },
  AUTH_LOGIN: { text: "Inicio de Sesión", cls: "" },
  AUTH_LOGOUT: { text: "Cierre de Sesión", cls: "" },
  SCENARIO: { text: "Prueba Simulada", cls: "ev-warn" },
  INTERNET_OUTAGE: { text: "Sin Internet (Offline)", cls: "ev-warn" },
  SYSTEM_RECOVER: { text: "Operación Normal", cls: "ev-auto" },
};

// --- Utilidades de UI y API ---
function showAlert(msg, type = "ok") {
  const el = document.getElementById("alert-banner");
  el.textContent = msg;
  el.className = `alert ${type === "danger" ? "alert-danger" : type === "ok" ? "alert-ok" : ""}`;
  el.classList.remove("hidden");
  clearTimeout(showAlert._t);
  showAlert._t = setTimeout(() => el.classList.add("hidden"), 5500);
}

function openLoginModal(hintMsg, preselectRole) {
  if (preselectRole) {
    document.getElementById("login-user").value = preselectRole;
  }
  document.getElementById("demo-quick-roles").classList.toggle("hidden", !state.demoMode);
  document.getElementById("auth-modal").classList.remove("hidden");
  if (hintMsg) showAlert(hintMsg, "warn");
}

function clearLocalSession() {
  state.token = null;
  state.role = null;
  state.username = null;
  localStorage.removeItem("tinyml_token");
  localStorage.removeItem("tinyml_role");
  localStorage.removeItem("tinyml_user");
  if (state.autoSimTimer) toggleAutoSim(false);
}

async function apiFetch(url, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.token) headers["Authorization"] = `Bearer ${state.token}`;
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
    let detail = `Error (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    if (res.status === 401 && !url.includes("/api/auth/login")) {
      clearLocalSession();
      updateRolePermissionsUI();
      openLoginModal("Inicia sesión local para realizar esta acción.");
    }
    throw new Error(detail);
  }
  return res.json();
}

// --- Permisos visuales preventivos segun Rol y Modo ---
function updateRolePermissionsUI() {
  const btn = document.getElementById("btn-auth-toggle");
  const guestBanner = document.getElementById("guest-banner");
  const isAdmin = Boolean(state.token && state.role === "admin");
  const isLogged = Boolean(state.token);

  if (isLogged) {
    const roleLabel = isAdmin ? "Agrónomo" : "Operador";
    btn.textContent = `${roleLabel} · Cerrar Sesión`;
    guestBanner.classList.add("hidden");
  } else {
    btn.textContent = "Iniciar Sesión";
    guestBanner.classList.remove("hidden");
  }

  // Bloqueo preventivo amigable para secciones exclusivas de Agronomo
  document.getElementById("config-lock-banner").classList.toggle("hidden", isAdmin);
  document.getElementById("lab-lock-banner").classList.toggle("hidden", isAdmin);
  const iaLock = document.getElementById("ia-lock-banner");
  if (iaLock) iaLock.classList.toggle("hidden", isAdmin);

  document.getElementById("select-mode").disabled = !isAdmin;
  document.getElementById("btn-set-mode").disabled = !isAdmin;

  document.querySelectorAll("#form-config input, #btn-save-config, .preset-btn").forEach((el) => {
    el.disabled = !isAdmin;
  });
  document.querySelectorAll(".scenario-btn").forEach((el) => {
    el.disabled = !isAdmin;
  });
  ["btn-start-retrain", "btn-deploy-esp32", "select-retrain-source", "input-retrain-csv", "input-esp32-ip", "input-esp32-pin"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = !isAdmin;
  });

  // Modo Produccion (ESP32 real o ?mode=production): oculta controles de simulador
  const isProd = Boolean(state.productionView);
  const simRow = document.getElementById("sim-controls-row");
  if (simRow) simRow.classList.toggle("hidden", isProd);
  const labTabBtn = document.getElementById("tab-btn-laboratorio");
  if (labTabBtn) labTabBtn.classList.toggle("hidden", isProd);
  const pcRetrainCard = document.getElementById("pc-retrain-card");
  if (pcRetrainCard) pcRetrainCard.classList.toggle("hidden", isProd);
  const clockLbl = document.getElementById("hdr-clock-label");
  if (clockLbl) clockLbl.textContent = isProd ? "Hora RTC" : "Hora sim.";
  const iaPill = document.getElementById("ia-device-pill");
  if (iaPill) iaPill.textContent = isProd ? "ESP32 Producción" : "Estación PC";
  const netBadge = document.getElementById("badge-network");
  if (netBadge && isProd) netBadge.textContent = "● ESP32 Producción · Wi-Fi Local";

  // Bloqueo visual cuando el sistema esta en Modo Mantenimiento
  const isMaint = state.config && state.config.mode === "MAINTENANCE";
  document.getElementById("maint-warning").classList.toggle("hidden", !isMaint);
  document.getElementById("btn-manual-irrigate").disabled = Boolean(isMaint);
}

document.querySelectorAll(".btn-switch-admin").forEach((b) => {
  b.addEventListener("click", () => openLoginModal(null, "agronomo"));
});

function updateLitersPreview() {
  const sec = parseInt(document.getElementById("input-manual-sec").value, 10) || 0;
  const flow = state.config ? Number(state.config.drip_flow_l_min) : 1.8;
  const liters = (flow / 60.0) * sec;
  document.getElementById("manual-liters-preview").textContent = `≈ ${liters.toFixed(2)} Litros`;
}

// --- Cuenta regresiva en vivo de la electrovalvula (cada 1 s) ---
setInterval(() => {
  const box = document.getElementById("valve-countdown-box");
  if (!state.valveCountdown.open || state.valveCountdown.remaining <= 0) {
    if (state.valveCountdown.open) {
      state.valveCountdown.open = false;
      box.classList.add("hidden");
      refreshStatus();
    }
    return;
  }
  state.valveCountdown.remaining = Math.max(0, state.valveCountdown.remaining - 1);
  const pct = state.valveCountdown.target > 0
    ? (state.valveCountdown.remaining / state.valveCountdown.target) * 100
    : 0;
  document.getElementById("valve-progress-fill").style.width = `${pct}%`;
  document.getElementById("valve-countdown-txt").textContent =
    `Cierre automático en ${state.valveCountdown.remaining} s`;
}, 1000);

// --- Auto-simulacion continua ---
function toggleAutoSim(forceState) {
  const btn = document.getElementById("btn-auto-sim");
  const enable = forceState !== undefined ? forceState : !state.autoSimTimer;
  if (!enable) {
    clearInterval(state.autoSimTimer);
    state.autoSimTimer = null;
    btn.textContent = "▶️ Auto";
    btn.classList.remove("active-auto");
    return;
  }
  if (!state.token) {
    openLoginModal("Inicia sesión para activar la simulación continua automática.");
    return;
  }
  btn.textContent = "⏸️ Pausar";
  btn.classList.add("active-auto");
  state.autoSimTimer = setInterval(async () => {
    try {
      await apiFetch("/api/simulator/step", { method: "POST" });
      await refreshStatus();
    } catch (_) {
      toggleAutoSim(false);
    }
  }, 5000);
}

document.getElementById("btn-auto-sim").addEventListener("click", () => toggleAutoSim());

// --- Navegacion por pestanas ---
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
    if (tab.dataset.tab === "bitacora") loadLogs();
    if (tab.dataset.tab === "laboratorio") loadThesisMetrics();
  });
});

// --- Autenticacion Local (con cierre real en servidor) ---
document.getElementById("btn-auth-toggle").addEventListener("click", async () => {
  if (state.token) {
    try {
      await apiFetch("/api/auth/logout", { method: "POST" });
    } catch (_) {}
    clearLocalSession();
    updateRolePermissionsUI();
    showAlert("Sesión cerrada correctamente en el servidor local.");
  } else {
    openLoginModal();
  }
});

document.getElementById("btn-guest-login").addEventListener("click", () => openLoginModal());
document.getElementById("btn-auth-close").addEventListener("click", () => {
  document.getElementById("auth-modal").classList.add("hidden");
});

document.getElementById("quick-agronomo").addEventListener("click", () => {
  document.getElementById("login-user").value = "agronomo";
  document.getElementById("login-pin").value = "2025";
});

document.getElementById("quick-operador").addEventListener("click", () => {
  document.getElementById("login-user").value = "operador";
  document.getElementById("login-pin").value = "1234";
});

document.getElementById("form-login").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const data = await apiFetch("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({
        username: document.getElementById("login-user").value,
        pin: document.getElementById("login-pin").value,
      }),
    });
    state.token = data.token;
    state.role = data.role;
    state.username = data.username;
    localStorage.setItem("tinyml_token", data.token);
    localStorage.setItem("tinyml_role", data.role);
    localStorage.setItem("tinyml_user", data.username);
    document.getElementById("auth-modal").classList.add("hidden");
    document.getElementById("login-pin").value = "";
    configInitialized = false;
    updateRolePermissionsUI();
    refreshStatus();
    showAlert(`Bienvenido, ${data.display_name}.`);
  } catch (err) {
    showAlert(err.message, "danger");
  }
});

// --- Resumen visual de salud del cultivo ---
function updateHealthSummary(s) {
  const card = document.getElementById("health-card");
  const icon = document.getElementById("health-icon");
  const title = document.getElementById("health-title");
  const desc = document.getElementById("health-desc");
  const cfg = s.config;
  const soil = s.sensors.soil_moisture_pct;
  const pred = s.tinyml.predicted_soil_60m;

  document.getElementById("g-crit").textContent = cfg.soil_critical;
  document.getElementById("g-min").textContent = cfg.soil_opt_min;
  document.getElementById("g-max").textContent = cfg.soil_opt_max;

  const toPct = (v) => Math.max(0, Math.min(100, ((v - 20) / 70) * 100));
  document.getElementById("gauge-zone-crit").style.width = `${toPct(cfg.soil_critical)}%`;
  document.getElementById("gauge-zone-opt").style.left = `${toPct(cfg.soil_opt_min)}%`;
  document.getElementById("gauge-zone-opt").style.width = `${toPct(cfg.soil_opt_max) - toPct(cfg.soil_opt_min)}%`;

  const marker = document.getElementById("gauge-marker");
  const markerPred = document.getElementById("gauge-marker-pred");
  if (soil !== null) {
    marker.style.display = "block";
    marker.style.left = `${toPct(soil)}%`;
  } else {
    marker.style.display = "none";
  }
  markerPred.style.left = `${toPct(pred)}%`;

  card.className = "card health-card";
  if (s.fsm_state === "EMERGENCY_STOP") {
    card.classList.add("state-danger");
    icon.textContent = "🛑";
    title.textContent = "Parada de Emergencia activada";
    desc.textContent = "La válvula está cerrada y cualquier riego está bloqueado hasta liberar la emergencia.";
  } else if (s.fsm_state === "FAIL_SAFE" || soil === null) {
    card.classList.add("state-danger");
    icon.textContent = "⚠️";
    title.textContent = "Modo Seguro activo: revisa el sensor de humedad";
    desc.textContent = "Se detectó desconexión o lectura imposible en el sensor de suelo. La válvula se cerró para evitar inundar.";
  } else if (soil < cfg.soil_critical) {
    card.classList.add("state-danger");
    icon.textContent = "🔥";
    title.textContent = "Alerta: sustrato seco (riesgo de estrés hídrico)";
    desc.textContent = s.tinyml.explanation || `Humedad (${soil.toFixed(1)} %) debajo del límite crítico (${cfg.soil_critical} %).`;
  } else if (pred < cfg.soil_opt_min) {
    card.classList.add("state-warn");
    icon.textContent = "💧";
    title.textContent = "Humedad bajando: TinyML anticipa riego preventivo";
    desc.textContent = s.tinyml.explanation || `Actualmente ${soil.toFixed(1)} %; bajará a ${pred.toFixed(1)} % en 1 hora.`;
  } else {
    icon.textContent = "✅";
    title.textContent = "Cultivo hidratado y en condiciones óptimas";
    desc.textContent = s.tinyml.explanation || `Humedad actual (${soil.toFixed(1)} %) dentro de la franja ideal.`;
  }
}

// --- Carga de Estado y Grafico ---
async function refreshStatus() {
  try {
    const s = await apiFetch("/api/status");
    state.config = s.config;
    state.demoMode = s.demo_mode !== false;
    if (s.device_mode === "esp32_production") {
      state.productionView = true;
    }

    if (s.model_info) {
      const szEl = document.getElementById("ia-size-kb");
      const accEl = document.getElementById("ia-acc-pct");
      const rmseEl = document.getElementById("ia-rmse-pct");
      if (szEl && s.model_info.size_kb != null) szEl.textContent = `${s.model_info.size_kb} KB`;
      if (accEl && s.model_info.accuracy != null) accEl.textContent = `${(s.model_info.accuracy * 100).toFixed(2)} %`;
      if (rmseEl && s.model_info.rmse_pct != null) rmseEl.textContent = `${s.model_info.rmse_pct.toFixed(2)} %`;
    }

    updateRolePermissionsUI();
    updateLitersPreview();
    updateHealthSummary(s);

    document.getElementById("hdr-crop").textContent = s.config.crop_name;
    document.getElementById("hdr-clock").textContent = (s.timestamp || "").slice(11, 16);

    const fsmEl = document.getElementById("badge-fsm");
    fsmEl.textContent = FSM_LABELS[s.fsm_state] || s.fsm_state;
    fsmEl.className =
      s.fsm_state === "FAIL_SAFE" || s.fsm_state === "EMERGENCY_STOP"
        ? "pill pill-danger"
        : s.fsm_state === "IRRIGATING"
        ? "pill pill-warn"
        : "pill pill-fsm";

    document.getElementById("kpi-soil").textContent =
      s.sensors.soil_moisture_pct !== null ? `${s.sensors.soil_moisture_pct.toFixed(1)} %` : "Sin señal";

    const infilEl = document.getElementById("kpi-infiltration");
    const pend = Number(s.sensors.pending_infiltration_pct || 0);
    if (pend >= 0.2 && s.sensors.soil_moisture_pct !== null) {
      infilEl.textContent = `+${pend.toFixed(1)} % infiltrándose a raíces`;
      infilEl.classList.remove("hidden");
    } else {
      infilEl.classList.add("hidden");
    }

    document.getElementById("kpi-soil-range").textContent =
      `Ideal: ${s.config.soil_opt_min}–${s.config.soil_opt_max} % · Crítico: <${s.config.soil_critical} %`;

    document.getElementById("kpi-pred").textContent = `${s.tinyml.predicted_soil_60m.toFixed(1)} %`;
    document.getElementById("kpi-decision").textContent = s.tinyml.decision_label;
    document.getElementById("kpi-confidence").textContent =
      `Confianza ${s.tinyml.confidence_pct ? s.tinyml.confidence_pct.toFixed(0) : 92}%`;
    document.getElementById("kpi-ai-explain").textContent =
      s.tinyml.explanation || "Pronóstico calculado localmente con TinyML INT8.";
    document.getElementById("meta-latency").textContent =
      `IA local: ${s.tinyml.est_esp32_latency_ms || s.tinyml.latency_ms} ms`;

    document.getElementById("kpi-env").textContent =
      `${s.sensors.air_temp_c.toFixed(1)} °C · ${s.sensors.air_humidity_pct.toFixed(0)} % HR`;
    document.getElementById("kpi-et").textContent =
      `Evaporación ET: ${s.sensors.evapotranspiration_idx.toFixed(2)} · Cama ${s.config.bed_area_m2 || 1} m²`;

    document.getElementById("kpi-valve").textContent = s.actuator.valve_open ? "Abierta 💧" : "Cerrada";
    const cBox = document.getElementById("valve-countdown-box");
    if (s.actuator.valve_open && s.actuator.remaining_sec > 0) {
      state.valveCountdown = {
        open: true,
        remaining: s.actuator.remaining_sec,
        target: s.actuator.target_duration_sec || s.actuator.remaining_sec,
      };
      cBox.classList.remove("hidden");
    } else {
      state.valveCountdown.open = false;
      cBox.classList.add("hidden");
    }

    const friendlyReason = REASON_LABELS[s.actuator.reason] || s.actuator.reason;
    document.getElementById("kpi-liters").textContent =
      `Total aplicado: ${s.actuator.total_liters_applied.toFixed(2)} L · ${friendlyReason}`;

    document.getElementById("select-mode").value = s.mode;
    document.getElementById("btn-emergency").classList.toggle("hidden", s.actuator.emergency_stopped);
    document.getElementById("btn-clear-emergency").classList.toggle("hidden", !s.actuator.emergency_stopped);

    populateConfigForm(s.config);
    await loadAndDrawTelemetryChart(s.config);
  } catch (err) {
    console.error(err);
  }
}

let configInitialized = false;
function populateConfigForm(cfg) {
  if (configInitialized) return;
  configInitialized = true;
  document.getElementById("cfg-crop").value = cfg.crop_name;
  document.getElementById("cfg-opt-min").value = cfg.soil_opt_min;
  document.getElementById("cfg-opt-max").value = cfg.soil_opt_max;
  document.getElementById("cfg-critical").value = cfg.soil_critical;
  document.getElementById("cfg-area").value = cfg.bed_area_m2 || 1.0;
  document.getElementById("cfg-depth").value = cfg.root_depth_cm || 20.0;
  document.getElementById("cfg-max-sec").value = cfg.max_irrigation_sec;
  document.getElementById("cfg-flow").value = cfg.drip_flow_l_min;
  document.getElementById("cfg-adc-dry").value = cfg.adc_dry;
  document.getElementById("cfg-adc-wet").value = cfg.adc_wet;
}

// --- Grafico Interactivo con Eje Horario, Marcas de Riego y Tooltip ---
async function loadAndDrawTelemetryChart(cfg) {
  const hist = await apiFetch("/api/telemetry/history?limit=36");
  state.telemetryItems = hist.items || [];
  renderTelemetryCanvas(cfg, -1);
}

function renderTelemetryCanvas(cfg, hoverIdx = -1) {
  const items = state.telemetryItems;
  const canvas = document.getElementById("chart-telemetry");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 42, r: 16, t: 16, b: 30 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const yMin = 25, yMax = 85;
  const mapY = (v) => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
  const mapX = (i) => pad.l + (items.length > 1 ? (i / (items.length - 1)) * plotW : 0);

  // Franja optima del cultivo
  ctx.fillStyle = "rgba(82, 183, 136, 0.16)";
  ctx.fillRect(pad.l, mapY(cfg.soil_opt_max), plotW, mapY(cfg.soil_opt_min) - mapY(cfg.soil_opt_max));

  // Lineas guia horizontales
  ctx.strokeStyle = "#e6eee9";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#52635a";
  ctx.font = "11px sans-serif";
  [30, 42, 55, 75].forEach((val) => {
    const y = mapY(val);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillText(`${val}%`, 6, y + 4);
  });

  // Linea critica
  ctx.strokeStyle = "#d62828";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, mapY(cfg.soil_critical));
  ctx.lineTo(w - pad.r, mapY(cfg.soil_critical));
  ctx.stroke();
  ctx.setLineDash([]);

  if (items.length < 2) return;

  // Etiquetas horarias en eje X y marcas azules de eventos de riego
  const stepLabel = Math.max(1, Math.floor(items.length / 5));
  items.forEach((p, i) => {
    const x = mapX(i);
    if (i % stepLabel === 0 || i === items.length - 1) {
      const hhmm = (p.timestamp || "").slice(11, 16);
      ctx.fillStyle = "#52635a";
      ctx.fillText(hhmm, Math.min(w - 38, Math.max(pad.l - 10, x - 14)), h - 8);
    }
    if (p.valve_open === 1) {
      ctx.strokeStyle = "rgba(2, 132, 199, 0.28)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + plotH);
      ctx.stroke();

      ctx.fillStyle = "#0284c7";
      ctx.beginPath();
      ctx.arc(x, pad.t + 7, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Serie humedad real
  ctx.strokeStyle = "#1d3557";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  let started = false;
  items.forEach((p, i) => {
    if (p.soil_moisture_pct === null) { started = false; return; }
    const x = mapX(i), y = mapY(p.soil_moisture_pct);
    if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
  });
  ctx.stroke();

  // Serie predicha +60m
  ctx.strokeStyle = "#e63946";
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  items.forEach((p, i) => {
    const x = mapX(i), y = mapY(p.predicted_soil_60m);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Punto resaltado en hover / toque
  if (hoverIdx >= 0 && hoverIdx < items.length) {
    const p = items[hoverIdx];
    const x = mapX(hoverIdx);
    ctx.strokeStyle = "rgba(24, 36, 30, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, pad.t + plotH);
    ctx.stroke();

    if (p.soil_moisture_pct !== null) {
      ctx.fillStyle = "#1d3557";
      ctx.beginPath();
      ctx.arc(x, mapY(p.soil_moisture_pct), 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = "#e63946";
    ctx.beginPath();
    ctx.arc(x, mapY(p.predicted_soil_60m), 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Eventos interactivos del grafico (raton y pantalla tactil)
(function bindChartHover() {
  const canvas = document.getElementById("chart-telemetry");
  const tip = document.getElementById("chart-tooltip");

  function handlePointer(clientX) {
    const items = state.telemetryItems;
    if (!state.config || items.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const cx = (clientX - rect.left) * scaleX;
    const padL = 42, padR = 16;
    const plotW = canvas.width - padL - padR;
    const ratio = Math.max(0, Math.min(1, (cx - padL) / plotW));
    const idx = Math.round(ratio * (items.length - 1));
    const p = items[idx];

    renderTelemetryCanvas(state.config, idx);

    const hhmm = (p.timestamp || "").slice(11, 16);
    const soilTxt = p.soil_moisture_pct !== null ? `${p.soil_moisture_pct.toFixed(1)}%` : "Fallo";
    const irrTxt = p.valve_open === 1 ? " · 💧 Riego aplicado" : "";
    tip.innerHTML =
      `<strong>Hora ${hhmm}</strong>${irrTxt}<br/>` +
      `Suelo real: <strong>${soilTxt}</strong> · Pronóstico +1h: <strong>${p.predicted_soil_60m.toFixed(1)}%</strong><br/>` +
      `Clima: ${Number(p.air_temp_c).toFixed(1)} °C · ${Number(p.air_humidity_pct).toFixed(0)}% HR`;
    tip.classList.remove("hidden");

    const leftPx = Math.min(rect.width - 210, Math.max(8, clientX - rect.left - 85));
    tip.style.left = `${leftPx}px`;
    tip.style.top = "12px";
  }

  canvas.addEventListener("mousemove", (e) => handlePointer(e.clientX));
  canvas.addEventListener("touchstart", (e) => {
    if (e.touches[0]) handlePointer(e.touches[0].clientX);
  }, { passive: true });
  canvas.addEventListener("mouseleave", () => {
    tip.classList.add("hidden");
    if (state.config) renderTelemetryCanvas(state.config, -1);
  });
})();

// --- Botones de Control ---
document.querySelectorAll(".pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("input-manual-sec").value = btn.dataset.sec;
    updateLitersPreview();
  });
});

document.getElementById("input-manual-sec").addEventListener("input", updateLitersPreview);

document.getElementById("btn-set-mode").addEventListener("click", async () => {
  try {
    const mode = document.getElementById("select-mode").value;
    await apiFetch("/api/control/mode", { method: "POST", body: JSON.stringify({ mode }) });
    showAlert("Modo de operación actualizado en memoria NVS.");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-manual-irrigate").addEventListener("click", async () => {
  try {
    const sec = parseInt(document.getElementById("input-manual-sec").value, 10);
    const res = await apiFetch("/api/control/irrigate", {
      method: "POST",
      body: JSON.stringify({ duration_sec: sec }),
    });
    showAlert(`Riego iniciado: ${res.duration_sec} seg (${res.liters_applied} Litros). Se cerrará solo al terminar.`);
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-stop-valve").addEventListener("click", async () => {
  try {
    await apiFetch("/api/control/stop", { method: "POST" });
    showAlert("Válvula cerrada manualmente.");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-emergency").addEventListener("click", async () => {
  try {
    await apiFetch("/api/control/emergency-stop", { method: "POST", body: JSON.stringify({ active: true }) });
    showAlert("Parada de emergencia activada. Válvula bloqueada en cierre.", "danger");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-clear-emergency").addEventListener("click", async () => {
  try {
    await apiFetch("/api/control/emergency-stop", { method: "POST", body: JSON.stringify({ active: false }) });
    showAlert("Parada de emergencia liberada.");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-sim-step").addEventListener("click", async () => {
  try {
    await apiFetch("/api/simulator/step", { method: "POST" });
    showAlert("Reloj simulado avanzado +15 minutos.");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

// --- Configuracion Agronomica ---
document.querySelectorAll(".preset-btn").forEach((b) => {
  b.addEventListener("click", () => {
    document.getElementById("cfg-crop").value = b.dataset.crop;
    document.getElementById("cfg-opt-min").value = b.dataset.min;
    document.getElementById("cfg-opt-max").value = b.dataset.max;
    document.getElementById("cfg-critical").value = b.dataset.crit;
    if (b.dataset.depth) document.getElementById("cfg-depth").value = b.dataset.depth;
    showAlert(`Plantilla cargada: ${b.dataset.crop}. Pulsa "Guardar Cambios" para aplicarla.`);
  });
});

document.getElementById("form-config").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await apiFetch("/api/config", {
      method: "PUT",
      body: JSON.stringify({
        crop_name: document.getElementById("cfg-crop").value,
        soil_opt_min: parseFloat(document.getElementById("cfg-opt-min").value),
        soil_opt_max: parseFloat(document.getElementById("cfg-opt-max").value),
        soil_critical: parseFloat(document.getElementById("cfg-critical").value),
        bed_area_m2: parseFloat(document.getElementById("cfg-area").value),
        root_depth_cm: parseFloat(document.getElementById("cfg-depth").value),
        max_irrigation_sec: parseInt(document.getElementById("cfg-max-sec").value, 10),
        drip_flow_l_min: parseFloat(document.getElementById("cfg-flow").value),
        adc_dry: parseInt(document.getElementById("cfg-adc-dry").value, 10),
        adc_wet: parseInt(document.getElementById("cfg-adc-wet").value, 10),
      }),
    });
    configInitialized = false;
    showAlert("Ajustes del cultivo y cama guardados en memoria permanente (NVS).");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

// --- Bitacora INSAI ---
async function loadLogs() {
  const type = document.getElementById("filter-type").value;
  const from = document.getElementById("filter-from").value;
  const to = document.getElementById("filter-to").value;
  const qs = new URLSearchParams();
  if (type && type !== "ALL") qs.set("event_type", type);
  if (from) qs.set("date_from", from);
  if (to) qs.set("date_to", to);

  const data = await apiFetch(`/api/logs?${qs.toString()}`);
  const items = data.items || [];
  const totalLiters = items.reduce((acc, r) => acc + Number(r.liters_applied || 0), 0);
  document.getElementById("logs-summary").textContent =
    `${items.length} registros · ${totalLiters.toFixed(2)} L mostrados`;

  const tbody = document.getElementById("logs-tbody");
  if (items.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">No hay eventos registrados con este filtro.</td></tr>`;
    return;
  }
  tbody.innerHTML = items
    .map((r) => {
      const ev = EVENT_LABELS[r.event_type] || { text: r.event_type, cls: "" };
      return `<tr>
        <td>${r.timestamp.replace("T", " ").slice(0, 19)}</td>
        <td><span class="ev-badge ${ev.cls}">${ev.text}</span></td>
        <td>${r.actor}</td>
        <td>${r.detail}</td>
        <td><strong>${Number(r.liters_applied).toFixed(2)}</strong></td>
      </tr>`;
    })
    .join("");
}

document.getElementById("btn-filter-logs").addEventListener("click", loadLogs);
document.getElementById("btn-export-csv").addEventListener("click", () => {
  const type = document.getElementById("filter-type").value;
  const from = document.getElementById("filter-from").value;
  const to = document.getElementById("filter-to").value;
  const qs = new URLSearchParams();
  if (type && type !== "ALL") qs.set("event_type", type);
  if (from) qs.set("date_from", from);
  if (to) qs.set("date_to", to);
  window.location.href = `/api/logs/export.csv?${qs.toString()}`;
});

// --- Laboratorio de Simulacion ---
document.querySelectorAll(".scenario-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    try {
      await apiFetch("/api/simulator/scenario", {
        method: "POST",
        body: JSON.stringify({ scenario: btn.dataset.scenario }),
      });
      showAlert("Escenario simulado aplicado. Revisa el Panel Principal para observar la reacción de la IA.");
      refreshStatus();
    } catch (err) { showAlert(err.message, "danger"); }
  });
});

async function loadThesisMetrics() {
  const m = await apiFetch("/api/metrics/thesis");
  if (!m.water_comparison_30d) return;
  const w = m.water_comparison_30d;
  const q = m.quantization;

  const canvas = document.getElementById("chart-savings");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const labels = ["Temporizador Fijo", "Sensor Reactivo", "TinyML Predictivo"];
  const vals = [
    w.temporizador_fijo.total_liters_m2,
    w.reactivo_umbral.total_liters_m2,
    w.predictivo_tinyml.total_liters_m2,
  ];
  const colors = ["#bc4749", "#f4a261", "#2d6a4f"];
  const maxVal = Math.max(...vals) * 1.18;

  vals.forEach((v, i) => {
    const barW = 95;
    const x = 55 + i * 155;
    const barH = (v / maxVal) * 155;
    const y = 185 - barH;
    ctx.fillStyle = colors[i];
    ctx.fillRect(x, y, barW, barH);
    ctx.fillStyle = "#18241e";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText(`${v.toFixed(0)} L/m²`, x + 16, y - 6);
    ctx.font = "11px sans-serif";
    ctx.fillText(labels[i], x - 2, 205);
  });

  document.getElementById("thesis-badges").innerHTML = `
    <span class="metric-chip">💧 Ahorro vs Temporizador: ${w.ahorro_hidrico_vs_temporizador_pct}%</span>
    <span class="metric-chip">📦 Peso IA: ${q.int8.size_kb} KB</span>
    <span class="metric-chip">🎯 Precisión IA: ${(q.int8.accuracy * 100).toFixed(1)}%</span>
    <span class="metric-chip">🌿 Estrés hídrico: ${w.predictivo_tinyml.stress_events_steps} eventos</span>
  `;

  document.getElementById("savings-callout").textContent =
    `En 30 días de clima en Caracas, el riego predictivo TinyML ahorró ${w.ahorro_hidrico_vs_temporizador_pct}% de agua frente al temporizador tradicional, eliminó el sobre-riego y mantuvo el cilantro en humedad óptima el ${w.predictivo_tinyml.time_in_optimal_pct}% del tiempo.`;
}

// --- Pestana Modelo IA: Descarga de Telemetria, Reentrenamiento PC y Envio al ESP32 ---
const srcSelect = document.getElementById("select-retrain-source");
if (srcSelect) {
  srcSelect.addEventListener("change", () => {
    const showUpload = srcSelect.value === "uploaded_csv";
    document.getElementById("csv-upload-wrap").classList.toggle("hidden", !showUpload);
  });
}

const btnExportTel = document.getElementById("btn-export-telemetry-csv");
if (btnExportTel) {
  btnExportTel.addEventListener("click", () => {
    window.location.href = "/api/telemetry/export.csv";
  });
}

async function pollRetrainStatus() {
  try {
    const st = await apiFetch("/api/model/retrain/status");
    const box = document.getElementById("retrain-progress-box");
    const fill = document.getElementById("retrain-progress-fill");
    const txt = document.getElementById("retrain-status-txt");
    const resBox = document.getElementById("retrain-result-box");
    if (!box) return;

    box.classList.remove("hidden");
    fill.style.width = `${st.progress || 0}%`;
    txt.textContent = `${st.progress || 0}% · ${st.stage || ""}`;

    if (!st.running) {
      clearInterval(state.retrainPollTimer);
      state.retrainPollTimer = null;
      if (st.error) {
        showAlert(st.error, "danger");
      } else if (st.last_result) {
        const r = st.last_result;
        resBox.classList.remove("hidden");
        resBox.innerHTML = `<strong>${r.status === "approved" ? "✅ Modelo Aprobado y Activado" : "⚠️ Modelo Rechazado"}</strong><br/>
          Registros usados: <strong>${r.rows_used}</strong> · Peso INT8: <strong>${r.new_int8.size_kb} KB</strong> ·
          Accuracy: <strong>${(r.new_int8.accuracy * 100).toFixed(2)} %</strong> ·
          RMSE (+1 h): <strong>${r.new_int8.rmse_pct.toFixed(2)} %</strong>`;
        showAlert(r.message || "Reentrenamiento completado.");
        refreshStatus();
      }
    }
  } catch (_) {}
}

const btnStartRetrain = document.getElementById("btn-start-retrain");
if (btnStartRetrain) {
  btnStartRetrain.addEventListener("click", async () => {
    const source = document.getElementById("select-retrain-source").value;
    let csvContent = null;
    if (source === "uploaded_csv") {
      const fileInput = document.getElementById("input-retrain-csv");
      if (!fileInput.files || !fileInput.files[0]) {
        showAlert("Selecciona primero un archivo CSV de sensores descargado del ESP32.", "warn");
        return;
      }
      csvContent = await fileInput.files[0].text();
    }
    try {
      await apiFetch("/api/model/retrain", {
        method: "POST",
        body: JSON.stringify({ source, csv_content: csvContent, epochs: 25 }),
      });
      showAlert("Reentrenamiento TinyML INT8 iniciado en tu PC...");
      if (state.retrainPollTimer) clearInterval(state.retrainPollTimer);
      pollRetrainStatus();
      state.retrainPollTimer = setInterval(pollRetrainStatus, 1500);
    } catch (err) {
      showAlert(err.message, "danger");
    }
  });
}

const btnDeployEsp32 = document.getElementById("btn-deploy-esp32");
if (btnDeployEsp32) {
  btnDeployEsp32.addEventListener("click", async () => {
    const esp32_ip = document.getElementById("input-esp32-ip").value.trim();
    const admin_pin = document.getElementById("input-esp32-pin").value.trim();
    try {
      const res = await apiFetch("/api/model/deploy-esp32", {
        method: "POST",
        body: JSON.stringify({ esp32_ip, admin_pin }),
      });
      showAlert(`Modelo INT8 (${res.size_kb} KB) enviado correctamente al ESP32 (${res.esp32_ip}).`);
    } catch (err) {
      showAlert(err.message, "danger");
    }
  });
}

// Arranque
updateRolePermissionsUI();
refreshStatus();
setInterval(refreshStatus, 8000);
