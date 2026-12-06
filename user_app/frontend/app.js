// Aplicacion Web Progresiva (PWA) Local 100% Offline - Interfaz Amigable para Operadores y Agronomos
const state = {
  token: localStorage.getItem("tinyml_token") || null,
  role: localStorage.getItem("tinyml_role") || null,
  username: localStorage.getItem("tinyml_user") || null,
  config: null,
};

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/static/sw.js").catch(() => {});
}

// Traducciones amigables para el usuario final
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
  MANUAL_OVERRIDE: "Riego manual activado",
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

function openLoginModal(hintMsg) {
  document.getElementById("auth-modal").classList.remove("hidden");
  if (hintMsg) showAlert(hintMsg, "warn");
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
    if (res.status === 401) {
      openLoginModal("Inicia sesión local para realizar esta acción.");
    }
    throw new Error(detail);
  }
  return res.json();
}

function updateAuthUI() {
  const btn = document.getElementById("btn-auth-toggle");
  const banner = document.getElementById("guest-banner");
  if (state.token) {
    const roleLabel = state.role === "admin" ? "Agrónomo" : "Operador";
    btn.textContent = `${roleLabel} · Cerrar Sesión`;
    banner.classList.add("hidden");
  } else {
    btn.textContent = "Iniciar Sesión";
    banner.classList.remove("hidden");
  }
}

function updateLitersPreview() {
  const sec = parseInt(document.getElementById("input-manual-sec").value, 10) || 0;
  const flow = state.config ? Number(state.config.drip_flow_l_min) : 1.8;
  const liters = (flow / 60.0) * sec;
  document.getElementById("manual-liters-preview").textContent = `≈ ${liters.toFixed(2)} Litros`;
}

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

// --- Autenticacion Local (con seleccion rapida de perfil) ---
document.getElementById("btn-auth-toggle").addEventListener("click", () => {
  if (state.token) {
    state.token = null;
    state.role = null;
    state.username = null;
    localStorage.clear();
    updateAuthUI();
    showAlert("Sesión cerrada. Ahora estás en modo solo lectura.");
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
    updateAuthUI();
    showAlert(`Sesión iniciada como ${data.display_name}.`);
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
    desc.textContent = "La válvula está cerrada y el riego automático está detenido hasta que liberes la parada manualmente.";
  } else if (s.fsm_state === "FAIL_SAFE" || soil === null) {
    card.classList.add("state-danger");
    icon.textContent = "⚠️";
    title.textContent = "Modo Seguro: revisa el sensor de humedad del suelo";
    desc.textContent = "El controlador detectó una lectura fuera de rango o desconexión y cerró la válvula para proteger el cultivo.";
  } else if (soil < cfg.soil_critical) {
    card.classList.add("state-danger");
    icon.textContent = "🔥";
    title.textContent = "Alerta: sustrato seco (riesgo de estrés hídrico)";
    desc.textContent = `La humedad (${soil.toFixed(1)} %) cayó debajo del límite crítico (${cfg.soil_critical} %). Se requiere riego profundo.`;
  } else if (pred < cfg.soil_opt_min) {
    card.classList.add("state-warn");
    icon.textContent = "💧";
    title.textContent = "Humedad descendiendo: se recomienda riego preventivo";
    desc.textContent = `Actualmente tienes ${soil.toFixed(1)} %, pero TinyML estima que bajará a ${pred.toFixed(1)} % en 1 hora.`;
  } else {
    icon.textContent = "✅";
    title.textContent = "Cultivo hidratado y en condiciones óptimas";
    desc.textContent = `La humedad actual (${soil.toFixed(1)} %) y el pronóstico a 1 hora (${pred.toFixed(1)} %) están en el rango saludable.`;
  }
}

// --- Carga de Estado y Grafico ---
async function refreshStatus() {
  try {
    const s = await apiFetch("/api/status");
    state.config = s.config;
    updateLitersPreview();
    updateHealthSummary(s);

    document.getElementById("hdr-crop").textContent = s.config.crop_name;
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
    document.getElementById("kpi-soil-range").textContent =
      `Ideal: ${s.config.soil_opt_min} % a ${s.config.soil_opt_max} % · Crítico: <${s.config.soil_critical} %`;

    document.getElementById("kpi-pred").textContent = `${s.tinyml.predicted_soil_60m.toFixed(1)} %`;
    document.getElementById("kpi-decision").textContent = `Sugerencia: ${s.tinyml.decision_label}`;
    document.getElementById("meta-latency").textContent =
      `IA local: ${s.tinyml.est_esp32_latency_ms || s.tinyml.latency_ms} ms`;

    document.getElementById("kpi-env").textContent =
      `${s.sensors.air_temp_c.toFixed(1)} °C · ${s.sensors.air_humidity_pct.toFixed(0)} % HR`;
    document.getElementById("kpi-et").textContent =
      `Índice de evaporación: ${s.sensors.evapotranspiration_idx.toFixed(2)} (ADC ${s.sensors.raw_soil_adc})`;

    document.getElementById("kpi-valve").textContent = s.actuator.valve_open ? "Abierta 💧" : "Cerrada";
    const friendlyReason = REASON_LABELS[s.actuator.reason] || s.actuator.reason;
    document.getElementById("kpi-liters").textContent =
      `Total aplicado: ${s.actuator.total_liters_applied.toFixed(2)} L · ${friendlyReason}`;

    document.getElementById("select-mode").value = s.mode;
    document.getElementById("btn-emergency").classList.toggle("hidden", s.actuator.emergency_stopped);
    document.getElementById("btn-clear-emergency").classList.toggle("hidden", !s.actuator.emergency_stopped);

    populateConfigForm(s.config);
    await drawTelemetryChart(s.config);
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
  document.getElementById("cfg-max-sec").value = cfg.max_irrigation_sec;
  document.getElementById("cfg-flow").value = cfg.drip_flow_l_min;
  document.getElementById("cfg-adc-dry").value = cfg.adc_dry;
  document.getElementById("cfg-adc-wet").value = cfg.adc_wet;
}

async function drawTelemetryChart(cfg) {
  const hist = await apiFetch("/api/telemetry/history?limit=36");
  const items = hist.items || [];
  const canvas = document.getElementById("chart-telemetry");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 40, r: 16, t: 16, b: 26 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const yMin = 25, yMax = 85;
  const mapY = (v) => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
  const mapX = (i) => pad.l + (items.length > 1 ? (i / (items.length - 1)) * plotW : 0);

  // Zona ideal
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
}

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
    showAlert("Modo de operación actualizado y guardado en memoria permanente.");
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
    showAlert(`Riego aplicado con éxito: ${res.duration_sec} seg (${res.liters_applied} Litros).`);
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
    showAlert("Parada de emergencia activada. Válvula cerrada de inmediato.", "danger");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-clear-emergency").addEventListener("click", async () => {
  try {
    await apiFetch("/api/control/emergency-stop", { method: "POST", body: JSON.stringify({ active: false }) });
    showAlert("Parada de emergencia liberada. El sistema volvió a operar.");
    refreshStatus();
  } catch (err) { showAlert(err.message, "danger"); }
});

document.getElementById("btn-sim-step").addEventListener("click", async () => {
  try {
    await apiFetch("/api/simulator/step", { method: "POST" });
    showAlert("Simulación avanzada +15 minutos.");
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
    showAlert(`Plantilla cargada para ${b.dataset.crop}. Pulsa "Guardar Cambios" para aplicarla.`);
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
        max_irrigation_sec: parseInt(document.getElementById("cfg-max-sec").value, 10),
        drip_flow_l_min: parseFloat(document.getElementById("cfg-flow").value),
        adc_dry: parseInt(document.getElementById("cfg-adc-dry").value, 10),
        adc_wet: parseInt(document.getElementById("cfg-adc-wet").value, 10),
      }),
    });
    configInitialized = false;
    showAlert("Ajustes guardados en la memoria permanente (NVS) del controlador.");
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
      showAlert(`Escenario aplicado correctamente. Revisa el Panel Principal para ver la respuesta del sistema.`);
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

// Arranque
updateAuthUI();
refreshStatus();
setInterval(refreshStatus, 8000);
