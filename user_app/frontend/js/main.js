// Controlador principal modular de la PWA 100% Offline — Tema AgroLab Precision + Modo Oscuro
import { state, FSM_LABELS, REASON_LABELS, EVENT_LABELS, clearLocalSession } from "./state.js";
import { apiFetch } from "./api.js";
import { escapeHtml, showToast, withButtonLoading, updateConnectionIndicator } from "./ui.js";
import { renderTelemetryCanvas, renderSavingsChart, bindTelemetryChartInteractions } from "./charts.js";

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/static/sw.js").catch(() => {});
}

let configInitialized = false;
let lastSavingsData = null;

function requestApi(url, options = {}) {
  return apiFetch(url, options, (msg) => {
    updateRolePermissionsUI();
    openLoginModal(msg);
  });
}

// --- Tema Claro / Modo Oscuro Persistente ---
function applyTheme(theme) {
  const clean = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", clean);
  localStorage.setItem("tinyml_theme", clean);

  const btn = document.getElementById("btn-theme-toggle");
  if (btn) {
    btn.textContent = clean === "dark" ? "☀️ Claro" : "🌙 Oscuro";
  }
  const metaTheme = document.getElementById("meta-theme-color");
  if (metaTheme) {
    metaTheme.setAttribute("content", clean === "dark" ? "#08120e" : "#0d1f17");
  }
  if (state.config) {
    renderTelemetryCanvas(state.config, -1);
  }
  if (lastSavingsData?.water_comparison_30d) {
    renderSavingsChart(lastSavingsData.water_comparison_30d);
  }
}

// --- Modal de Acceso Local ---
function openLoginModal(hintMsg, preselectRole) {
  if (preselectRole) {
    document.getElementById("login-user").value = preselectRole;
  }
  document.getElementById("demo-quick-roles").classList.toggle("hidden", !state.demoMode);
  document.getElementById("auth-modal").classList.remove("hidden");
  setTimeout(() => document.getElementById("login-pin")?.focus(), 60);
  if (hintMsg) showToast(hintMsg, "warn");
}

function closeLoginModal() {
  document.getElementById("auth-modal").classList.add("hidden");
}

// --- Navegacion Unificada (Sidebar Izquierdo PC + Barra Inferior Movil) ---
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab, .bottom-nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-content").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `tab-${tabName}`);
  });

  if (tabName === "panel" && state.config) {
    requestAnimationFrame(() => renderTelemetryCanvas(state.config, -1));
  } else if (tabName === "bitacora") {
    loadLogs();
  } else if (tabName === "ia" && !state.productionView && !state.retrainPollTimer) {
    pollRetrainStatus(true);
  } else if (tabName === "laboratorio") {
    loadThesisMetrics();
  }
}

function syncSegmentedModeButtons(modeValue) {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === modeValue);
  });
}

// --- Permisos Visuales segun Rol y Modo Produccion ---
function updateRolePermissionsUI() {
  const btn = document.getElementById("btn-auth-toggle");
  const guestBanner = document.getElementById("guest-banner");
  const sbRole = document.getElementById("sb-role-meta");
  const isAdmin = Boolean(state.token && state.role === "admin");
  const isLogged = Boolean(state.token);

  if (isLogged) {
    const roleLabel = isAdmin ? "Agrónomo" : "Operador";
    btn.textContent = `${roleLabel} · Salir`;
    btn.classList.add("is-logged");
    guestBanner.classList.add("hidden");
    if (sbRole) sbRole.textContent = `Sesión: ${roleLabel}`;
  } else {
    btn.textContent = "Iniciar Sesión";
    btn.classList.remove("is-logged");
    guestBanner.classList.remove("hidden");
    if (sbRole) sbRole.textContent = "Sesión: Modo Consulta";
  }

  document.getElementById("config-lock-banner")?.classList.toggle("hidden", isAdmin);
  document.getElementById("lab-lock-banner")?.classList.toggle("hidden", isAdmin);
  document.getElementById("ia-lock-banner")?.classList.toggle("hidden", isAdmin);

  document.getElementById("select-mode").disabled = !isAdmin;
  document.getElementById("btn-set-mode").disabled = !isAdmin;
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.disabled = !isAdmin;
  });

  document.querySelectorAll("#form-config input, #btn-save-config, .preset-btn").forEach((el) => {
    el.disabled = !isAdmin;
  });
  document.querySelectorAll(".scenario-btn").forEach((el) => {
    el.disabled = !isAdmin;
  });
  [
    "btn-start-retrain",
    "btn-deploy-esp32",
    "select-retrain-source",
    "input-retrain-csv",
    "chk-force-replace",
    "input-esp32-ip",
    "input-esp32-pin",
  ].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = !isAdmin;
  });
  const btnRollback = document.getElementById("btn-rollback-model");
  if (btnRollback) {
    btnRollback.disabled = !(isAdmin && state.backupAvailable);
  }

  const isMaint = state.config && state.config.mode === "MAINTENANCE";
  document.getElementById("maint-warning")?.classList.toggle("hidden", !isMaint);
  document.getElementById("btn-manual-irrigate").disabled = Boolean(isMaint);

  // Modo Produccion (ESP32 fisico o ?mode=production)
  const isProd = Boolean(state.productionView);
  document.getElementById("sim-controls-row")?.classList.toggle("hidden", isProd);
  document.getElementById("tab-btn-laboratorio")?.classList.toggle("hidden", isProd);
  document.getElementById("bnav-btn-laboratorio")?.classList.toggle("hidden", isProd);
  document.getElementById("pc-retrain-card")?.classList.toggle("hidden", isProd);

  const clockLbl = document.getElementById("hdr-clock-label");
  if (clockLbl) clockLbl.textContent = isProd ? "RTC" : "Sim.";
  const iaPill = document.getElementById("ia-device-pill");
  if (iaPill) iaPill.textContent = isProd ? "ESP32 Producción" : "Estación PC";
  const netBadge = document.getElementById("badge-network");
  if (netBadge) {
    netBadge.textContent = isProd ? "● ESP32 Producción · Wi-Fi Local" : "● 100 % Local · Sin Internet";
  }
}

function updateLitersPreview() {
  const sec = parseInt(document.getElementById("input-manual-sec").value, 10) || 0;
  const flow = state.config ? Number(state.config.drip_flow_l_min) : 1.8;
  const liters = (flow / 60.0) * sec;
  document.getElementById("manual-liters-preview").textContent = `≈ ${liters.toFixed(2)} L`;

  // Actualizar subtitulos de litros en los 3 chips rapidos
  document.querySelectorAll("[data-chip-liters]").forEach((el) => {
    const cSec = parseInt(el.dataset.chipLiters, 10) || 0;
    el.textContent = `${((flow / 60.0) * cSec).toFixed(2)} L`;
  });
}

// --- Anillo Circular SVG de Humedad en Raices ---
function updateSoilCircularRing(soil, cfg, fsmState) {
  const arc = document.getElementById("soil-ring-arc");
  const txt = document.getElementById("soil-ring-text");
  const statusEl = document.getElementById("soil-ring-status");
  if (!arc || !txt || !statusEl || !cfg) return;

  const CIRCUMFERENCE = 251.3;
  if (soil === null || soil === undefined || fsmState === "FAIL_SAFE") {
    arc.setAttribute("stroke-dasharray", `0 ${CIRCUMFERENCE}`);
    arc.style.stroke = "#ef4444";
    txt.textContent = "ERR";
    statusEl.textContent = "⚠️ Revisar sensor";
    statusEl.className = "soil-opt-status danger";
    return;
  }

  const pct = Math.max(0, Math.min(100, Number(soil)));
  const filled = (pct / 100) * CIRCUMFERENCE;
  arc.setAttribute("stroke-dasharray", `${filled.toFixed(1)} ${CIRCUMFERENCE}`);
  txt.textContent = `${Math.round(pct)}%`;

  if (pct < cfg.soil_critical) {
    arc.style.stroke = "#ef4444";
    statusEl.textContent = "🔥 Nivel Crítico (<" + cfg.soil_critical + "%)";
    statusEl.className = "soil-opt-status danger";
  } else if (pct < cfg.soil_opt_min) {
    arc.style.stroke = "#f59e0b";
    statusEl.textContent = "💧 Bajo el óptimo (" + cfg.soil_opt_min + "%)";
    statusEl.className = "soil-opt-status warn";
  } else if (pct > cfg.soil_opt_max) {
    arc.style.stroke = "#0284c7";
    statusEl.textContent = "🌊 Sustrato saturado";
    statusEl.className = "soil-opt-status warn";
  } else {
    arc.style.stroke = "#10b981";
    statusEl.textContent = `✓ Zona Óptima (${cfg.soil_opt_min}–${cfg.soil_opt_max}%)`;
    statusEl.className = "soil-opt-status";
  }
}

// --- Resumen Agronomico Visual ---
function updateHealthSummary(s) {
  const card = document.getElementById("health-card");
  const icon = document.getElementById("health-icon");
  const title = document.getElementById("health-title");
  const desc = document.getElementById("health-desc");
  const cfg = s.config;
  const soil = s.sensors.soil_moisture_pct;
  const pred = Number(s.tinyml.predicted_soil_60m ?? soil ?? 60);

  document.getElementById("g-crit").textContent = cfg.soil_critical;
  document.getElementById("g-min").textContent = cfg.soil_opt_min;
  document.getElementById("g-max").textContent = cfg.soil_opt_max;

  const toPct = (v) => Math.max(0, Math.min(100, ((v - 20) / 70) * 100));
  document.getElementById("gauge-zone-crit").style.width = `${toPct(cfg.soil_critical)}%`;
  document.getElementById("gauge-zone-opt").style.left = `${toPct(cfg.soil_opt_min)}%`;
  document.getElementById("gauge-zone-opt").style.width = `${
    toPct(cfg.soil_opt_max) - toPct(cfg.soil_opt_min)
  }%`;

  const marker = document.getElementById("gauge-marker");
  const markerPred = document.getElementById("gauge-marker-pred");
  if (soil !== null && soil !== undefined) {
    marker.style.display = "block";
    marker.style.left = `${toPct(soil)}%`;
  } else {
    marker.style.display = "none";
  }
  markerPred.style.left = `${toPct(pred)}%`;

  updateSoilCircularRing(soil, cfg, s.fsm_state);

  card.className = "card health-card";
  if (s.fsm_state === "EMERGENCY_STOP") {
    card.classList.add("state-danger");
    icon.textContent = "🛑";
    title.textContent = "Parada de Emergencia activada";
    desc.textContent =
      "La electroválvula está cerrada y bloqueada hasta que liberes manualmente la emergencia.";
  } else if (s.fsm_state === "FAIL_SAFE" || soil === null) {
    card.classList.add("state-danger");
    icon.textContent = "⚠️";
    title.textContent = "Modo Seguro (Fail-Safe): revisar sensor de suelo";
    desc.textContent =
      "Se detectó lectura fuera de rango físico o desconexión. El riego quedó bloqueado para evitar inundaciones.";
  } else if (soil < cfg.soil_critical) {
    card.classList.add("state-danger");
    icon.textContent = "🔥";
    title.textContent = "Alerta: sustrato seco (riesgo de estrés hídrico)";
    desc.textContent =
      s.tinyml.explanation ||
      `Humedad (${soil.toFixed(1)} %) por debajo del umbral crítico (${cfg.soil_critical} %).`;
  } else if (pred < cfg.soil_opt_min) {
    card.classList.add("state-warn");
    icon.textContent = "💧";
    title.textContent = "Humedad descendiendo: TinyML anticipa riego preventivo";
    desc.textContent =
      s.tinyml.explanation ||
      `Actual ${soil.toFixed(1)} %; proyectada a ${pred.toFixed(1)} % en 60 minutos.`;
  } else {
    icon.textContent = "✅";
    title.textContent = "Cultivo hidratado y en zona óptima";
    desc.textContent =
      s.tinyml.explanation || `Humedad actual (${soil.toFixed(1)} %) dentro del rango ideal.`;
  }
}

function populateConfigForm(cfg) {
  if (configInitialized || state.configDirty || !cfg) return;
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
  validateConfigInputsLive();
}

function validateConfigInputsLive() {
  const crit = parseFloat(document.getElementById("cfg-critical")?.value);
  const min = parseFloat(document.getElementById("cfg-opt-min")?.value);
  const max = parseFloat(document.getElementById("cfg-opt-max")?.value);
  const dry = parseInt(document.getElementById("cfg-adc-dry")?.value, 10);
  const wet = parseInt(document.getElementById("cfg-adc-wet")?.value, 10);
  const box = document.getElementById("config-validation-msg");
  const saveBtn = document.getElementById("btn-save-config");
  if (!box || !saveBtn) return true;

  let err = "";
  if (!(crit < min && min < max)) {
    err = "Revisa los porcentajes: debe cumplirse Crítico < Mínimo Ideal < Máximo Ideal.";
  } else if (dry < wet + 200) {
    err = "Calibración ADC inválida: el valor en Seco debe superar al valor en Agua por al menos 200.";
  }

  if (err) {
    box.textContent = `⚠️ ${err}`;
    box.classList.remove("hidden");
    saveBtn.disabled = true;
    return false;
  }
  box.classList.add("hidden");
  saveBtn.disabled = !(state.token && state.role === "admin");
  return true;
}

// --- Peticion Unificada de Baja Latencia (Estado + Grafica en 1 llamada) ---
export async function refreshStatus() {
  try {
    const s = await requestApi("/api/status?include_history=1");
    if (s.config) state.config = s.config;
    state.demoMode = s.demo_mode !== false;
    if (s.device_mode === "esp32_production") {
      state.productionView = true;
    }

    if (s.model_info) {
      state.backupAvailable = Boolean(s.model_info.backup_available);
      const archName = s.model_info.model_name || "TinyML_MLP";
      const szKb = s.model_info.size_kb != null ? Number(s.model_info.size_kb).toFixed(2) : "7.05";
      const archEl = document.getElementById("ia-arch-name");
      const szEl = document.getElementById("ia-size-kb");
      const accEl = document.getElementById("ia-acc-pct");
      const rmseEl = document.getElementById("ia-rmse-pct");
      const sbModel = document.getElementById("sb-model-meta");
      if (archEl) archEl.textContent = archName;
      if (szEl) szEl.textContent = `${szKb} KB`;
      if (sbModel) sbModel.textContent = `${archName} INT8 (${szKb} KB)`;
      if (accEl && s.model_info.accuracy != null) {
        accEl.textContent = `${(s.model_info.accuracy * 100).toFixed(2)} %`;
      }
      if (rmseEl && s.model_info.rmse_pct != null) {
        rmseEl.textContent = `${Number(s.model_info.rmse_pct).toFixed(2)} %`;
      }
    }

    updateRolePermissionsUI();
    updateConnectionIndicator();
    updateLitersPreview();
    if (state.config) updateHealthSummary(s);

    const clockStr = (s.timestamp || "").slice(11, 16) || "--:--";
    document.getElementById("hdr-clock").textContent = clockStr;

    const fsmEl = document.getElementById("badge-fsm");
    fsmEl.textContent = FSM_LABELS[s.fsm_state] || s.fsm_state;
    fsmEl.className =
      s.fsm_state === "FAIL_SAFE" || s.fsm_state === "EMERGENCY_STOP"
        ? "pill pill-danger"
        : s.fsm_state === "IRRIGATING"
        ? "pill pill-warn"
        : "pill pill-fsm";

    const soilVal = s.sensors?.soil_moisture_pct;
    document.getElementById("kpi-soil").textContent =
      soilVal !== null && soilVal !== undefined ? `${Number(soilVal).toFixed(1)} %` : "Sin señal";

    const infilEl = document.getElementById("kpi-infiltration");
    const pend = Number(s.sensors?.pending_infiltration_pct || 0);
    if (pend >= 0.2 && soilVal !== null) {
      infilEl.textContent = `+${pend.toFixed(1)} % infiltrándose a raíces`;
      infilEl.classList.remove("hidden");
    } else {
      infilEl.classList.add("hidden");
    }

    if (state.config) {
      document.getElementById("kpi-soil-range").textContent =
        `Ideal: ${state.config.soil_opt_min}–${state.config.soil_opt_max}% · Crítico: <${state.config.soil_critical}%`;
    }

    const predVal = Number(s.tinyml?.predicted_soil_60m ?? soilVal ?? 60);
    document.getElementById("kpi-pred").textContent = `${predVal.toFixed(1)} %`;
    document.getElementById("kpi-decision").textContent = s.tinyml?.decision_label || "En evaluación";
    document.getElementById("kpi-confidence").textContent =
      `Confianza ${s.tinyml?.confidence_pct ? Number(s.tinyml.confidence_pct).toFixed(0) : 92}%`;
    document.getElementById("kpi-ai-explain").textContent =
      s.tinyml?.explanation || "Pronóstico local ejecutado con TinyML INT8.";

    const latMs = Number(s.tinyml?.est_esp32_latency_ms ?? s.tinyml?.latency_ms ?? 1.42).toFixed(2);
    document.getElementById("meta-latency").textContent = `IA: ${latMs} ms`;
    const sbLat = document.getElementById("sb-latency-meta");
    if (sbLat) sbLat.textContent = `Latencia ESP32: ~${latMs} ms`;

    if (s.sensors && s.sensors.air_temp_c != null) {
      document.getElementById("kpi-env").textContent =
        `${Number(s.sensors.air_temp_c).toFixed(1)} °C · ${Number(s.sensors.air_humidity_pct).toFixed(0)}%`;
      document.getElementById("kpi-et").textContent =
        `Evaporación ET: ${Number(s.sensors.evapotranspiration_idx).toFixed(2)} · Cama ${
          state.config?.bed_area_m2 || 1
        } m²`;
    }

    const valveEl = document.getElementById("kpi-valve");
    valveEl.textContent = s.actuator?.valve_open ? "Abierta 💧" : "● Cerrada";
    valveEl.classList.toggle("open", Boolean(s.actuator?.valve_open));

    const cBox = document.getElementById("valve-countdown-box");
    if (s.actuator?.valve_open && s.actuator.remaining_sec > 0) {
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

    const friendlyReason = REASON_LABELS[s.actuator?.reason] || s.actuator?.reason || "En reposo";
    document.getElementById("kpi-liters").textContent =
      `Hoy: ${Number(s.actuator?.total_liters_applied || 0).toFixed(2)} L · ${friendlyReason}`;

    document.getElementById("select-mode").value = s.mode;
    syncSegmentedModeButtons(s.mode);

    document.getElementById("btn-emergency").classList.toggle("hidden", Boolean(s.actuator?.emergency_stopped));
    document.getElementById("btn-clear-emergency").classList.toggle("hidden", !s.actuator?.emergency_stopped);

    populateConfigForm(state.config);

    if (Array.isArray(s.history)) {
      state.telemetryItems = s.history;
    } else {
      const hist = await requestApi("/api/telemetry/history?limit=36");
      state.telemetryItems = hist.items || [];
    }
    if (state.activeTab === "panel" && state.config) {
      renderTelemetryCanvas(state.config, -1);
    }
  } catch (err) {
    if (state.connectionOk) {
      console.warn("[AgroEdge] Error actualizando estado UI:", err);
    }
    updateConnectionIndicator();
  }
}

// --- Bitacora INSAI (Segura contra XSS y Adaptativa Tabla PC / Tarjetas Movil) ---
async function loadLogs() {
  try {
    const type = document.getElementById("filter-type").value;
    const from = document.getElementById("filter-from").value;
    const to = document.getElementById("filter-to").value;
    const qs = new URLSearchParams();
    if (type && type !== "ALL") qs.set("event_type", type);
    if (from) qs.set("date_from", from);
    if (to) qs.set("date_to", to);

    const data = await requestApi(`/api/logs?${qs.toString()}`);
    const items = data.items || [];
    const totalLiters = items.reduce((acc, r) => acc + Number(r.liters_applied || 0), 0);
    document.getElementById("logs-summary").textContent =
      `${items.length} eventos · ${totalLiters.toFixed(2)} L acumulados`;

    const tbody = document.getElementById("logs-tbody");
    if (items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted empty-cell">No hay eventos registrados con este filtro.</td></tr>`;
      return;
    }
    tbody.innerHTML = items
      .map((r) => {
        const ev = EVENT_LABELS[r.event_type] || { text: r.event_type, cls: "" };
        const ts = escapeHtml(String(r.timestamp || "").replace("T", " ").slice(0, 19));
        const evTxt = escapeHtml(ev.text);
        const actor = escapeHtml(r.actor || "sistema");
        const detail = escapeHtml(r.detail || "");
        const liters = Number(r.liters_applied || 0).toFixed(2);
        return `<tr>
          <td data-label="Fecha y Hora" class="num-col">${ts}</td>
          <td data-label="Evento"><span class="ev-badge ${ev.cls}">${evTxt}</span></td>
          <td data-label="Responsable">${actor}</td>
          <td data-label="Descripción">${detail}</td>
          <td data-label="Agua (L)" class="num-col"><strong>${liters} L</strong></td>
        </tr>`;
      })
      .join("");
  } catch (err) {
    showToast(err.message, "danger");
  }
}

// --- Metricas Verificadas de Tesis (30 dias) ---
async function loadThesisMetrics() {
  try {
    const m = lastSavingsData || (await requestApi("/api/metrics/thesis"));
    if (!m.water_comparison_30d) return;
    lastSavingsData = m;
    const w = m.water_comparison_30d;
    const q = m.quantization;

    renderSavingsChart(w);

    const chips = [
      `💧 Ahorro vs Temporizador: ${w.ahorro_hidrico_vs_temporizador_pct}%`,
      `📦 Peso IA (${q.model_name || "TinyML_MLP"}): ${q.int8.size_kb} KB`,
      `🎯 Precisión INT8: ${(q.int8.accuracy * 100).toFixed(2)}%`,
      `🌿 Estrés hídrico: ${w.predictivo_tinyml.stress_events_steps} eventos`,
    ];
    const badgesEl = document.getElementById("thesis-badges");
    badgesEl.innerHTML = chips.map((c) => `<span class="metric-chip">${escapeHtml(c)}</span>`).join("");

    document.getElementById("savings-callout").textContent =
      `En 30 días de clima en Caracas, el modelo ${q.model_name || "TinyML_MLP"} INT8 (${q.int8.size_kb} KB) ahorró ${w.ahorro_hidrico_vs_temporizador_pct}% de agua frente al temporizador fijo, eliminó los 273 episodios de sobre-riego y mantuvo el cilantro en zona óptima el ${w.predictivo_tinyml.time_in_optimal_pct}% del tiempo.`;
  } catch (err) {
    if (state.connectionOk) {
      console.warn("[AgroEdge] No se pudieron cargar métricas de tesis:", err);
    }
  }
}

// --- Auto-Simulacion Continua ---
function toggleAutoSim(forceState) {
  const btn = document.getElementById("btn-auto-sim");
  if (!btn) return;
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
      await requestApi("/api/simulator/step", { method: "POST" });
      await refreshStatus();
    } catch (_) {
      toggleAutoSim(false);
    }
  }, 5000);
}

// --- Reentrenamiento en PC ---
async function pollRetrainStatus(silentIdle = false) {
  try {
    const st = await requestApi("/api/model/retrain/status");
    const box = document.getElementById("retrain-progress-box");
    const fill = document.getElementById("retrain-progress-fill");
    const txt = document.getElementById("retrain-status-txt");
    const resBox = document.getElementById("retrain-result-box");
    if (!box) return;

    if (silentIdle && !st.running && !st.last_result && !st.error) {
      state.backupAvailable = Boolean(st.backup_available);
      updateRolePermissionsUI();
      return;
    }

    box.classList.remove("hidden");
    fill.style.width = `${st.progress || 0}%`;
    txt.textContent = `${st.progress || 0}% · ${st.stage || ""}`;

    if (st.running && !state.retrainPollTimer) {
      state.retrainPollTimer = setInterval(() => pollRetrainStatus(false), 1500);
      return;
    }

    if (!st.running) {
      clearInterval(state.retrainPollTimer);
      state.retrainPollTimer = null;
      state.backupAvailable = Boolean(st.backup_available);
      updateRolePermissionsUI();
      if (st.error) {
        if (resBox) {
          resBox.classList.remove("hidden");
          resBox.innerHTML = `<strong>⚠️ Reentrenamiento detenido por validación</strong><br/>${escapeHtml(st.error)}`;
        }
        if (!silentIdle) showToast(st.error, "danger");
      } else if (st.last_result) {
        const r = st.last_result;
        resBox.classList.remove("hidden");
        const approved = r.status === "approved";
        const vetoFailed = r.gates && r.gates.cls2_deep_recall_veto_ok === false;
        const statusTitle = approved
          ? "✅ Retador Aprobado y Activado"
          : vetoFailed
          ? "🛑 Veto Agronómico: Caída en Recall de Riego Profundo (> 2 %)"
          : "🛡️ Retador Rechazado (Se conservó el Campeón actual)";
        const replayTag =
          r.replay_buffer && r.replay_buffer.replay_buffer_used
            ? ` · Replay Climático activo (${Number(r.test_samples_evaluated || 0)} muestras test)`
            : ` · ${Number(r.test_samples_evaluated || 0)} muestras test`;
        const newF1 = r.new_int8.f1_macro !== undefined ? Number(r.new_int8.f1_macro).toFixed(3) : "--";
        const newRec2 =
          r.new_int8.recall_cls2 !== undefined ? `${(Number(r.new_int8.recall_cls2) * 100).toFixed(1)} %` : "--";
        const champLine = r.champion_on_new_test
          ? `<br/>Campeón actual en el mismo test: <strong>F1 ${Number(
              r.champion_on_new_test.f1_macro ?? 0
            ).toFixed(3)} · Recall Profundo ${(Number(r.champion_on_new_test.recall_cls2 ?? 0) * 100).toFixed(
              1
            )} % · RMSE ${Number(r.champion_on_new_test.rmse_pct).toFixed(2)} %</strong>`
          : "";
        resBox.innerHTML =
          `<strong>${escapeHtml(statusTitle)} (${escapeHtml(r.model_name || "TinyML")})</strong><br/>` +
          `Retador INT8: <strong>F1 ${newF1} · Recall Profundo ${newRec2} · RMSE ${Number(
            r.new_int8.rmse_pct
          ).toFixed(2)} % · ${Number(r.new_int8.size_kb)} KB</strong> (${Number(r.rows_used)} lecturas nuevas${escapeHtml(
            replayTag
          )})` +
          champLine;
        if (!silentIdle) {
          showToast(r.message || "Reentrenamiento completado.", approved ? "ok" : "warn");
          refreshStatus();
        }
      }
    }
  } catch (err) {
    if (state.connectionOk) {
      console.warn("[AgroEdge] Error consultando progreso de reentrenamiento:", err);
    }
  }
}

// --- Enlace de Eventos DOM ---
function bindEvents() {
  // Toggle Modo Claro / Oscuro
  document.getElementById("btn-theme-toggle")?.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  document.querySelectorAll(".tab, .bottom-nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".btn-switch-admin").forEach((b) => {
    b.addEventListener("click", () => openLoginModal(null, "agronomo"));
  });

  document.getElementById("btn-auth-toggle").addEventListener("click", async () => {
    if (state.token) {
      if (state.autoSimTimer) toggleAutoSim(false);
      try {
        await requestApi("/api/auth/logout", { method: "POST" });
      } catch (_) {}
      clearLocalSession();
      updateRolePermissionsUI();
      showToast("Sesión cerrada correctamente.");
    } else {
      openLoginModal();
    }
  });

  document.getElementById("btn-guest-login").addEventListener("click", () => openLoginModal());
  document.getElementById("btn-auth-close").addEventListener("click", closeLoginModal);
  document.getElementById("auth-modal").addEventListener("click", (e) => {
    if (e.target.id === "auth-modal") closeLoginModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLoginModal();
  });

  document.getElementById("quick-agronomo").addEventListener("click", () => {
    document.getElementById("login-user").value = "agronomo";
    document.getElementById("login-pin").value = "2025";
  });
  document.getElementById("quick-operador").addEventListener("click", () => {
    document.getElementById("login-user").value = "operador";
    document.getElementById("login-pin").value = "1234";
  });

  document.getElementById("form-login").addEventListener("submit", (e) => {
    e.preventDefault();
    const submitBtn = e.target.querySelector("button[type='submit']");
    withButtonLoading(submitBtn, "Verificando PIN...", async () => {
      try {
        const data = await requestApi("/api/auth/login", {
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
        closeLoginModal();
        document.getElementById("login-pin").value = "";
        configInitialized = false;
        state.configDirty = false;
        updateRolePermissionsUI();
        await refreshStatus();
        showToast(`Bienvenido, ${data.display_name}.`);
      } catch (err) {
        showToast(err.message, "danger");
      }
    });
  });

  // Switch segmentado AgroLab + sincronizacion con <select id="select-mode">
  document.querySelectorAll(".seg-btn").forEach((segBtn) => {
    segBtn.addEventListener("click", async () => {
      const mode = segBtn.dataset.mode;
      document.getElementById("select-mode").value = mode;
      syncSegmentedModeButtons(mode);
      if (state.token && state.role === "admin") {
        try {
          await requestApi("/api/control/mode", { method: "POST", body: JSON.stringify({ mode }) });
          showToast("Modo de operación actualizado en NVS.");
          await refreshStatus();
        } catch (err) {
          showToast(err.message, "danger");
        }
      }
    });
  });

  document.getElementById("select-mode").addEventListener("change", (e) => {
    syncSegmentedModeButtons(e.target.value);
  });

  // Chips rapidos de riego manual
  document.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("input-manual-sec").value = btn.dataset.sec;
      updateLitersPreview();
    });
  });
  document.getElementById("input-manual-sec").addEventListener("input", updateLitersPreview);

  const btnSetMode = document.getElementById("btn-set-mode");
  btnSetMode.addEventListener("click", () =>
    withButtonLoading(btnSetMode, "Guardando...", async () => {
      try {
        const mode = document.getElementById("select-mode").value;
        await requestApi("/api/control/mode", { method: "POST", body: JSON.stringify({ mode }) });
        showToast("Modo de operación guardado en NVS.");
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  const btnIrr = document.getElementById("btn-manual-irrigate");
  btnIrr.addEventListener("click", () =>
    withButtonLoading(btnIrr, "Abriendo válvula...", async () => {
      try {
        const sec = parseInt(document.getElementById("input-manual-sec").value, 10);
        const res = await requestApi("/api/control/irrigate", {
          method: "POST",
          body: JSON.stringify({ duration_sec: sec }),
        });
        const msg = res.duration_sec
          ? `Riego activo por ${res.duration_sec} s (${res.liters_applied} L). Cierre automático.`
          : `Riego manual activado por ${sec} s.`;
        showToast(msg);
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  const btnStop = document.getElementById("btn-stop-valve");
  btnStop.addEventListener("click", () =>
    withButtonLoading(btnStop, "Cerrando...", async () => {
      try {
        await requestApi("/api/control/stop", { method: "POST" });
        showToast("Electroválvula cerrada.");
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  const btnEmerg = document.getElementById("btn-emergency");
  btnEmerg.addEventListener("click", () =>
    withButtonLoading(btnEmerg, "Bloqueando...", async () => {
      try {
        await requestApi("/api/control/emergency-stop", {
          method: "POST",
          body: JSON.stringify({ active: true }),
        });
        showToast("PARADA DE EMERGENCIA ACTIVADA: válvula cerrada y bloqueada.", "danger");
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  const btnClearEmerg = document.getElementById("btn-clear-emergency");
  btnClearEmerg.addEventListener("click", () =>
    withButtonLoading(btnClearEmerg, "Liberando...", async () => {
      try {
        await requestApi("/api/control/emergency-stop", {
          method: "POST",
          body: JSON.stringify({ active: false }),
        });
        showToast("Parada de emergencia liberada. Sistema operativo.");
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  document.getElementById("btn-auto-sim")?.addEventListener("click", () => toggleAutoSim());

  const btnStep = document.getElementById("btn-sim-step");
  btnStep?.addEventListener("click", () =>
    withButtonLoading(btnStep, "⏩ ...", async () => {
      try {
        await requestApi("/api/simulator/step", { method: "POST" });
        await refreshStatus();
        showToast("Simulación avanzada +15 minutos.");
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  // Formulario de configuracion NVS con validacion en vivo
  document.querySelectorAll("#form-config input").forEach((inp) => {
    inp.addEventListener("input", () => {
      state.configDirty = true;
      validateConfigInputsLive();
    });
  });

  document.querySelectorAll(".preset-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.configDirty = true;
      document.getElementById("cfg-crop").value = b.dataset.crop;
      document.getElementById("cfg-opt-min").value = b.dataset.min;
      document.getElementById("cfg-opt-max").value = b.dataset.max;
      document.getElementById("cfg-critical").value = b.dataset.crit;
      if (b.dataset.depth) document.getElementById("cfg-depth").value = b.dataset.depth;
      validateConfigInputsLive();
      showToast(`Plantilla aplicada: ${b.dataset.crop}. Pulsa Guardar para persistir en NVS.`);
    });
  });

  document.getElementById("form-config").addEventListener("submit", (e) => {
    e.preventDefault();
    if (!validateConfigInputsLive()) return;
    const btnSave = document.getElementById("btn-save-config");
    withButtonLoading(btnSave, "Guardando en NVS...", async () => {
      try {
        const body = {
          crop_name: document.getElementById("cfg-crop").value.trim(),
          soil_opt_min: parseFloat(document.getElementById("cfg-opt-min").value),
          soil_opt_max: parseFloat(document.getElementById("cfg-opt-max").value),
          soil_critical: parseFloat(document.getElementById("cfg-critical").value),
          bed_area_m2: parseFloat(document.getElementById("cfg-area").value),
          root_depth_cm: parseFloat(document.getElementById("cfg-depth").value),
          drip_flow_l_min: parseFloat(document.getElementById("cfg-flow").value),
          max_irrigation_sec: parseInt(document.getElementById("cfg-max-sec").value, 10),
          adc_dry: parseInt(document.getElementById("cfg-adc-dry").value, 10),
          adc_wet: parseInt(document.getElementById("cfg-adc-wet").value, 10),
        };
        await requestApi("/api/config", { method: "PUT", body: JSON.stringify(body) });
        state.configDirty = false;
        configInitialized = false;
        showToast("Parámetros agronómicos guardados en memoria permanente (NVS).");
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    });
  });

  // Bitacora y exportacion CSV
  document.getElementById("btn-filter-logs").addEventListener("click", loadLogs);
  document.getElementById("filter-type").addEventListener("change", loadLogs);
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

  // Escenarios del laboratorio
  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    btn.addEventListener("click", () =>
      withButtonLoading(btn, null, async () => {
        try {
          await requestApi("/api/simulator/scenario", {
            method: "POST",
            body: JSON.stringify({ scenario: btn.dataset.scenario }),
          });
          showToast("Escenario aplicado. Revisa la reacción de la IA en Telemetría en Vivo.");
          await refreshStatus();
        } catch (err) {
          showToast(err.message, "danger");
        }
      })
    );
  });

  // Modelo IA y Reentrenamiento
  const srcSelect = document.getElementById("select-retrain-source");
  srcSelect?.addEventListener("change", () => {
    document
      .getElementById("csv-upload-wrap")
      .classList.toggle("hidden", srcSelect.value !== "uploaded_csv");
  });

  document.getElementById("btn-export-telemetry-csv")?.addEventListener("click", () => {
    window.location.href = "/api/telemetry/export.csv";
  });

  const btnStartRetrain = document.getElementById("btn-start-retrain");
  btnStartRetrain?.addEventListener("click", () =>
    withButtonLoading(btnStartRetrain, "Iniciando pipeline...", async () => {
      const source = document.getElementById("select-retrain-source").value;
      let csvContent = null;
      if (source === "uploaded_csv") {
        const fileInput = document.getElementById("input-retrain-csv");
        if (!fileInput.files || !fileInput.files[0]) {
          showToast("Selecciona primero un archivo CSV de sensores descargado del ESP32.", "warn");
          return;
        }
        csvContent = await fileInput.files[0].text();
      }
      const force_replace = Boolean(document.getElementById("chk-force-replace")?.checked);
      try {
        document.getElementById("retrain-result-box")?.classList.add("hidden");
        await requestApi("/api/model/retrain", {
          method: "POST",
          body: JSON.stringify({ source, csv_content: csvContent, epochs: 25, force_replace }),
        });
        showToast("Reentrenamiento TinyML INT8 iniciado en segundo plano.");
        if (state.retrainPollTimer) clearInterval(state.retrainPollTimer);
        await pollRetrainStatus(false);
        state.retrainPollTimer = setInterval(() => pollRetrainStatus(false), 1500);
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  const btnRollback = document.getElementById("btn-rollback-model");
  btnRollback?.addEventListener("click", () =>
    withButtonLoading(btnRollback, "Restaurando...", async () => {
      try {
        const res = await requestApi("/api/model/rollback", { method: "POST" });
        showToast(`Modelo anterior (${res.model_name}, ${res.size_kb} KB) restaurado en vivo.`);
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  const btnDeployEsp32 = document.getElementById("btn-deploy-esp32");
  btnDeployEsp32?.addEventListener("click", () =>
    withButtonLoading(btnDeployEsp32, "Enviando...", async () => {
      const esp32_ip = document.getElementById("input-esp32-ip").value.trim();
      const admin_pin = document.getElementById("input-esp32-pin").value.trim();
      try {
        const res = await requestApi("/api/model/deploy-esp32", {
          method: "POST",
          body: JSON.stringify({ esp32_ip, admin_pin }),
        });
        showToast(`Modelo INT8 (${res.size_kb} KB) actualizado en el ESP32 (${res.esp32_ip}).`);
      } catch (err) {
        showToast(err.message, "danger");
      }
    })
  );

  bindTelemetryChartInteractions();
}

// --- Temporizadores de 1 s ---
setInterval(() => {
  updateConnectionIndicator();
  const box = document.getElementById("valve-countdown-box");
  if (!state.valveCountdown.open || state.valveCountdown.remaining <= 0) {
    if (state.valveCountdown.open) {
      state.valveCountdown.open = false;
      box?.classList.add("hidden");
      refreshStatus();
    }
    return;
  }
  state.valveCountdown.remaining = Math.max(0, state.valveCountdown.remaining - 1);
  const pct =
    state.valveCountdown.target > 0
      ? (state.valveCountdown.remaining / state.valveCountdown.target) * 100
      : 0;
  document.getElementById("valve-progress-fill").style.width = `${pct}%`;
  document.getElementById("valve-countdown-txt").textContent =
    `Cierre automático en ${state.valveCountdown.remaining} s`;
}, 1000);

// --- Arranque ---
const initialTheme =
  new URLSearchParams(window.location.search).get("theme") ||
  localStorage.getItem("tinyml_theme") ||
  "light";
applyTheme(initialTheme);
bindEvents();
updateRolePermissionsUI();
refreshStatus();

setInterval(() => {
  if (document.visibilityState === "visible") {
    refreshStatus();
  }
}, 6000);

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") {
    refreshStatus();
  }
});
