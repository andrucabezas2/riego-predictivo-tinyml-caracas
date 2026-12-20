// Motor de graficos Canvas 2D con nitidez Retina/HiDPI y paleta adaptativa Claro / Oscuro
import { state } from "./state.js";
import { escapeHtml } from "./ui.js";

function isDarkMode() {
  return document.documentElement.getAttribute("data-theme") === "dark";
}

function setupHiDPICanvas(canvas, minCssHeight = 240) {
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.floor(rect.width || canvas.clientWidth || 560));
  const cssH = Math.max(195, minCssHeight);

  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
    canvas.style.height = `${cssH}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

export function renderTelemetryCanvas(cfg, hoverIdx = -1) {
  const canvas = document.getElementById("chart-telemetry");
  if (!canvas || !cfg) return;
  const items = state.telemetryItems || [];
  const isCompact = window.innerWidth < 600;
  const dark = isDarkMode();
  const { ctx, w, h } = setupHiDPICanvas(canvas, isCompact ? 215 : 265);

  const palette = dark
    ? {
        optFill: "rgba(16, 185, 129, 0.12)",
        gridLine: "rgba(110, 231, 183, 0.12)",
        axisTxt: "#88a898",
        critLine: "#f87171",
        irrLine: "rgba(56, 189, 248, 0.32)",
        irrDot: "#38bdf8",
        areaTop: "rgba(74, 222, 128, 0.25)",
        areaBot: "rgba(74, 222, 128, 0.0)",
        realStroke: "#4ade80",
        predStroke: "#38bdf8",
        crosshair: "rgba(236, 253, 245, 0.35)",
      }
    : {
        optFill: "rgba(16, 185, 129, 0.13)",
        gridLine: "#e4ede8",
        axisTxt: "#566d61",
        critLine: "#ef4444",
        irrLine: "rgba(2, 132, 199, 0.28)",
        irrDot: "#0284c7",
        areaTop: "rgba(5, 150, 105, 0.20)",
        areaBot: "rgba(5, 150, 105, 0.01)",
        realStroke: "#0f291e",
        predStroke: "#ef4444",
        crosshair: "rgba(15, 41, 30, 0.32)",
      };

  ctx.clearRect(0, 0, w, h);

  const pad = { l: 40, r: 14, t: 16, b: 28 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const yMin = 25;
  const yMax = 85;
  const clampY = (v) => Math.max(yMin, Math.min(yMax, Number(v)));
  const mapY = (v) => pad.t + plotH - ((clampY(v) - yMin) / (yMax - yMin)) * plotH;
  const mapX = (i) => pad.l + (items.length > 1 ? (i / (items.length - 1)) * plotW : plotW / 2);

  // Franja optima del cultivo
  const yOptTop = mapY(cfg.soil_opt_max);
  const yOptBot = mapY(cfg.soil_opt_min);
  ctx.fillStyle = palette.optFill;
  ctx.fillRect(pad.l, yOptTop, plotW, yOptBot - yOptTop);

  // Lineas guia horizontales
  ctx.strokeStyle = palette.gridLine;
  ctx.lineWidth = 1;
  ctx.fillStyle = palette.axisTxt;
  ctx.font = "600 11px system-ui, -apple-system, sans-serif";
  [30, Math.round(cfg.soil_critical), Math.round(cfg.soil_opt_min), Math.round(cfg.soil_opt_max)].forEach((val) => {
    const y = mapY(val);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillText(`${val}%`, 5, y + 4);
  });

  // Umbral critico de estres hidrico
  ctx.strokeStyle = palette.critLine;
  ctx.lineWidth = 1.3;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, mapY(cfg.soil_critical));
  ctx.lineTo(w - pad.r, mapY(cfg.soil_critical));
  ctx.stroke();
  ctx.setLineDash([]);

  if (items.length < 2) {
    ctx.fillStyle = palette.axisTxt;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.fillText("Recopilando historial de telemetría...", pad.l + 16, pad.t + plotH / 2);
    return;
  }

  // Etiquetas horarias en eje X y marcas de riego aplicado
  const maxTicks = isCompact ? 4 : 6;
  const stepLabel = Math.max(1, Math.floor(items.length / maxTicks));
  items.forEach((p, i) => {
    const x = mapX(i);
    if (i % stepLabel === 0 || i === items.length - 1) {
      const hhmm = (p.timestamp || "").slice(11, 16);
      ctx.fillStyle = palette.axisTxt;
      ctx.font = "500 10.5px system-ui, sans-serif";
      ctx.fillText(hhmm, Math.min(w - 36, Math.max(pad.l - 8, x - 14)), h - 8);
    }
    if (p.valve_open === 1) {
      ctx.strokeStyle = palette.irrLine;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + plotH);
      ctx.stroke();

      ctx.fillStyle = palette.irrDot;
      ctx.beginPath();
      ctx.arc(x, pad.t + 6, 3.8, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Relleno degradado bajo humedad real
  const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + plotH);
  grad.addColorStop(0, palette.areaTop);
  grad.addColorStop(1, palette.areaBot);
  ctx.fillStyle = grad;
  ctx.beginPath();
  let firstX = null;
  let lastX = null;
  items.forEach((p, i) => {
    if (p.soil_moisture_pct === null) return;
    const x = mapX(i);
    const y = mapY(p.soil_moisture_pct);
    if (firstX === null) {
      firstX = x;
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
    lastX = x;
  });
  if (firstX !== null && lastX !== null) {
    ctx.lineTo(lastX, pad.t + plotH);
    ctx.lineTo(firstX, pad.t + plotH);
    ctx.closePath();
    ctx.fill();
  }

  // Linea humedad real
  ctx.strokeStyle = palette.realStroke;
  ctx.lineWidth = 2.6;
  ctx.lineJoin = "round";
  ctx.beginPath();
  let started = false;
  items.forEach((p, i) => {
    if (p.soil_moisture_pct === null) {
      started = false;
      return;
    }
    const x = mapX(i);
    const y = mapY(p.soil_moisture_pct);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();

  // Linea pronostico TinyML (+60m)
  ctx.strokeStyle = palette.predStroke;
  ctx.lineWidth = 2.1;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  items.forEach((p, i) => {
    const x = mapX(i);
    const y = mapY(p.predicted_soil_60m);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Punto resaltado al interactuar
  if (hoverIdx >= 0 && hoverIdx < items.length) {
    const p = items[hoverIdx];
    const x = mapX(hoverIdx);
    ctx.strokeStyle = palette.crosshair;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, pad.t + plotH);
    ctx.stroke();

    if (p.soil_moisture_pct !== null) {
      ctx.fillStyle = palette.realStroke;
      ctx.beginPath();
      ctx.arc(x, mapY(p.soil_moisture_pct), 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = palette.predStroke;
    ctx.beginPath();
    ctx.arc(x, mapY(p.predicted_soil_60m), 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function renderSavingsChart(waterComp) {
  const canvas = document.getElementById("chart-savings");
  if (!canvas || !waterComp) return;
  const dark = isDarkMode();
  const { ctx, w, h } = setupHiDPICanvas(canvas, 225);
  ctx.clearRect(0, 0, w, h);

  const labels = ["Temporizador Fijo", "Sensor Reactivo", "TinyML Predictivo"];
  const vals = [
    waterComp.temporizador_fijo.total_liters_m2,
    waterComp.reactivo_umbral.total_liters_m2,
    waterComp.predictivo_tinyml.total_liters_m2,
  ];
  const colors = dark ? ["#ef4444", "#f59e0b", "#10b981"] : ["#bc4749", "#e09f3e", "#059669"];
  const maxVal = Math.max(...vals) * 1.22;

  const colW = w / 3;
  const barW = Math.min(92, Math.max(54, colW * 0.56));
  const baseLine = h - 34;
  const maxBarH = h - 68;

  vals.forEach((v, i) => {
    const centerX = colW * i + colW / 2;
    const x = centerX - barW / 2;
    const barH = (v / maxVal) * maxBarH;
    const y = baseLine - barH;

    ctx.fillStyle = colors[i];
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, barW, barH, [8, 8, 0, 0]);
    else ctx.rect(x, y, barW, barH);
    ctx.fill();

    ctx.fillStyle = dark ? "#ecfdf5" : "#102019";
    ctx.font = "700 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`${v.toFixed(0)} L/m²`, centerX, y - 8);

    ctx.fillStyle = dark ? "#88a898" : "#566d61";
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.fillText(labels[i], centerX, h - 13);
  });
  ctx.textAlign = "start";
}

export function bindTelemetryChartInteractions() {
  const canvas = document.getElementById("chart-telemetry");
  const tip = document.getElementById("chart-tooltip");
  if (!canvas || !tip) return;

  function handlePointer(clientX) {
    const items = state.telemetryItems;
    if (!state.config || items.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const padL = 40;
    const padR = 14;
    const plotW = Math.max(10, rect.width - padL - padR);
    const ratio = Math.max(0, Math.min(1, (cx - padL) / plotW));
    const idx = Math.round(ratio * (items.length - 1));
    const p = items[idx];

    renderTelemetryCanvas(state.config, idx);

    const hhmm = escapeHtml((p.timestamp || "").slice(11, 16));
    const soilTxt = p.soil_moisture_pct !== null ? `${Number(p.soil_moisture_pct).toFixed(1)}%` : "Sin señal";
    const predTxt = `${Number(p.predicted_soil_60m).toFixed(1)}%`;
    const irrTxt = p.valve_open === 1 ? " · 💧 Riego activo" : "";
    tip.innerHTML =
      `<strong>Hora ${hhmm}</strong>${irrTxt}<br/>` +
      `Suelo: <strong>${soilTxt}</strong> · Pronóstico +1h: <strong>${predTxt}</strong><br/>` +
      `Clima: ${Number(p.air_temp_c).toFixed(1)} °C · ${Number(p.air_humidity_pct).toFixed(0)}% HR`;
    tip.classList.remove("hidden");

    const leftPx = Math.min(Math.max(8, rect.width - 215), Math.max(8, cx - 95));
    tip.style.left = `${leftPx}px`;
    tip.style.top = "10px";
  }

  canvas.addEventListener("mousemove", (e) => handlePointer(e.clientX));
  canvas.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches[0]) handlePointer(e.touches[0].clientX);
    },
    { passive: true }
  );
  canvas.addEventListener("mouseleave", () => {
    tip.classList.add("hidden");
    if (state.config) renderTelemetryCanvas(state.config, -1);
  });

  if ("ResizeObserver" in window) {
    let rafId = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        if (state.config) renderTelemetryCanvas(state.config, -1);
      });
    });
    ro.observe(canvas.parentElement || canvas);
  }
}
