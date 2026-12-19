// Motor de graficos Canvas 2D con nitidez Retina/HiDPI (devicePixelRatio) y redimensionamiento fluido
import { state } from "./state.js";
import { escapeHtml } from "./ui.js";

function setupHiDPICanvas(canvas, minCssHeight = 240) {
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.floor(rect.width || canvas.clientWidth || 540));
  const cssH = Math.max(190, minCssHeight);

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
  const { ctx, w, h } = setupHiDPICanvas(canvas, isCompact ? 215 : 255);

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
  ctx.fillStyle = "rgba(45, 106, 79, 0.13)";
  ctx.fillRect(pad.l, yOptTop, plotW, yOptBot - yOptTop);

  // Lineas guia horizontales
  ctx.strokeStyle = "#e5ede8";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#52635a";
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
  ctx.strokeStyle = "#dc2626";
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, mapY(cfg.soil_critical));
  ctx.lineTo(w - pad.r, mapY(cfg.soil_critical));
  ctx.stroke();
  ctx.setLineDash([]);

  if (items.length < 2) {
    ctx.fillStyle = "#52635a";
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
      ctx.fillStyle = "#52635a";
      ctx.font = "500 10.5px system-ui, sans-serif";
      ctx.fillText(hhmm, Math.min(w - 36, Math.max(pad.l - 8, x - 14)), h - 8);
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
      ctx.arc(x, pad.t + 6, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Relleno suave bajo humedad real
  const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + plotH);
  grad.addColorStop(0, "rgba(29, 53, 87, 0.16)");
  grad.addColorStop(1, "rgba(29, 53, 87, 0.01)");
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
  ctx.strokeStyle = "#1d3557";
  ctx.lineWidth = 2.4;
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
  ctx.strokeStyle = "#e63946";
  ctx.lineWidth = 2;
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

export function renderSavingsChart(waterComp) {
  const canvas = document.getElementById("chart-savings");
  if (!canvas || !waterComp) return;
  const { ctx, w, h } = setupHiDPICanvas(canvas, 220);
  ctx.clearRect(0, 0, w, h);

  const labels = ["Temporizador Fijo", "Sensor Reactivo", "TinyML Predictivo"];
  const vals = [
    waterComp.temporizador_fijo.total_liters_m2,
    waterComp.reactivo_umbral.total_liters_m2,
    waterComp.predictivo_tinyml.total_liters_m2,
  ];
  const colors = ["#bc4749", "#e09f3e", "#2d6a4f"];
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

    ctx.fillStyle = "#18241e";
    ctx.font = "700 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`${v.toFixed(0)} L/m²`, centerX, y - 8);

    ctx.fillStyle = "#475950";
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
