// Utilidades de interfaz seguras contra XSS, notificaciones Toast sin salto de layout y estados de carga
import { state } from "./state.js";

const ESCAPE_MAP = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ESCAPE_MAP[ch]);
}

export function showToast(message, type = "ok") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  // Evitar apilar toasts identicos repetidos (ej. varios clics rapidos en +15 min)
  const lastToast = container.lastElementChild;
  if (lastToast && lastToast.dataset.msg === message) {
    return;
  }

  const toast = document.createElement("div");
  toast.dataset.msg = message;
  const variant = type === "danger" ? "toast-danger" : type === "warn" ? "toast-warn" : "toast-ok";
  const icon = type === "danger" ? "⚠️" : type === "warn" ? "ℹ️" : "✅";
  toast.className = `toast ${variant}`;

  const iconSpan = document.createElement("span");
  iconSpan.className = "toast-icon";
  iconSpan.textContent = icon;

  const textSpan = document.createElement("span");
  textSpan.className = "toast-text";
  textSpan.textContent = message;

  toast.appendChild(iconSpan);
  toast.appendChild(textSpan);
  container.appendChild(toast);

  // Mantener maximo 3 toasts visibles para limpieza visual
  while (container.children.length > 3) {
    container.removeChild(container.firstChild);
  }

  requestAnimationFrame(() => toast.classList.add("visible"));
  setTimeout(() => {
    toast.classList.remove("visible");
    setTimeout(() => toast.remove(), 240);
  }, 4200);
}

export async function withButtonLoading(btn, loadingText, asyncFn) {
  if (!btn || btn.dataset.busy === "1") return;
  const originalText = btn.textContent;
  const wasDisabled = btn.disabled;
  btn.dataset.busy = "1";
  btn.disabled = true;
  btn.classList.add("is-loading");
  if (loadingText) btn.textContent = loadingText;
  try {
    return await asyncFn();
  } finally {
    delete btn.dataset.busy;
    btn.classList.remove("is-loading");
    btn.textContent = originalText;
    btn.disabled = wasDisabled;
  }
}

export function updateConnectionIndicator() {
  const dot = document.getElementById("sync-dot");
  const txt = document.getElementById("sync-txt");
  if (!dot || !txt) return;

  if (!state.connectionOk) {
    dot.className = "sync-dot offline";
    txt.textContent = "Reconectando...";
    return;
  }
  if (!state.lastSyncMs) {
    dot.className = "sync-dot online";
    txt.textContent = "Conectando...";
    return;
  }
  const sec = Math.max(0, Math.floor((Date.now() - state.lastSyncMs) / 1000));
  dot.className = "sync-dot online";
  txt.textContent = sec <= 2 ? "En vivo" : `Hace ${sec} s`;
}
