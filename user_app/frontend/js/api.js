// Cliente HTTP local con timeout, control de sesion y deteccion de conectividad LAN/AP
import { state, clearLocalSession } from "./state.js";

const DEFAULT_TIMEOUT_MS = 7500;

export async function apiFetch(url, options = {}, onUnauthorized = null) {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs || DEFAULT_TIMEOUT_MS;
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.token) {
    headers["Authorization"] = `Bearer ${state.token}`;
  }

  try {
    const res = await fetch(url, {
      ...options,
      headers,
      signal: controller.signal,
    });
    clearTimeout(timer);

    state.connectionOk = true;
    state.lastSyncMs = Date.now();

    if (!res.ok) {
      let detail = `Error (${res.status})`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch (_) {}

      if (res.status === 401 && !url.includes("/api/auth/login")) {
        clearLocalSession();
        if (onUnauthorized) onUnauthorized("Inicia sesión local para realizar esta acción.");
      }
      throw new Error(detail);
    }
    return await res.json();
  } catch (err) {
    clearTimeout(timer);
    if (err.name === "AbortError" || err instanceof TypeError) {
      state.connectionOk = false;
      throw new Error("Sin respuesta del controlador local. Verifica la conexión Wi-Fi del invernadero.");
    }
    throw err;
  }
}
