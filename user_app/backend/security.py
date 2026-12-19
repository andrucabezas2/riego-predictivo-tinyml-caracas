"""
security.py
===========
Autenticacion local sin nube, hashing criptografico PBKDF2-HMAC-SHA256,
control de sesiones con expiracion (TTL), proteccion contra fuerza bruta
(rate-limiting) y sanitizacion contra CSV Formula Injection.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from typing import Any, Optional

from fastapi import Depends, Header, HTTPException

SESSION_TTL_SECONDS = 8 * 3600  # 8 horas por turno operativo
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_WINDOW_SEC = 60
PBKDF2_ITERATIONS = 120_000


def hash_pin(pin: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return dk.hex()


def _build_user_store() -> dict[str, dict[str, Any]]:
    op_pin = os.getenv("TINYML_OPERADOR_PIN", "1234")
    adm_pin = os.getenv("TINYML_AGRONOMO_PIN", "2025")
    op_salt = secrets.token_bytes(16)
    adm_salt = secrets.token_bytes(16)
    return {
        "operador": {
            "salt": op_salt,
            "pin_hash": hash_pin(op_pin, op_salt),
            "role": "operador",
            "display_name": "Operador de Campo",
        },
        "agronomo": {
            "salt": adm_salt,
            "pin_hash": hash_pin(adm_pin, adm_salt),
            "role": "admin",
            "display_name": "Agrónomo / Administrador",
        },
    }


LOCAL_USERS: dict[str, dict[str, Any]] = _build_user_store()
ACTIVE_TOKENS: dict[str, dict[str, Any]] = {}
FAILED_LOGINS: dict[str, list[float]] = {}


def reset_security_state() -> None:
    """Limpia bloqueos temporales de login (util para aislamiento en pruebas)."""
    FAILED_LOGINS.clear()


def sanitize_csv_cell(value: Any) -> Any:
    """Previene CSV Formula Injection en Excel / LibreOffice Calc."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def extract_token(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Autenticación local requerida.")
    return authorization.replace("Bearer ", "", 1).strip()


def authenticate_local_user(username: str, pin: str, client_host: str) -> dict[str, Any]:
    u_key = username.strip().lower()
    rate_key = f"{client_host}:{u_key}"

    now = time.time()
    attempts = [t for t in FAILED_LOGINS.get(rate_key, []) if now - t < LOCKOUT_WINDOW_SEC]
    if len(attempts) >= MAX_LOGIN_ATTEMPTS:
        raise HTTPException(
            status_code=429,
            detail="Demasiados intentos fallidos. Espera 60 segundos antes de volver a intentar.",
        )

    user_rec = LOCAL_USERS.get(u_key)
    pin_ok = False
    if user_rec:
        candidate_hash = hash_pin(pin.strip(), user_rec["salt"])
        pin_ok = hmac.compare_digest(candidate_hash, user_rec["pin_hash"])

    if not user_rec or not pin_ok:
        attempts.append(now)
        FAILED_LOGINS[rate_key] = attempts
        raise HTTPException(status_code=401, detail="Usuario o PIN incorrecto.")

    FAILED_LOGINS.pop(rate_key, None)

    expired = [k for k, v in ACTIVE_TOKENS.items() if now > v["expires_at"]]
    for k in expired:
        ACTIVE_TOKENS.pop(k, None)

    token = secrets.token_hex(24)
    session = {
        "username": u_key,
        "role": user_rec["role"],
        "display_name": user_rec["display_name"],
        "expires_at": now + SESSION_TTL_SECONDS,
    }
    ACTIVE_TOKENS[token] = session
    return {
        "token": token,
        "username": u_key,
        "role": user_rec["role"],
        "display_name": user_rec["display_name"],
        "expires_in_sec": SESSION_TTL_SECONDS,
    }


def revoke_session_token(authorization: Optional[str]) -> Optional[dict[str, Any]]:
    token = extract_token(authorization)
    return ACTIVE_TOKENS.pop(token, None)


def get_current_user(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    token = extract_token(authorization)
    session = ACTIVE_TOKENS.get(token)
    if not session:
        raise HTTPException(status_code=401, detail="Sesión inválida o cerrada.")
    if time.time() > session["expires_at"]:
        ACTIVE_TOKENS.pop(token, None)
        raise HTTPException(status_code=401, detail="La sesión expiró. Inicia sesión nuevamente.")
    return session


def require_admin(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Permiso denegado: esta acción requiere rol Administrador / Agrónomo.",
        )
    return user
