"""Console login session auth (HMAC-signed stateless cookie).

This gate protects ONLY the web console / management endpoints. The tenant API
(``/query``, ``/ingest``) is intentionally left to its own per-app API-key auth,
so external clients still work without a browser session.

All comparisons use ``hmac.compare_digest`` to avoid timing attacks.
"""

import base64
import hashlib
import hmac
import json
import time

from fastapi import HTTPException, Request, status

from app.config import get_settings

COOKIE_NAME = "rag_session"
SESSION_MAX_AGE = 60 * 60 * 12  # 12 hours


def _sign(raw: str, secret: str) -> str:
    return hmac.new(secret.encode(), raw.encode(), hashlib.sha256).hexdigest()


def create_session_token(username: str, secret: str, ttl: int = SESSION_MAX_AGE) -> str:
    payload = base64.urlsafe_b64encode(
        json.dumps({"u": username, "e": int(time.time()) + ttl}).encode()
    ).decode()
    return f"{payload}.{_sign(payload, secret)}"


def verify_session_token(token: str, secret: str, expected_username: str) -> bool:
    try:
        payload, sig = token.rsplit(".", 1)
    except ValueError:
        return False
    if not hmac.compare_digest(_sign(payload, secret), sig):
        return False
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except Exception:  # noqa: BLE001
        return False
    if not hmac.compare_digest(str(data.get("u", "")), expected_username):
        return False
    if int(data.get("e", 0)) < time.time():
        return False
    return True


def check_admin_credentials(username: str, password: str) -> bool:
    """Constant-time comparison of submitted credentials against env config."""
    s = get_settings()
    return hmac.compare_digest(username, s.ADMIN_USERNAME) and hmac.compare_digest(
        password, s.ADMIN_PASSWORD
    )


async def is_authenticated(request: Request) -> bool:
    s = get_settings()
    # Accept the session via cookie (browser) or X-Console-Token header (mobile
    # browsers that drop HttpOnly cookies on plain-HTTP/IP connections).
    token = request.cookies.get(COOKIE_NAME) or request.headers.get("X-Console-Token")
    if not token:
        return False
    return verify_session_token(token, s.AUTH_SECRET, s.ADMIN_USERNAME)


async def require_admin(request: Request) -> None:
    """FastAPI dependency: 401 unless a valid console session cookie is present."""
    if not await is_authenticated(request):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated. Please sign in to the console.",
        )