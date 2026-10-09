"""Console authentication: multi-user SaaS accounts with roles + ownership.

Session model stays a stateless HMAC-signed cookie (no server-side session
store), but the identity it carries now maps to a row in the ``users`` table:

- ``role='admin'`` → platform owner. Manages every user/account and every app,
  sees global settings and all usage dashboards.
- ``role='user'``  → customer account. Manages ONLY the apps it owns
  (apps.owner_id). Never sees other tenants' apps, global settings, or the
  user-management API.

Passwords are hashed with PBKDF2-SHA256 (stdlib ``hashlib``, no extra
dependency) in the format::

    pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>

The legacy .env admin pair remains a BOOTSTRAP/RECOVERY path only: it can log
in once to (re)create its matching admin row in the database; after that the DB
row is authoritative.

Every comparison uses ``hmac.compare_digest`` to avoid timing attacks.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models import App, User

COOKIE_NAME = "rag_session"
SESSION_MAX_AGE = 60 * 60 * 12  # 12 hours

# PBKDF2 iterations (~Django default): strong but cheap enough for a small ARM box.
PBKDF2_ITERATIONS = 390_000


# ---------------------------------------------------------------- password --
def hash_password(password: str) -> str:
    """Hash a plaintext password into the stored pbkdf2_sha256 format."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verify a password against its stored hash."""
    try:
        algo, iters, salt_hex, hash_hex = stored.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            bytes.fromhex(salt_hex),
            int(iters),
        )
        return hmac.compare_digest(digest.hex(), hash_hex)
    except Exception:  # noqa: BLE001 - malformed hashes never authenticate
        return False


# ------------------------------------------------------------- session token --
def _sign(raw: str, secret: str) -> str:
    return hmac.new(secret.encode(), raw.encode(), hashlib.sha256).hexdigest()


def create_session_token(user: User, secret: str, ttl: int = SESSION_MAX_AGE) -> str:
    payload = base64.urlsafe_b64encode(
        json.dumps(
            {
                "uid": str(user.id),
                "u": user.username,
                "r": user.role,
                "e": int(time.time()) + ttl,
            }
        ).encode()
    ).decode()
    return f"{payload}.{_sign(payload, secret)}"


def _verify_session_payload(token: str, secret: str) -> dict | None:
    """Return the signed payload dict when valid + unexpired, else None."""
    try:
        payload, sig = token.rsplit(".", 1)
    except ValueError:
        return None
    if not hmac.compare_digest(_sign(payload, secret), sig):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict):
        return None
    if int(data.get("e", 0)) < time.time():
        return None
    # Tokens issued before multi-user auth carry no uid — reject them so every
    # session provably maps to a real users row.
    if not data.get("uid"):
        return None
    return data


async def get_session_user(request: Request, db: AsyncSession) -> User | None:
    """Resolve the signed console session cookie/token to an active DB user."""
    s = get_settings()
    token = request.cookies.get(COOKIE_NAME) or request.headers.get("X-Console-Token")
    if not token:
        return None
    data = _verify_session_payload(token, s.AUTH_SECRET)
    if not data:
        return None
    try:
        uid = uuid.UUID(str(data["uid"]))
    except (ValueError, AttributeError):
        return None
    user = (
        await db.execute(select(User).where(User.id == uid))
    ).scalar_one_or_none()
    if not user or not user.enabled:
        # Disabled/deleted accounts are locked out immediately, everywhere.
        return None
    return user


# ---------------------------------------------------------------- env fallback --
def env_admin_pairs() -> list[tuple[str, str]]:
    """All admin credential pairs configured via .env — bootstrap/recovery only."""
    s = get_settings()
    pairs: list[tuple[str, str]] = []
    if s.ADMIN_USERNAME and s.ADMIN_PASSWORD:
        pairs.append((s.ADMIN_USERNAME, s.ADMIN_PASSWORD))
    if s.ADMIN2_USERNAME and s.ADMIN2_PASSWORD:
        pairs.append((s.ADMIN2_USERNAME, s.ADMIN2_PASSWORD))
    if s.ADMIN_EXTRA_USERS:
        raw = s.ADMIN_EXTRA_USERS.strip()
        try:
            if raw.startswith("["):
                for item in json.loads(raw):
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        pairs.append((str(item[0]), str(item[1])))
            else:
                for part in raw.split(","):
                    if ":" in part:
                        u, p = part.split(":", 1)
                        pairs.append((u.strip(), p.strip()))
        except Exception:  # noqa: BLE001
            pass
    return pairs


def env_admin_pair_match(username: str, password: str) -> bool:
    """Legacy .env credential check — bootstrap/recovery only."""
    for u, p in env_admin_pairs():
        if hmac.compare_digest(username, u) and hmac.compare_digest(password, p):
            return True
    return False


def ensure_env_admin_synced(username: str, password: str) -> User:
    """Build an unsaved admin User row from legacy env credentials.

    Callers persist it when the username does not exist yet, or use its fresh
    hash to reset the stored password when the row exists but no longer
    matches. Used by startup seeding (main.py) and login fallback
    (routers/auth.py) so .env stays a working recovery path.
    """
    return User(
        username=username,
        password_hash=hash_password(password),
        role="admin",
        enabled=True,
    )


# ---------------------------------------------------------------- dependencies --
async def require_console_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    """FastAPI dependency: 401 unless a valid session for an ACTIVE user."""
    user = await get_session_user(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated. Please sign in to the console.",
        )
    return user


async def require_admin_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    """FastAPI dependency: requires an active session whose role is admin."""
    user = await require_console_user(request, db)
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required.",
        )
    return user


# Back-compat alias used by main.py router mounts.
require_admin = require_console_user


# ---------------------------------------------------------------- ownership --
def is_admin(user: User) -> bool:
    return user.role == "admin"


def ensure_app_access(user: User, app: App) -> None:
    """Raise 404 unless the user may see/manage this app.

    Admins see everything; everyone else must own the app. A 404 (not 403)
    deliberately avoids confirming that another tenant's app exists.
    """
    if is_admin(user):
        return
    if app.owner_id is None or str(app.owner_id) != str(user.id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App '{app.name}' not found.",
        )
