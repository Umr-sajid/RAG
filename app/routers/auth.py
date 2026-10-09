"""Console login/logout/status/password routes (public — needed to authenticate).

Login validates against the DB-backed ``users`` table (PBKDF2 hashes, enabled
check). The legacy .env admin pair remains a one-time bootstrap/recovery path:
when those credentials match but no matching row exists yet, the row is created
and from then on the database is authoritative.

Sign-in attempts are rate limited per client IP in Redis so credentials can't
be brute-forced through this endpoint.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db, get_redis
from app.models import User
from app.security import (
    COOKIE_NAME,
    SESSION_MAX_AGE,
    create_session_token,
    ensure_env_admin_synced,
    env_admin_pair_match,
    get_session_user,
    hash_password,
    verify_password,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["Console Auth"])

# Sign-in attempts allowed per client IP per rolling minute.
LOGIN_ATTEMPTS_PER_MIN = 10


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class PasswordChangeBody(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=6, max_length=128)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def _check_login_rate_limit(redis: Redis, ip: str) -> None:
    key = f"rag:login:rl:{ip}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, 60)
        if count > LOGIN_ATTEMPTS_PER_MIN:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many sign-in attempts. Wait a minute and try again.",
            )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - never block a login on a Redis hiccup
        logger.warning("Login rate-limit check failed: %s", e)


@router.post("/login")
async def login(
    body: LoginBody,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Validate console credentials and set an HttpOnly session cookie."""
    await _check_login_rate_limit(redis, _client_ip(request))

    username = body.username.strip()
    user = (
        await db.execute(select(User).where(User.username == username))
    ).scalar_one_or_none()

    authenticated = False
    if user and verify_password(body.password, user.password_hash):
        if not user.enabled:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account has been disabled. Contact the administrator.",
            )
        authenticated = True

    if not authenticated and not user and env_admin_pair_match(username, body.password):
        # Legacy .env bootstrap/recovery: materialize the admin row once; the
        # database is authoritative from then on.
        user = ensure_env_admin_synced(username, body.password)
        db.add(user)
        await db.commit()
        await db.refresh(user)
        authenticated = True
        logger.info("Bootstrapped legacy .env admin '%s' into the users table.", username)

    if not authenticated:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token = create_session_token(user, get_settings().AUTH_SECRET)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_MAX_AGE,
        path="/",
    )
    # Also return the raw token so the client can persist it (mobile browsers
    # sometimes drop the cookie on plain-HTTP/IP, which caused random logouts).
    return {"ok": True, "token": token, "username": user.username, "role": user.role}


@router.post("/logout")
async def logout(response: Response):
    """Clear the session cookie."""
    response.delete_cookie(key=COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/status")
async def auth_status(request: Request, db: AsyncSession = Depends(get_db)):
    """Tell the UI who is signed in (or that nobody is)."""
    user = await get_session_user(request, db)
    if not user:
        return {"authenticated": False}
    return {
        "authenticated": True,
        "username": user.username,
        "role": user.role,
    }


@router.post("/password")
async def change_own_password(
    body: PasswordChangeBody,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    """Let the signed-in user change their own password."""
    user = await get_session_user(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated. Please sign in to the console.",
        )
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )
    user.password_hash = hash_password(body.new_password)
    await db.commit()
    return {"ok": True}
