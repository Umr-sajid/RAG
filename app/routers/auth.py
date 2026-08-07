"""Console login/logout/status routes (public — needed to authenticate)."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel

from app.config import get_settings
from app.security import (
    COOKIE_NAME,
    SESSION_MAX_AGE,
    check_admin_credentials,
    create_session_token,
    is_authenticated,
)

router = APIRouter(prefix="/api/auth", tags=["Console Auth"])


class LoginBody(BaseModel):
    username: str
    password: str


@router.post("/login")
async def login(body: LoginBody, response: Response):
    """Validate console credentials and set an HttpOnly session cookie."""
    if not check_admin_credentials(body.username, body.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    s = get_settings()
    token = create_session_token(s.ADMIN_USERNAME, s.AUTH_SECRET)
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
    return {"ok": True, "token": token}


@router.post("/logout")
async def logout(response: Response):
    """Clear the session cookie."""
    response.delete_cookie(key=COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/status")
async def auth_status(request: Request):
    """Tell the UI whether the current browser has a valid console session."""
    return {"authenticated": await is_authenticated(request)}
