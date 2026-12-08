"""Client for the local WhatsApp Web gateway (Baileys).

The gateway is a small Node service that owns the WhatsApp sockets. It binds
to loopback and requires ``WA_GATEWAY_TOKEN`` on every request. This module is
the single place the Python side talks to it, so the console router and app
lifecycle hooks share the same timeouts and error handling.
"""

import logging
from typing import Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class WhatsAppGatewayError(Exception):
    """Raised when the gateway cannot be reached or returns an error."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def is_configured() -> bool:
    return bool(get_settings().WA_GATEWAY_TOKEN)


def webhook_url_for(app) -> Optional[str]:
    """Build the private webhook URL the gateway posts inbound messages to."""
    if not app or not app.id or not app.webhook_token:
        return None
    base = get_settings().WA_WEBHOOK_BASE_URL.rstrip("/")
    return f"{base}/webhooks/{app.id}/{app.webhook_token}"


async def call(method: str, path: str, payload: dict | None = None) -> dict:
    """Call the gateway and translate transport/HTTP failures."""
    settings = get_settings()
    if not settings.WA_GATEWAY_TOKEN:
        raise WhatsAppGatewayError(
            "WhatsApp gateway is not configured on this server.", 503
        )

    base = settings.WA_GATEWAY_URL.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=4.0)) as client:
            res = await client.request(
                method,
                base + path,
                json=payload,
                headers={"x-gateway-token": settings.WA_GATEWAY_TOKEN},
            )
    except httpx.HTTPError as e:
        logger.warning("WhatsApp gateway unreachable (%s %s): %s", method, path, e)
        raise WhatsAppGatewayError(
            "WhatsApp gateway is unreachable. Try again in a moment.", 503
        )

    if res.status_code >= 400:
        try:
            detail = res.json().get("detail")
        except Exception:  # noqa: BLE001
            detail = res.text
        raise WhatsAppGatewayError(
            detail or "WhatsApp gateway returned an error.", 502
        )
    return res.json()


async def start_session(app_id: str, webhook_url: str) -> dict:
    return await call(
        "POST", f"/sessions/{app_id}/start", {"webhook_url": webhook_url}
    )


async def session_status(app_id: str) -> dict:
    return await call("GET", f"/sessions/{app_id}/status")


async def disconnect_session(app_id: str) -> dict:
    return await call("POST", f"/sessions/{app_id}/logout")


async def sync_session_webhook(app_id: str, webhook_url: str) -> None:
    """Best-effort: point a live session at a rotated webhook URL.

    This never starts a new session; it only updates one that already exists.
    """
    if not is_configured():
        return
    try:
        await call(
            "POST",
            f"/sessions/{app_id}/webhook",
            {"webhook_url": webhook_url},
        )
    except WhatsAppGatewayError as e:
        logger.warning(
            "Could not update WhatsApp webhook URL for app %s: %s", app_id, e
        )
