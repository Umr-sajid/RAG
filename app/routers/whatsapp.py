"""WhatsApp Web QR connection for a tenant app.

The console talks to these endpoints; they proxy to the local Baileys gateway
(``wa-gateway/``) which owns the actual WhatsApp Web socket. The gateway is
loopback-only and requires a shared secret, so this router is the only public
surface.

Connecting a business number is a three-step flow:

1. ``POST /apps/{id}/whatsapp/connect`` — ensure the app has a webhook token
   and its webhook is enabled, then ask the gateway for a pairing QR.
2. ``GET  /apps/{id}/whatsapp/status``  — poll the QR / connection state.
3. ``POST /apps/{id}/whatsapp/disconnect`` — unlink the device.

Once linked, the gateway forwards each inbound WhatsApp message to the app's
existing webhook, so answers use the exact same RAG pipeline (retrieval,
prompts, caching, memory, usage limits) as every other channel.
"""

import logging
import secrets
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App, User
from app.security import ensure_app_access, require_console_user
from app.services import whatsapp_gateway

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["WhatsApp"])


def _gateway_http_error(e: whatsapp_gateway.WhatsAppGatewayError) -> HTTPException:
    return HTTPException(status_code=e.status_code, detail=e.message)


async def _load_app(app_id: UUID, db: AsyncSession, user: User) -> App:
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    ensure_app_access(user, app)
    return app


async def _call_gateway(method: str, path: str, payload: dict | None = None) -> dict:
    try:
        return await whatsapp_gateway.call(method, path, payload)
    except whatsapp_gateway.WhatsAppGatewayError as e:
        raise _gateway_http_error(e)


@router.post("/{app_id}/whatsapp/connect")
async def whatsapp_connect(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Start (or resume) the WhatsApp Web pairing flow for this app."""
    app = await _load_app(app_id, db, user)

    if app.enabled is False:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This app is disabled. Turn it on in Apps → Status before connecting WhatsApp.",
        )

    # WhatsApp replies arrive through the app's normal webhook, so make sure it
    # exists and is enabled. The token is what authenticates the gateway.
    if not app.webhook_token:
        app.webhook_token = f"rag_wh_{secrets.token_urlsafe(32)}"
        app.webhook_verify_token = secrets.token_urlsafe(16)
    app.webhook_enabled = True
    await db.commit()
    await db.refresh(app)

    webhook_url = whatsapp_gateway.webhook_url_for(app)
    if not webhook_url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not build this app's webhook URL.",
        )
    return await _call_gateway(
        "POST",
        f"/sessions/{app.id}/start",
        {"webhook_url": webhook_url},
    )


@router.get("/{app_id}/whatsapp/status")
async def whatsapp_status(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Return the current QR / connection state for this app."""
    app = await _load_app(app_id, db, user)
    return await _call_gateway("GET", f"/sessions/{app.id}/status")


@router.post("/{app_id}/whatsapp/disconnect")
async def whatsapp_disconnect(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Unlink the business WhatsApp from this app."""
    app = await _load_app(app_id, db, user)
    return await _call_gateway("POST", f"/sessions/{app.id}/logout")
