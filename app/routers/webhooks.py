"""Per-app inbound webhook receiver.

A webhook is a public URL per app that receives inbound messages from any
platform (custom widget, WhatsApp Cloud API, Telegram, Zapier, …) and returns
the RAG answer synchronously. The secret is the long random ``webhook_token``
embedded in the URL path — no API key / session needed.

Two routes:
  * ``GET  /webhooks/{app_id}/{token}`` — verification handshake (echoes
    ``hub.challenge`` when ``hub.verify_token`` matches), exactly what
    WhatsApp/Meta requires to link a webhook.
  * ``POST /webhooks/{app_id}/{token}`` — receives a message payload, extracts
    the text, runs the full RAG query pipeline in-process (caching, fast-paths,
    LLM, usage logging, conversation storage all included), and replies with
    ``{"reply": ..., "cached": ..., "usage": {...}}``.

Guarded by a simple Redis rate limit so a public endpoint can't be hammered.
"""

import logging
from typing import Optional
from uuid import UUID

import hmac
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import PlainTextResponse
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, get_redis
from app.models import App
from app.routers.query import run_query
from app.schemas import QueryRequest, WebhookMessage, WebhookReply, UsageInfo

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["Webhooks"])

# Max requests per minute per webhook endpoint (abuse protection).
RATE_LIMIT_PER_MIN = 60


async def _load_app(app_id: UUID, token: str, db: AsyncSession) -> App:
    """Load the app and constant-time-verify the webhook token in the URL."""
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app or not app.webhook_token:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Webhook not found.",
        )
    if not hmac.compare_digest(app.webhook_token, token):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Webhook not found.",
        )
    if not app.webhook_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Webhook is disabled for this app.",
        )
    if not app.enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This app is currently disabled. Enable it in the console to resume answering.",
        )
    return app


async def _check_rate_limit(redis: Redis, app_id: str) -> None:
    """Allow a burst, then reject above RATE_LIMIT_PER_MIN per rolling window."""
    key = f"rag:webhook:rl:{app_id}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, 60)
        if count > RATE_LIMIT_PER_MIN:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many webhook requests — slow down.",
            )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - never fail a webhook on Redis hiccups
        logger.warning("Webhook rate-limit check failed: %s", e)


def _extract_message(payload: dict) -> Optional[str]:
    """Pull the inbound text from a generic or WhatsApp-style payload."""
    if not isinstance(payload, dict):
        return None
    # Generic: {"message": "..."} / {"text": "..."}
    for key in ("message", "text", "body"):
        v = payload.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    # WhatsApp Cloud API shape:
    # {"entry": [{"changes": [{"value": {"messages": [{"text": {"body": "..."}}]}}]}]}
    try:
        for entry in payload.get("entry", []) or []:
            for change in entry.get("changes", []) or []:
                value = change.get("value") or {}
                for msg in value.get("messages", []) or []:
                    text = (msg.get("text") or {}).get("body")
                    if isinstance(text, str) and text.strip():
                        return text.strip()
    except Exception:  # noqa: BLE001
        pass
    return None


@router.get("/{app_id}/{token}")
async def webhook_verify(
    app_id: UUID,
    token: str,
    hub_mode: Optional[str] = Query(default=None, alias="hub.mode"),
    hub_verify_token: Optional[str] = Query(default=None, alias="hub.verify_token"),
    hub_challenge: Optional[str] = Query(default=None, alias="hub.challenge"),
    db: AsyncSession = Depends(get_db),
):
    """WhatsApp-style subscription verification handshake.

    Echoes ``hub.challenge`` back as plain text when ``hub.verify_token``
    matches the app's stored verify token. Used by Meta and similar platforms
    to confirm the URL is yours before enabling webhook delivery.
    """
    await _load_app(app_id, token, db)
    if hub_mode == "subscribe" and hub_verify_token:
        app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
        expected = app.webhook_verify_token or ""
        if expected and hmac.compare_digest(expected, hub_verify_token):
            return PlainTextResponse(hub_challenge or "ok")
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Webhook verification failed.",
    )


@router.post("/{app_id}/{token}", response_model=WebhookReply)
async def webhook_receive(
    request: Request,
    app_id: UUID,
    token: str,
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Receive an inbound message and answer it with the RAG pipeline.

    Accepts a generic ``{"message": "..."}`` body or a WhatsApp Cloud API
    message payload. Runs the exact same query path as ``POST /query`` — all
    caching (respecting ``cache_enabled`` / ``use_cache``), deterministic
    fast-paths, LLM synthesis, usage logging and conversation storage happen
    automatically.
    """
    app = await _load_app(app_id, token, db)
    await _check_rate_limit(redis, str(app.id))

    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be valid JSON.",
        )

    text = _extract_message(body)
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No message text found in payload. Send {\"message\": \"...\"} or a WhatsApp message payload.",
        )

    result = await run_query(
        QueryRequest(query=text),
        app=app,
        db=db,
        redis=redis,
    )
    # run_query returns a QueryResponse model on live paths and a plain dict on
    # a cache hit — normalize both to attribute access.
    payload = result.model_dump() if hasattr(result, "model_dump") else dict(result)
    usage = payload.get("usage") or {}
    return WebhookReply(
        reply=payload.get("answer", ""),
        cached=bool(payload.get("cached", False)),
        usage=UsageInfo(
            tokens_in=usage.get("tokens_in", 0) if isinstance(usage, dict) else getattr(usage, "tokens_in", 0),
            tokens_out=usage.get("tokens_out", 0) if isinstance(usage, dict) else getattr(usage, "tokens_out", 0),
            latency_ms=usage.get("latency_ms", 0) if isinstance(usage, dict) else getattr(usage, "latency_ms", 0),
            chunks_used=usage.get("chunks_used", 0) if isinstance(usage, dict) else getattr(usage, "chunks_used", 0),
        ),
    )