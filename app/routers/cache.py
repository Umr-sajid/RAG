"""Cache manager endpoints for the console UI.

These let an admin inspect, enable/disable, delete, add custom (hand-written)
and edit cached query responses, and nuke an app's whole cache. Disable is a
soft toggle (deny-set) — the entry stays in Redis but is not served, so it can
be re-enabled later.

Only shared (history-free) entries are listed. Answers cached inside a visitor's
conversation (personal data, follow-ups) are private, short-lived, and hidden
from this manager; "clear all" still removes them.

Auth: this router is mounted under ``require_admin`` in main.py, so every
endpoint already needs a valid console session.
"""

import logging
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.database import get_db, get_redis
from app.routers.apps import get_app
from app.services import caching

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps/{app_id}/cache", tags=["cache"])


class CacheEntryCreate(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="The exact question this answer serves.")
    answer: str = Field(..., min_length=1, max_length=20000, description="The hand-written answer to serve for that question.")


class CacheEntryUpdate(BaseModel):
    enabled: Optional[bool] = Field(None, description="Soft enable/disable toggle.")
    query: Optional[str] = Field(None, min_length=1, max_length=2000, description="New question text (re-keys the entry).")
    answer: Optional[str] = Field(None, min_length=1, max_length=20000, description="New answer text.")


class CacheClearRequest(BaseModel):
    confirm: str = ""


@router.get("", status_code=status.HTTP_200_OK)
async def list_cache(
    app_id: UUID,
    _app=Depends(get_app),
    redis=Depends(get_redis),
):
    """List every shared cached response for an app, with enable/disable state."""
    entries = await caching.list_cached_responses(redis, str(app_id))
    return {"app_id": str(app_id), "count": len(entries), "entries": entries}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_cache_entry(
    body: CacheEntryCreate,
    app_id: UUID,
    _app=Depends(get_app),
    redis=Depends(get_redis),
):
    """Add a custom (hand-written) question+answer cache entry.

    When that exact question is asked with caching read on, this stored answer
    is served instead of calling the LLM. Hand-written entries persist for
    months (never silently expire after an hour like auto-cached answers do).
    """
    from app.config import get_settings

    key = await caching.set_custom_response(
        redis,
        str(app_id),
        body.query,
        body.answer,
        ttl=max(3600, get_settings().CUSTOM_CACHE_TTL_SECONDS),
    )
    if not key:
        raise HTTPException(status_code=500, detail="Failed to store custom cache entry")
    return {
        "key": caching.relative_cache_key(key),
        "query": body.query.strip(),
        "answer": body.answer.strip(),
        "custom": True,
    }


@router.put("/{cache_key}", status_code=status.HTTP_200_OK)
async def set_cache_entry(
    cache_key: str,
    body: CacheEntryUpdate,
    app_id: UUID,
    _app=Depends(get_app),
    redis=Depends(get_redis),
):
    """Edit a cached entry: soft enable/disable and/or rewrite Q/A in place."""
    full_key = caching.full_cache_key(str(app_id), cache_key)
    updated_key = full_key

    # Content edit first (may re-key when the question changes).
    if body.query is not None or body.answer is not None:
        updated_key = await caching.update_cached_response(
            redis, str(app_id), full_key, body.query, body.answer
        )
        if not updated_key:
            raise HTTPException(status_code=404, detail="Cache entry not found")

    # Toggle enabled state (on either the same or the re-keyed entry).
    if body.enabled is not None:
        ok = await caching.set_cache_entry_enabled(redis, str(app_id), updated_key, body.enabled)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to update cache entry")

    return {
        "key": caching.relative_cache_key(updated_key),
        "enabled": body.enabled if body.enabled is not None else True,
    }


@router.delete("/{cache_key}", status_code=status.HTTP_200_OK)
async def delete_cache_entry(
    cache_key: str,
    app_id: UUID,
    _app=Depends(get_app),
    redis=Depends(get_redis),
):
    """Permanently delete a single cached response."""
    full_key = caching.full_cache_key(str(app_id), cache_key)
    deleted = await caching.delete_cached_response(redis, str(app_id), full_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Cache entry not found")
    return {"deleted": 1}


@router.delete("", status_code=status.HTTP_200_OK)
async def clear_cache(
    app_id: UUID,
    body: Optional[CacheClearRequest] = None,
    _app=Depends(get_app),
    redis=Depends(get_redis),
):
    """Delete every cached response for an app (shared and session-scoped)."""
    count = await caching.invalidate_app_cache(redis, str(app_id))
    return {"app_id": str(app_id), "deleted": count}