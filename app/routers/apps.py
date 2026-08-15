"""Router for Multi-Tenant Apps management CRUD operations."""

import secrets
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App
from app.schemas import (
    AppCreate,
    AppCreateResponse,
    AppResponse,
    AppUpdate,
    WebhookConfigResponse,
    WebhookUpdate,
)

router = APIRouter(prefix="/apps", tags=["Multi-Tenant Apps"])


@router.post("", response_model=AppCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_app(payload: AppCreate, db: AsyncSession = Depends(get_db)):
    """Create a new tenant application and generate a unique API key."""
    # Check name uniqueness
    stmt = select(App).where(App.name == payload.name)
    existing = (await db.execute(stmt)).scalar_one_or_none()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Application with name '{payload.name}' already exists.",
        )

    api_key = f"rag_sk_{secrets.token_urlsafe(32)}"
    regex_patterns_json = [p.model_dump() for p in payload.regex_boost_patterns]

    app = App(
        name=payload.name,
        api_key=api_key,
        mode=payload.mode,
        chunk_size=payload.chunk_size,
        overlap_pct=payload.overlap_pct,
        top_k=payload.top_k,
        rerank_top_k=payload.rerank_top_k,
        max_context_tokens=payload.max_context_tokens,
        max_output_tokens=payload.max_output_tokens,
        max_agent_tool_calls=payload.max_agent_tool_calls,
        regex_boost_patterns=regex_patterns_json,
        cache_enabled=payload.cache_enabled,
    )

    db.add(app)
    await db.commit()
    await db.refresh(app)

    # Return response including api_key for client recording
    return app


@router.get("", response_model=List[AppResponse])
async def list_apps(db: AsyncSession = Depends(get_db)):
    """List all tenant applications."""
    stmt = select(App).order_by(App.created_at.desc())
    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/{app_id}", response_model=AppResponse)
async def get_app(app_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get app configuration by ID."""
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    return app


@router.put("/{app_id}", response_model=AppResponse)
async def update_app(
    app_id: UUID,
    payload: AppUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Update tenant application configuration (console-level management op).

    Like create/list/delete, updates do not require the tenant's runtime API key.
    """
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )

    update_data = payload.model_dump(exclude_unset=True)
    if "system_prompt" in update_data and not (update_data["system_prompt"] or "").strip():
        update_data["system_prompt"] = None
    if "regex_boost_patterns" in update_data and update_data["regex_boost_patterns"] is not None:
        update_data["regex_boost_patterns"] = [
            p.model_dump() if hasattr(p, "model_dump") else p
            for p in update_data["regex_boost_patterns"]
        ]

    for key, value in update_data.items():
        setattr(app, key, value)

    await db.commit()
    await db.refresh(app)
    return app


@router.delete("/{app_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_app(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Delete tenant application and all associated documents, chunks, and logs.

    Note: like create/list/get, deletion is a console-level management operation
    and does not require the tenant's runtime API key (that key protects the
    query/ingest/files endpoints, not tenant management).
    """
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )

    await db.delete(app)
    await db.commit()
    return None


@router.get("/{app_id}/webhook", response_model=WebhookConfigResponse)
async def get_webhook_config(app_id: UUID, db: AsyncSession = Depends(get_db)):
    """Return this app's webhook config, generating a token on first access."""
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    if not app.webhook_token:
        app.webhook_token = f"rag_wh_{secrets.token_urlsafe(32)}"
        app.webhook_verify_token = secrets.token_urlsafe(16)
        await db.commit()
        await db.refresh(app)
    return WebhookConfigResponse(
        app_id=app.id,
        enabled=bool(app.webhook_enabled),
        url=f"/webhooks/{app.id}/{app.webhook_token}",
        token=app.webhook_token,
        verify_token=app.webhook_verify_token,
    )


@router.put("/{app_id}/webhook", response_model=WebhookConfigResponse)
async def update_webhook_config(
    app_id: UUID,
    payload: WebhookUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Enable/disable this app's webhook and optionally rotate its token(s)."""
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    if payload.enabled is not None:
        app.webhook_enabled = payload.enabled
    if payload.regenerate or not app.webhook_token:
        app.webhook_token = f"rag_wh_{secrets.token_urlsafe(32)}"
        app.webhook_verify_token = secrets.token_urlsafe(16)
    await db.commit()
    await db.refresh(app)
    return WebhookConfigResponse(
        app_id=app.id,
        enabled=bool(app.webhook_enabled),
        url=f"/webhooks/{app.id}/{app.webhook_token}",
        token=app.webhook_token,
        verify_token=app.webhook_verify_token,
    )
