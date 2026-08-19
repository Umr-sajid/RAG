"""Router for Multi-Tenant Apps management CRUD operations."""

import logging
import secrets
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, get_redis
from app.models import App, GlobalSetting
from app.schemas import (
    AppCreate,
    AppCreateResponse,
    AppResponse,
    AppUpdate,
    GlobalLLMSettings,
    GlobalLLMUpdate,
    LLMModelsRequest,
    LLMModelsResult,
    LLMTestRequest,
    LLMTestResult,
    WebhookConfigResponse,
    WebhookUpdate,
)
from app.services import caching
from app.services.generation import list_llm_models, test_llm_connection

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["Multi-Tenant Apps"])


def _enforce_llm_exclusivity(obj):
    """Make cloud/local mutually exclusive on a row.

    - ``llm_connection == 'cloud'`` → an API key for an OpenAI-compatible
      provider. The Base URL is OPTIONAL: empty means the built-in default
      provider (e.g. Gemini), a value (e.g. ``https://openrouter.ai/api/v1``)
      selects a different provider. Kept so OpenRouter / any custom provider
      keys work.
    - ``llm_connection == 'local'`` → a self-hosted Base URL; the API key is
      cleared (local LLaMA/Ollama need none).
    """
    conn = getattr(obj, "llm_connection", None)
    if conn == "cloud":
        pass  # Base URL stays (optional provider override)
    elif conn == "local":
        obj.llm_api_key = None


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


@router.get("/llm-settings", response_model=GlobalLLMSettings)
async def get_global_llm_settings(db: AsyncSession = Depends(get_db)):
    """Return the global "same API for all apps" LLM connection settings."""
    stmt = select(GlobalSetting).where(GlobalSetting.id == True)  # noqa: E712
    row = (await db.execute(stmt)).scalar_one_or_none()
    if not row:
        return GlobalLLMSettings()
    return GlobalLLMSettings(
        llm_base_url=row.llm_base_url,
        llm_api_key=row.llm_api_key,
        llm_model=row.llm_model,
        llm_connection=row.llm_connection,
    )


@router.put("/llm-settings", response_model=GlobalLLMSettings)
async def update_global_llm_settings(
    payload: GlobalLLMUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Update the global LLM connection. Empty strings clear that field.

    Enforces mutual exclusivity: ``cloud`` clears the Base URL (default
    provider), ``local`` clears the API key.
    """
    stmt = select(GlobalSetting).where(GlobalSetting.id == True)  # noqa: E712
    row = (await db.execute(stmt)).scalar_one_or_none()
    if not row:
        row = GlobalSetting(id=True)
        db.add(row)

    update_data = payload.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(row, key, (value or None) if isinstance(value, str) else value)

    _enforce_llm_exclusivity(row)

    await db.commit()
    await db.refresh(row)
    return GlobalLLMSettings(
        llm_base_url=row.llm_base_url,
        llm_api_key=row.llm_api_key,
        llm_model=row.llm_model,
        llm_connection=row.llm_connection,
    )


@router.post("/llm-test", response_model=LLMTestResult)
async def test_llm(payload: LLMTestRequest):
    """Probe an OpenAI-compatible LLM endpoint (cloud key or local LLaMA).

    The ``connection`` field selects which credential is required: ``cloud``
    needs the API key (Base URL defaults to the built-in provider), ``local``
    needs the Base URL. Never uses the server's own env key for the test.
    """
    connected, message, latency = await test_llm_connection(
        payload.base_url, payload.api_key, payload.model, payload.connection
    )
    return LLMTestResult(connected=connected, message=message, latency_ms=latency)


@router.post("/llm-models", response_model=LLMModelsResult)
async def list_models(payload: LLMModelsRequest):
    """Fetch available model IDs from an OpenAI-compatible endpoint.

    ``connection`` selects the credential required (cloud = API key, local =
    Base URL). Used by the console API modal to populate the model dropdown.
    """
    ok, message, models = await list_llm_models(
        payload.base_url, payload.api_key, payload.connection
    )
    return LLMModelsResult(ok=ok, message=message, models=models)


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
    for key in ("llm_base_url", "llm_api_key", "llm_model"):
        if key in update_data and not (update_data[key] or "").strip():
            update_data[key] = None
    if "regex_boost_patterns" in update_data and update_data["regex_boost_patterns"] is not None:
        update_data["regex_boost_patterns"] = [
            p.model_dump() if hasattr(p, "model_dump") else p
            for p in update_data["regex_boost_patterns"]
        ]

    for key, value in update_data.items():
        setattr(app, key, value)

    _enforce_llm_exclusivity(app)

    # Disabling an app is a security action: rotate the API key and webhook
    # tokens so anything holding the old credentials dies immediately, turn the
    # webhook off, and purge the cache (it regenerates on re-enable). The app's
    # documents/chunks are KEPT — a disabled app can be re-enabled with all its
    # knowledge intact. Enable does NOT rotate (the tenant keeps their key).
    if update_data.get("enabled") is False:
        app.api_key = f"rag_sk_{secrets.token_urlsafe(32)}"
        app.webhook_token = f"rag_wh_{secrets.token_urlsafe(32)}"
        app.webhook_verify_token = secrets.token_urlsafe(16)
        app.webhook_enabled = False
        try:
            redis = await get_redis()
            await caching.invalidate_app_cache(redis, str(app.id))
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not clear cache while disabling app %s: %s", app.id, e)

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

    # Full teardown: purge the app's Redis cache + deny-set, then delete the
    # row (documents/chunks/logs cascade via FK).
    try:
        redis = await get_redis()
        await caching.invalidate_app_cache(redis, str(app.id))
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not clear cache while deleting app %s: %s", app.id, e)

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
