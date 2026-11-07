"""BYOK embedding presets + per-app embedding mode (console-only).

Saved named connections live in `embedding_presets` (per-owner, mirroring
LLM presets). An app's `embedding_mode` is 'local' (built-in BGE-small,
default), 'same' (reuse the app's AI key with an embedding model) or
'preset' (a saved connection). Saving or switching to a remote model sets
`embedding_reindex_needed` because existing vectors come from a different
model and must be regenerated; re-indexing rewrites vectors only.
"""

import asyncio
import logging
from typing import List
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory, get_db, get_redis
from app.models import App, Chunk, EmbeddingPreset, User
from app.schemas import (
    EmbeddingModelsRequest,
    EmbeddingModelsResult,
    EmbeddingPresetCreate,
    EmbeddingPresetResponse,
    EmbeddingPresetUpdate,
    EmbeddingTestRequest,
    EmbeddingTestResult,
)
from app.security import ensure_app_access, is_admin, require_console_user
from app.services.caching import invalidate_app_cache
from app.services.embedding import (
    REQUIRED_DIMENSION,
    list_embedding_models,
    resolve_embedding_config,
    test_embedding_connection,
)
from app.services.progress import ProgressReporter, get_progress_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/embedding-presets", tags=["Embedding Presets"])


def _resp(preset: EmbeddingPreset) -> EmbeddingPresetResponse:
    key = (preset.api_key or "").strip()
    return EmbeddingPresetResponse(
        id=preset.id,
        name=preset.name,
        base_url=preset.base_url,
        model=preset.model,
        dimension=preset.dimension,
        batch_size=preset.batch_size or 32,
        pace_seconds=float(preset.pace_seconds if preset.pace_seconds is not None else 1.5),
        has_api_key=bool(key),
        key_last4=key[-4:] if len(key) >= 4 else (key or None),
        owner_id=preset.owner_id,
        created_at=preset.created_at,
        updated_at=preset.updated_at,
    )


def _visible_stmt(user: User):
    stmt = select(EmbeddingPreset).order_by(EmbeddingPreset.created_at.asc())
    if not is_admin(user):
        stmt = stmt.where(EmbeddingPreset.owner_id == user.id)
    return stmt


async def _get_visible_or_404(preset_id: UUID, db: AsyncSession, user: User) -> EmbeddingPreset:
    preset = await db.get(EmbeddingPreset, preset_id)
    if preset is None or (not is_admin(user) and preset.owner_id is not None and str(preset.owner_id) != str(user.id)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Embedding connection not found.")
    return preset


@router.get("", response_model=List[EmbeddingPresetResponse])
async def list_presets(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    rows = (await db.execute(_visible_stmt(user))).scalars().all()
    return [_resp(p) for p in rows]


@router.post("", response_model=EmbeddingPresetResponse, status_code=status.HTTP_201_CREATED)
async def create_preset(
    payload: EmbeddingPresetCreate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    base_url = (payload.base_url or "").strip() or None
    api_key = (payload.api_key or "").strip()
    model = (payload.model or "").strip()
    if not api_key:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="An API key is required.")
    if not model:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Pick a model.")
    ok, message, latency_ms, dim = await test_embedding_connection(base_url or "", api_key, model)
    if not ok or dim != REQUIRED_DIMENSION:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=message)
    preset = EmbeddingPreset(
        name=payload.name.strip(),
        base_url=base_url,
        api_key=api_key,
        model=model,
        dimension=dim,
        owner_id=None if is_admin(user) else user.id,
    )
    db.add(preset)
    await db.commit()
    await db.refresh(preset)
    logger.info("Embedding preset %s created by %s (model=%s)", preset.id, user.username, model)
    return _resp(preset)


@router.put("/{preset_id}", response_model=EmbeddingPresetResponse)
async def update_preset(
    preset_id: UUID,
    payload: EmbeddingPresetUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    preset = await _get_visible_or_404(preset_id, db, user)
    new_model = (payload.model or preset.model or "").strip() or (preset.model or "")
    new_base = payload.base_url if payload.base_url is not None else preset.base_url
    new_key = (payload.api_key or "").strip() or (preset.api_key or "")
    # Any credential/model change must re-prove the connection fits.
    changed = payload.model is not None or payload.base_url is not None or bool((payload.api_key or "").strip())
    if changed:
        if not new_key:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="An API key is required.")
        if not new_model:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Pick a model.")
        ok, message, latency_ms, dim = await test_embedding_connection(new_base or "", new_key, new_model)
        if not ok or dim != REQUIRED_DIMENSION:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=message)
        preset.dimension = dim
    if payload.name is not None:
        preset.name = payload.name.strip()
    if payload.base_url is not None:
        preset.base_url = (payload.base_url or "").strip() or None
    if payload.api_key is not None and (payload.api_key or "").strip():
        preset.api_key = (payload.api_key or "").strip()
    if payload.model is not None:
        preset.model = (payload.model or "").strip()
    await db.commit()
    await db.refresh(preset)
    return _resp(preset)


@router.delete("/{preset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_preset(
    preset_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    preset = await _get_visible_or_404(preset_id, db, user)
    await db.delete(preset)
    await db.commit()


@router.post("/models", response_model=EmbeddingModelsResult)
async def fetch_models(
    payload: EmbeddingModelsRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """List model IDs for a draft connection (server-side; key never hits logs)."""
    ok, message, models = await list_embedding_models(payload.base_url, payload.api_key)
    return EmbeddingModelsResult(ok=ok, message=message, models=models)


@router.post("/test", response_model=EmbeddingTestResult)
async def test_connection(
    payload: EmbeddingTestRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    ok, message, latency_ms, dim = await test_embedding_connection(payload.base_url, payload.api_key, payload.model)
    return EmbeddingTestResult(ok=ok, message=message, latency_ms=latency_ms, dimension=dim)


@router.post("/apps/{app_id}/llm-models", response_model=EmbeddingModelsResult)
async def list_llm_embedding_models(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """List models offered by this app's AI connection (for 'same' mode).

    Stored AI credentials are read server-side and never returned; the
    client only receives model IDs and filters to embedding models.
    """
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="App not found.")
    ensure_app_access(user, app)
    from app.services.embedding import _resolve_llm_connection

    llm_cfg = await _resolve_llm_connection(db, app)
    base_url = ""
    api_key = ""
    if llm_cfg is not None:
        base_url = llm_cfg.get("base_url") or ""
        api_key = llm_cfg.get("api_key") or ""
    if not api_key and not base_url:
        return EmbeddingModelsResult(
            ok=False,
            message="No AI connection set for this app yet. Save your AI key first, then load models.",
            models=[],
        )
    ok, message, models = await list_embedding_models(base_url, api_key)
    return EmbeddingModelsResult(ok=ok, message=message, models=models)


@router.post("/apps/{app_id}/test", response_model=EmbeddingTestResult)
async def test_app_embedding(
    app_id: UUID,
    payload: EmbeddingTestRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Probe this app's embedding model using its stored AI credentials.

    Used by 'same' mode: the client never sees the AI key; the server
    resolves the effective AI connection and probes on its behalf.
    """
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="App not found.")
    ensure_app_access(user, app)
    from app.services.embedding import _resolve_llm_connection

    llm_cfg = await _resolve_llm_connection(db, app)
    base_url = payload.base_url or ""
    api_key = payload.api_key or ""
    if llm_cfg is not None:
        base_url = llm_cfg.get("base_url") or base_url
        api_key = llm_cfg.get("api_key") or api_key
    if not api_key and not base_url:
        return EmbeddingTestResult(ok=False, message="Save your AI key first, then test.", latency_ms=None, dimension=None)
    ok, message, latency_ms, dim = await test_embedding_connection(base_url, api_key, payload.model)
    return EmbeddingTestResult(ok=ok, message=message, latency_ms=latency_ms, dimension=dim)


@router.put("/apps/{app_id}", status_code=status.HTTP_200_OK)
async def set_app_embedding(
    app_id: UUID,
    payload: dict,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Set an app's embedding mode/model. Switching to a remote model flags re-index."""
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="App not found.")
    ensure_app_access(user, app)

    mode = (payload.get("embedding_mode") or "local").lower()
    if mode not in ("local", "same", "preset"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown embedding mode.")
    model = (payload.get("embedding_model") or "").strip() or None
    preset_id = payload.get("embedding_preset_id")

    if mode == "preset":
        if not preset_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Pick a saved connection.")
        preset = await _get_visible_or_404(UUID(str(preset_id)), db, user)
        if not (preset.api_key or "").strip():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="That connection has no API key.")
        app.embedding_preset_id = preset.id
    else:
        app.embedding_preset_id = None
    if mode == "same" and not model:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Pick an embedding model from your AI connection first.",
        )
    app.embedding_mode = mode
    app.embedding_model = model
    app.embedding_reindex_needed = mode != "local"
    await db.commit()
    await db.refresh(app)
    return {
        "ok": True,
        "embedding_mode": app.embedding_mode,
        "embedding_model": app.embedding_model,
        "embedding_reindex_needed": app.embedding_reindex_needed,
        "embedding_preset_id": str(app.embedding_preset_id) if app.embedding_preset_id else None,
    }


async def _reembed_app(job_id: str, app_id: UUID, reporter: ProgressReporter) -> None:
    async with async_session_factory() as db:
        try:
            app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
            if app is None:
                await reporter.fail("App no longer exists.")
                return
            cfg = await resolve_embedding_config(db, app)
            chunks = (await db.execute(select(Chunk).where(Chunk.app_id == app_id).order_by(Chunk.created_at))).scalars().all()
            total = len(chunks)
            if total == 0:
                app.embedding_reindex_needed = False
                await db.commit()
                await reporter.done({"chunks_created": 0, "message": "No documents to re-embed."})
                return
            await reporter.set(
                status="embedding",
                stage="embedding",
                message=f"Re-embedding {total} chunks…",
                current=0,
                total=total,
                progress=35,
            )
            from app.services.embedding import embed_texts

            contents = [c.content for c in chunks]
            done_count = 0

            async def _progress(done: int, _total: int) -> None:
                nonlocal done_count
                done_count = done
                await reporter.set(
                    status="embedding",
                    stage="embedding",
                    message=f"Re-embedding chunk {done}/{_total}",
                    current=done,
                    total=_total,
                    progress=35 + int(55 * done / max(_total, 1)),
                )

            embeddings = await embed_texts(contents, _progress, embedding_config=cfg)
            for chunk, emb in zip(chunks, embeddings):
                chunk.embedding = emb
            app.embedding_reindex_needed = False
            await db.commit()
            redis = await get_redis()
            await invalidate_app_cache(redis, str(app_id))
            await reporter.done({
                "chunks_created": total,
                "message": f"Re-embedded {total} chunks. Search now uses the new model.",
            })
        except Exception as e:  # noqa: BLE001 - surface as job failure, never crash the loop
            logger.exception("Re-embed failed for app %s: %s", app_id, e)
            await reporter.fail(f"Re-embed failed: {str(e)[:200]}")


@router.post("/apps/{app_id}/reindex")
async def reindex_app(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Start a background re-embed of all chunks with the app's current model."""
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="App not found.")
    ensure_app_access(user, app)
    job_id = str(uuid4())
    store = get_progress_store()
    await store.start(job_id, "Re-embed documents", {"app_id": str(app_id)})
    reporter = ProgressReporter(store, job_id, "Re-embed documents")
    asyncio.create_task(_reembed_app(job_id, app_id, reporter))
    return {"job_id": job_id}
