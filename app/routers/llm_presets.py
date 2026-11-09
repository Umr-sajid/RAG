"""Saved LLM API presets: named connections ("ecom") assignable to many apps.

Every endpoint needs a console session. Admins see/manage all presets;
customers only their own (mirrors the apps ownership model). API keys are
never returned by the list/detail endpoints (``has_api_key`` flag instead);
sending no ``llm_api_key`` on update keeps the stored key.
"""

import logging
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App, LlmPreset, User
from app.schemas import (
    LlmPresetAssign,
    LlmPresetCreate,
    LlmPresetResponse,
    LlmPresetUpdate,
    LLMModelsResult,
    LLMTestResult,
)
from app.security import ensure_app_access, is_admin, require_console_user
from app.services.generation import list_llm_models, test_llm_connection

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/llm-presets", tags=["LLM Presets"])


def _check_connection_fields(connection: str, base_url: str | None, api_key: str | None) -> None:
    """Cloud needs a key (base URL optional provider override); local needs a URL (no key)."""
    if connection == "cloud" and not (api_key or "").strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cloud APIs need an API key.",
        )
    if connection == "local" and not (base_url or "").strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Local models need the server Base URL.",
        )


def _apply_exclusivity(connection: str, base_url: str | None, api_key: str | None) -> tuple[str | None, str | None]:
    if connection == "local":
        return (base_url or None), None
    return (base_url or None), (api_key or None)


def _visible_stmt(user: User):
    stmt = select(LlmPreset).order_by(LlmPreset.created_at.asc())
    if not is_admin(user):
        stmt = stmt.where(LlmPreset.owner_id == user.id)
    return stmt


async def _counts(db: AsyncSession) -> dict:
    rows = (
        await db.execute(
            select(App.llm_preset_id, func.count(App.id)).group_by(App.llm_preset_id)
        )
    ).all()
    return {r[0]: int(r[1]) for r in rows if r[0] is not None}


def _resp(preset: LlmPreset, counts: dict) -> LlmPresetResponse:
    return LlmPresetResponse(
        id=preset.id,
        name=preset.name,
        llm_connection=preset.llm_connection,
        llm_base_url=preset.llm_base_url,
        llm_model=preset.llm_model,
        has_api_key=bool(preset.llm_api_key),
        owner_id=preset.owner_id,
        app_count=counts.get(preset.id, 0),
        created_at=preset.created_at,
        updated_at=preset.updated_at,
    )


async def _get_visible_or_404(preset_id: UUID, db: AsyncSession, user: User) -> LlmPreset:
    preset = (await db.execute(select(LlmPreset).where(LlmPreset.id == preset_id))).scalar_one_or_none()
    if not preset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API preset not found.")
    if not is_admin(user) and (preset.owner_id is None or str(preset.owner_id) != str(user.id)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API preset not found.")
    return preset


@router.get("", response_model=List[LlmPresetResponse])
async def list_presets(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """List visible presets with per-preset assigned-app counts (keys never included)."""
    counts = await _counts(db)
    rows = (await db.execute(_visible_stmt(user))).scalars().all()
    return [_resp(p, counts) for p in rows]


@router.post("", response_model=LlmPresetResponse, status_code=status.HTTP_201_CREATED)
async def create_preset(
    payload: LlmPresetCreate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Save a new named API connection (test it + load its models from the console first)."""
    name = payload.name.strip()
    exists = (
        await db.execute(select(LlmPreset.id).where(LlmPreset.name == name))
    ).scalar_one_or_none()
    if exists:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"An API preset named '{name}' already exists.",
        )
    base = (payload.llm_base_url or "").strip() or None
    key = (payload.llm_api_key or "").strip() or None
    model = (payload.llm_model or "").strip() or None
    _check_connection_fields(payload.llm_connection, base, key)
    base, key = _apply_exclusivity(payload.llm_connection, base, key)
    preset = LlmPreset(
        name=name,
        llm_connection=payload.llm_connection,
        llm_base_url=base,
        llm_api_key=key,
        llm_model=model,
        owner_id=user.id,
    )
    db.add(preset)
    await db.commit()
    await db.refresh(preset)
    logger.info("User %s saved LLM preset '%s' (%s).", user.username, name, preset.llm_connection)
    return _resp(preset, await _counts(db))


@router.put("/{preset_id}", response_model=LlmPresetResponse)
async def update_preset(
    preset_id: UUID,
    payload: LlmPresetUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Edit a preset (every assigned app follows immediately). Omitted key = keep stored key."""
    preset = await _get_visible_or_404(preset_id, db, user)
    data = payload.model_dump(exclude_unset=True)
    if "name" in data and data["name"]:
        name = data["name"].strip()
        clash = (
            await db.execute(
                select(LlmPreset.id).where(LlmPreset.name == name, LlmPreset.id != preset.id)
            )
        ).scalar_one_or_none()
        if clash:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"An API preset named '{name}' already exists.",
            )
        preset.name = name
    if "llm_connection" in data and data["llm_connection"]:
        preset.llm_connection = data["llm_connection"]
    for col in ("llm_base_url", "llm_model"):
        if col in data:
            setattr(preset, col, (data[col] or "").strip() or None)
    if "llm_api_key" in data:
        # Present (even empty) = replace; absent = keep the stored key.
        preset.llm_api_key = (data["llm_api_key"] or "").strip() or None
    base, key = _apply_exclusivity(preset.llm_connection, preset.llm_base_url, preset.llm_api_key)
    preset.llm_base_url, preset.llm_api_key = base, key
    _check_connection_fields(preset.llm_connection, base, key)
    await db.commit()
    await db.refresh(preset)
    return _resp(preset, await _counts(db))


@router.delete("/{preset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_preset(
    preset_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Delete a preset. Assigned apps fall back to global/env config (DB clears the link)."""
    preset = await _get_visible_or_404(preset_id, db, user)
    await db.delete(preset)
    await db.commit()
    logger.info("User %s deleted LLM preset '%s'.", user.username, preset.name)
    return None


@router.post("/{preset_id}/test", response_model=LLMTestResult)
async def test_preset(
    preset_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Probe this saved connection with its OWN stored credentials.

    The console never sees the stored key, so editing the model/URL used to
    force re-typing it. This probes server-side instead — same BYOK pattern
    as the embedding presets' test endpoints.
    """
    preset = await _get_visible_or_404(preset_id, db, user)
    base = preset.llm_base_url or ""
    key = preset.llm_api_key or ""
    if preset.llm_connection == "cloud" and not key.strip():
        return LLMTestResult(connected=False, message="This saved connection has no API key stored — paste one first.", latency_ms=None)
    if preset.llm_connection == "local" and not base.strip():
        return LLMTestResult(connected=False, message="This saved connection has no server URL stored.", latency_ms=None)
    connected, message, latency_ms = await test_llm_connection(base, key, preset.llm_model or "", preset.llm_connection or "cloud")
    return LLMTestResult(connected=connected, message=message, latency_ms=latency_ms)


@router.post("/{preset_id}/models", response_model=LLMModelsResult)
async def list_preset_models(
    preset_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Fetch model IDs from this saved connection using its stored key.

    Same guarantees as /test above: the key never leaves the server.
    """
    preset = await _get_visible_or_404(preset_id, db, user)
    ok, message, models = await list_llm_models(preset.llm_base_url or "", preset.llm_api_key or "", preset.llm_connection or "cloud")
    return LLMModelsResult(ok=ok, message=message, models=models)


@router.get("/{preset_id}/apps")
async def preset_apps(
    preset_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """App IDs currently driven by this preset (visible apps only)."""
    preset = await _get_visible_or_404(preset_id, db, user)
    stmt = select(App.id, App.name)
    if not is_admin(user):
        stmt = stmt.where(App.owner_id == user.id)
    rows = (await db.execute(stmt.order_by(App.name.asc()))).all()
    assigned = {
        r[0]
        for r in (
            await db.execute(select(App.id).where(App.llm_preset_id == preset.id))
        ).all()
    }
    return {
        "preset_id": str(preset.id),
        "apps": [{"id": str(r[0]), "name": r[1], "assigned": r[0] in assigned} for r in rows],
    }


@router.put("/{preset_id}/apps")
async def assign_preset(
    preset_id: UUID,
    payload: LlmPresetAssign,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Drive many apps with this preset at once (multi-select). Replaces each
    app's previous preset/custom LLM config with the preset link."""
    preset = await _get_visible_or_404(preset_id, db, user)
    if not payload.app_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least one app.")
    apps = []
    for aid in dict.fromkeys(payload.app_ids):  # de-dupe, keep order
        app = (await db.execute(select(App).where(App.id == aid))).scalar_one_or_none()
        if not app:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"App '{aid}' not found."
            )
        ensure_app_access(user, app)
        apps.append(app)
    for app in apps:
        app.llm_preset_id = preset.id
        app.llm_base_url = None
        app.llm_api_key = None
        app.llm_model = None
        app.llm_connection = None
    await db.commit()
    return {"preset_id": str(preset.id), "assigned": [str(a.id) for a in apps]}
