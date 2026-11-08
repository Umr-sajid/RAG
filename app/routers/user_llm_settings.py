"""Per-user default AI connection — "Same AI for ALL MY apps" (BYOK).

Each console user brings one connection with their own key that answers for
every app they own whose saved preset / per-app custom setting is unset.
Resolution order (query path): app's saved connection -> app's own custom
connection -> this user's default -> 403 "no AI selected". Guarantees a
tenant's apps can only ever answer with that user's own key.

The key is never returned: list/detail responses expose ``has_api_key`` and
the last 4 only. The row is strictly the caller's own — no admin cross-read.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import User, UserLlmSetting
from app.security import require_console_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/llm-settings", tags=["LLM Settings (me)"])


class UserLlmSettingsResponse(BaseModel):
    llm_connection: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    has_api_key: bool = False


class UserLlmSettingsUpdate(BaseModel):
    llm_connection: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    # Empty = keep the stored key (editing model/URL only); null/absent = keep.
    llm_api_key: Optional[str] = None


def _resp(row: Optional[UserLlmSetting]) -> UserLlmSettingsResponse:
    if row is None:
        return UserLlmSettingsResponse()
    return UserLlmSettingsResponse(
        llm_connection=row.llm_connection,
        llm_base_url=row.llm_base_url,
        llm_model=row.llm_model,
        has_api_key=bool(row.llm_api_key),
    )


def _exclusivity(connection: Optional[str], base_url: Optional[str], api_key: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if connection == "local":
        return (base_url or None), None
    return (base_url or None), (api_key or None)


@router.get("/me", response_model=UserLlmSettingsResponse)
async def get_my_llm_settings(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    row = (await db.execute(select(UserLlmSetting).where(UserLlmSetting.user_id == user.id))).scalar_one_or_none()
    return _resp(row)


@router.put("/me", response_model=UserLlmSettingsResponse)
async def put_my_llm_settings(
    payload: UserLlmSettingsUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    row = (await db.execute(select(UserLlmSetting).where(UserLlmSetting.user_id == user.id))).scalar_one_or_none()

    new_conn = payload.llm_connection if payload.llm_connection is not None else (row.llm_connection if row else None)
    if new_conn is not None and new_conn not in ("cloud", "local"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown connection type.")
    new_base = payload.llm_base_url if payload.llm_base_url is not None else (row.llm_base_url if row else None)
    new_model = payload.llm_model if payload.llm_model is not None else (row.llm_model if row else None)
    # Key absent or empty = keep the stored key; non-empty = replace.
    if payload.llm_api_key is None or not payload.llm_api_key.strip():
        new_key = row.llm_api_key if row else None
    else:
        new_key = payload.llm_api_key.strip()

    # Client always sends an explicit connection type from the modal; keep the
    # stored one on bare edits, otherwise infer a sensible default.
    conn = new_conn
    if conn is None and row is not None:
        conn = row.llm_connection
    if conn is None:
        conn = "local" if (new_base and not new_key) else "cloud"
    if not any(v for v in (new_conn, new_base, new_model, new_key)) and row is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Nothing to save.")

    if new_base is None:
        b = row.llm_base_url if row else None   # absent = keep stored
    else:
        b = new_base.strip() or None              # empty = clear
    k = (new_key or "").strip() or None
    base, key = _exclusivity(conn, b, k)
    if new_model is None or not (new_model or "").strip():
        model = row.llm_model if row else None
    else:
        model = new_model.strip()
    if row is None:
        row = UserLlmSetting(user_id=user.id)
        db.add(row)
    row.llm_connection = conn
    row.llm_base_url = base
    row.llm_api_key = key
    row.llm_model = model
    await db.commit()
    await db.refresh(row)
    logger.info("User %s saved their per-user default LLM connection (%s).", user.username, row.llm_connection)
    return _resp(row)
