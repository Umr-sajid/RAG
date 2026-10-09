"""Router for per-app conversation history (stored in DB, isolated per app).

Console-level operation (guarded by the admin session via the router include);
it does not also require the tenant's runtime API key.
"""

import logging
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App, Message, User
from app.schemas import ConversationResponse, MessageResponse
from app.security import ensure_app_access, require_console_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["Conversation"])


async def _get_app_or_404(app_id: UUID, db: AsyncSession, user: User) -> App:
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    ensure_app_access(user, app)
    return app


@router.get("/{app_id}/conversation", response_model=ConversationResponse)
async def get_conversation(
    app_id: UUID,
    limit: int = Query(default=50, ge=1, le=200, description="Most recent messages to return"),
    session: Optional[str] = Query(
        default=None,
        max_length=128,
        description="Optional conversation thread ID. When provided, only that "
        "end-user's thread is returned; otherwise the whole app conversation.",
    ),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Return this app's own conversation history (newest limited to `limit`)."""
    app = await _get_app_or_404(app_id, db, user)
    stmt = (
        select(Message)
        .where(Message.app_id == app.id)
        .order_by(Message.id.desc())
        .limit(limit)
    )
    if session is not None:
        stmt = stmt.where(Message.session_id == session)
    rows = (await db.execute(stmt)).scalars().all()
    rows = list(reversed(rows))  # oldest -> newest

    return ConversationResponse(
        app_id=app.id,
        messages=[MessageResponse.model_validate(m) for m in rows],
    )


@router.delete("/{app_id}/conversation", status_code=status.HTTP_204_NO_CONTENT)
async def clear_conversation(
    app_id: UUID,
    session: Optional[str] = Query(
        default=None,
        max_length=128,
        description="Optional conversation thread ID. When provided, only that "
        "end-user's thread is cleared; otherwise the whole app conversation.",
    ),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Delete THIS app's conversation history (data stays inside the app)."""
    await _get_app_or_404(app_id, db, user)
    stmt = delete(Message).where(Message.app_id == app_id)
    if session is not None:
        stmt = stmt.where(Message.session_id == session)
    await db.execute(stmt)
    await db.commit()
    return None