"""Router for per-app conversation history (stored in DB, isolated per app)."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import verify_api_key
from app.database import get_db
from app.models import App, Message
from app.schemas import ConversationResponse, MessageResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["Conversation"])


@router.get("/{app_id}/conversation", response_model=ConversationResponse)
async def get_conversation(
    app_id: UUID,
    limit: int = Query(default=50, ge=1, le=200, description="Most recent messages to return"),
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
):
    """Return this app's own conversation history (newest limited to `limit`)."""
    stmt = (
        select(Message)
        .where(Message.app_id == app.id)
        .order_by(Message.id.desc())
        .limit(limit)
    )
    rows = (await db.execute(stmt)).scalars().all()
    rows = list(reversed(rows))  # oldest -> newest

    return ConversationResponse(
        app_id=app.id,
        messages=[MessageResponse.model_validate(m) for m in rows],
    )


@router.delete("/{app_id}/conversation", status_code=status.HTTP_204_NO_CONTENT)
async def clear_conversation(
    app_id: UUID,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
):
    """Delete THIS app's conversation history (data stays inside the app)."""
    await db.execute(delete(Message).where(Message.app_id == app.id))
    await db.commit()
    return None