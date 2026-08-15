"""API Key authentication middleware and dependencies."""

from uuid import UUID
from fastapi import Depends, Header, HTTPException, Path, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App


async def verify_api_key(
    app_id: UUID = Path(..., description="Application UUID"),
    x_api_key: str = Header(..., alias="X-API-Key", description="API Key for tenant authentication"),
    db: AsyncSession = Depends(get_db),
) -> App:
    """Verify X-API-Key header matches the specified app_id in path. Returns App instance."""
    stmt = select(App).where(App.id == app_id)
    result = await db.execute(stmt)
    app = result.scalar_one_or_none()

    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application with ID '{app_id}' not found.",
        )

    if app.api_key != x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )

    if not app.enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This app is currently disabled. Enable it in the console to resume answering.",
        )

    return app
