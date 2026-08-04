"""Router for Multi-Tenant Apps management CRUD operations."""

import secrets
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Header, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App
from app.schemas import AppCreate, AppCreateResponse, AppResponse, AppUpdate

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
    x_api_key: str = Header(..., alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
):
    """Update tenant application configuration."""
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )

    if app.api_key != x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-API-Key for this application.",
        )

    update_data = payload.model_dump(exclude_unset=True)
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
    x_api_key: str = Header(..., alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
):
    """Delete tenant application and all associated documents, chunks, and logs."""
    stmt = select(App).where(App.id == app_id)
    app = (await db.execute(stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )

    if app.api_key != x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-API-Key for this application.",
        )

    await db.delete(app)
    await db.commit()
    return None
