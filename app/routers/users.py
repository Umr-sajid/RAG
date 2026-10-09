"""Admin user-account management API (SaaS multi-user console).

Every endpoint requires an authenticated session whose role is ``admin``.
Customers (``role='user'``) can never touch these routes.

Deleting a user CASCADE-deletes every app they own (documents, chunks,
messages) — usage history survives (usage_logs.app_id is SET NULL). The API
refuses to delete or disable your own account and refuses to remove/demote the
last active admin, so the platform can never lock itself out.
"""

import logging
import secrets
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import delete as sa_delete
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, get_redis
from app.models import App, UsageLog, User
from app.schemas import UserCreate, UserResponse, UserUpdate
from app.security import hash_password, require_admin_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/users", tags=["User Management"])


async def _load_user_or_404(user_id: UUID, db: AsyncSession) -> User:
    user = (
        await db.execute(select(User).where(User.id == user_id))
    ).scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    return user


async def _count_active_admins(db: AsyncSession) -> int:
    stmt = (
        select(func.count(User.id))
        .where(User.role == "admin", User.enabled.is_(True))
    )
    return int((await db.execute(stmt)).scalar_one())


async def _stats_for_users(db: AsyncSession) -> dict:
    """Per-owner app counts and lifetime token spend (one query each)."""
    apps_stmt = (
        select(App.owner_id, func.count(App.id))
        .group_by(App.owner_id)
    )
    apps_rows = (await db.execute(apps_stmt)).all()

    tokens_col = func.coalesce(func.sum(UsageLog.tokens_in), 0) + func.coalesce(
        func.sum(UsageLog.tokens_out), 0
    )
    usage_stmt = (
        select(App.owner_id, tokens_col)
        .join(UsageLog, UsageLog.app_id == App.id)
        .group_by(App.owner_id)
    )
    usage_rows = (await db.execute(usage_stmt)).all()

    apps_count = {row[0]: int(row[1] or 0) for row in apps_rows if row[0] is not None}
    tokens_used = {row[0]: int(row[1] or 0) for row in usage_rows if row[0] is not None}
    return {"apps": apps_count, "tokens": tokens_used}


def _user_response(user: User, stats: dict) -> UserResponse:
    return UserResponse(
        id=user.id,
        username=user.username,
        role=user.role,
        enabled=bool(user.enabled),
        token_limit_total=user.token_limit_total,
        rate_limit_per_min=user.rate_limit_per_min,
        created_at=user.created_at,
        apps_count=stats["apps"].get(user.id, 0),
        tokens_used=stats["tokens"].get(user.id, 0),
    )


@router.get("", response_model=List[UserResponse])
async def list_users(
    db: AsyncSession = Depends(get_db),
    admin: User = Depends(require_admin_user),
):
    """List every account with its app count and lifetime token usage."""
    stats = await _stats_for_users(db)
    rows = (
        await db.execute(select(User).order_by(User.created_at.asc()))
    ).scalars().all()
    return [_user_response(u, stats) for u in rows]


@router.post("", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def create_user(
    payload: UserCreate,
    db: AsyncSession = Depends(get_db),
    admin: User = Depends(require_admin_user),
):
    """Create a customer (or fellow admin) account."""
    username = payload.username.strip()
    existing = (
        await db.execute(select(User).where(User.username == username))
    ).scalar_one_or_none()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Username '{username}' is already taken.",
        )

    user = User(
        username=username,
        password_hash=hash_password(payload.password),
        role=payload.role,
        enabled=True,
        token_limit_total=payload.token_limit_total,
        rate_limit_per_min=payload.rate_limit_per_min,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    stats = await _stats_for_users(db)
    logger.info("Admin %s created account '%s' (%s).", admin.username, user.username, user.role)
    return _user_response(user, stats)


@router.put("/{user_id}", response_model=UserResponse)
async def update_user(
    user_id: UUID,
    payload: UserUpdate,
    db: AsyncSession = Depends(get_db),
    admin: User = Depends(require_admin_user),
):
    """Edit an account: reset password, set limits, enable/disable, change role.

    ``token_limit_total`` semantics (explicit fields only):
      - field absent → unchanged;
      - null         → unlimited;
      - number       → that lifetime cap.
    """
    user = await _load_user_or_404(user_id, db)
    data = payload.model_dump(exclude_unset=True)

    # Guardrail: never let the platform lose its last active admin.
    losing_admin = False
    if "role" in data and data["role"] != user.role and user.role == "admin":
        losing_admin = True
    if "enabled" in data and data["enabled"] is False and user.enabled and user.role == "admin":
        losing_admin = True
    if losing_admin and user.id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot demote or disable your own admin account.",
        )
    if losing_admin and await _count_active_admins(db) <= 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Refusing to remove the last active admin.",
        )

    if "password" in data and data["password"]:
        user.password_hash = hash_password(data["password"])
    if "role" in data and data["role"]:
        user.role = data["role"]
    if "token_limit_total" in data:
        user.token_limit_total = data["token_limit_total"]
    if "rate_limit_per_min" in data:
        user.rate_limit_per_min = data["rate_limit_per_min"]
    if "enabled" in data and data["enabled"] is not None:
        user.enabled = bool(data["enabled"])
        if not user.enabled:
            # Disabling is a kill switch: rotate owned apps' credentials so
            # held API keys / webhook URLs stop working immediately.
            for app_row in (
                await db.execute(select(App).where(App.owner_id == user.id))
            ).scalars():
                app_row.api_key = f"rag_sk_{secrets.token_urlsafe(32)}"
                app_row.webhook_token = f"rag_wh_{secrets.token_urlsafe(32)}"
                app_row.webhook_verify_token = secrets.token_urlsafe(16)
                app_row.webhook_enabled = False

    await db.commit()
    await db.refresh(user)

    stats = await _stats_for_users(db)
    logger.info("Admin %s updated account '%s'.", admin.username, user.username)
    return _user_response(user, stats)


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: UUID,
    db: AsyncSession = Depends(get_db),
    admin: User = Depends(require_admin_user),
):
    """Delete an account and (by cascade) every app it owns.

    Usage history is preserved (its app reference becomes null).
    """
    user = await _load_user_or_404(user_id, db)
    if user.id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot delete your own account while signed in as it.",
        )
    if user.role == "admin" and await _count_active_admins(db) <= 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Refusing to delete the last active admin.",
        )

    username = user.username

    # Purge Redis state tied to this owner BEFORE the row disappears.
    try:
        redis = await get_redis()
        from app.services.limits import clear_owner_cache

        await clear_owner_cache(redis, str(user.id))
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not purge limits cache for %s: %s", user_id, e)

    # Delete owned apps first so their caches are invalidated explicitly
    # (the DB cascade would also remove them, but skip Redis cleanup then).
    try:
        redis = await get_redis()
        from app.services.caching import invalidate_app_cache

        for app_row in (
            await db.execute(select(App).where(App.owner_id == user.id))
        ).scalars():
            await invalidate_app_cache(redis, str(app_row.id))
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not clear app caches before deleting user %s: %s", user_id, e)

    await db.execute(sa_delete(User).where(User.id == user.id))
    await db.commit()
    logger.info("Admin %s deleted account '%s' and all its apps.", admin.username, username)
    return None
