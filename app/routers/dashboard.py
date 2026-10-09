"""Dashboard / usage analytics: token spend, per-app, per-timeframe, per-message.

All endpoints aggregate the persisted ``usage_logs`` so the dashboard reflects
true request + token spend (including cached lookups), filterable by app and by
time unit (hour / day / week / month).

Console-level feature: protected by the admin session (see main.py), not by a
tenant API key.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App, UsageLog, User
from app.schemas import (
    AppTokenUsage,
    DashboardOverview,
    TimeSeriesPoint,
    TokenUsagePoint,
)
from app.security import ensure_app_access, is_admin, require_console_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])

# Postgres date_trunc units (must be whitelisted - never interpolate user input).
_GRAN_MAP = {
    "hour": "hour",
    "day": "day",
    "week": "week",
    "month": "month",
    "year": "year",
}


def _cutoff(days: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


async def _scope_clauses(
    db: AsyncSession,
    user: User,
    app_id: Optional[UUID],
) -> list:
    """WHERE clauses restricting usage rows to what this console user may see.

    Admins see everything (optionally filtered to one app); customers are
    always limited to usage of the apps they own.
    """
    if app_id:
        app = await db.get(App, app_id)
        if not app:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Application with ID '{app_id}' not found.",
            )
        ensure_app_access(user, app)
        return [UsageLog.app_id == app_id]
    if is_admin(user):
        return []
    own_ids = select(App.id).where(App.owner_id == user.id)
    return [UsageLog.app_id.in_(own_ids)]


@router.get("/overview", response_model=DashboardOverview)
async def dashboard_overview(
    app_id: Optional[UUID] = Query(default=None, description="Filter to one app, else all visible apps"),
    days: int = Query(default=30, ge=1, le=3650),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Aggregated totals: requests, input/output tokens, cache, latency.

    Every logged request counts (including cached hits), so no token spend is
    missed. Customers only ever aggregate their own apps.
    """
    cutoff = _cutoff(days)
    where = [UsageLog.created_at >= cutoff]
    where.extend(await _scope_clauses(db, user, app_id))

    cache_hits_col = func.count(UsageLog.id).filter(
        UsageLog.cache_hit.is_(True)
    ).label("cache_hits")
    zero_tok_col = func.count(UsageLog.id).filter(
        (UsageLog.tokens_in.is_(None)) | (UsageLog.tokens_out.is_(None))
        | ((UsageLog.tokens_in == 0) & (UsageLog.tokens_out == 0))
    ).label("zero_token_requests")

    stmt = (
        select(
            func.count(UsageLog.id).label("requests"),
            func.coalesce(func.sum(UsageLog.tokens_in), 0).label("tokens_in"),
            func.coalesce(func.sum(UsageLog.tokens_out), 0).label("tokens_out"),
            func.coalesce(func.avg(UsageLog.latency_ms), 0.0).label("avg_latency_ms"),
            cache_hits_col,
            zero_tok_col,
        )
        .where(*where)
    )
    row = (await db.execute(stmt)).mappings().first()

    requests = int(row.requests)
    tokens_in = int(row.tokens_in)
    tokens_out = int(row.tokens_out)
    cache_hits = int(row.cache_hits)

    return DashboardOverview(
        requests=requests,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        total_tokens=tokens_in + tokens_out,
        cache_hits=cache_hits,
        cache_misses=requests - cache_hits,
        cache_hit_rate=round(cache_hits / requests, 4) if requests else 0.0,
        avg_latency_ms=round(float(row["avg_latency_ms"]), 2),
        avg_input_tokens=round(tokens_in / requests, 2) if requests else 0.0,
        avg_output_tokens=round(tokens_out / requests, 2) if requests else 0.0,
        zero_token_requests=int(row["zero_token_requests"] or 0),
    )


@router.get("/apps", response_model=List[AppTokenUsage])
async def dashboard_per_app(
    days: int = Query(default=30, ge=1, le=3650),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Per-app token spend (all visible apps). Rows whose app was deleted show app_id null."""
    cutoff = _cutoff(days)
    where = [UsageLog.created_at >= cutoff]
    if not is_admin(user):
        # Customers: only their own apps' rows.
        where.append(UsageLog.app_id.in_(select(App.id).where(App.owner_id == user.id)))
    stmt = (
        select(
            UsageLog.app_id,
            func.coalesce(App.name, "— (deleted)").label("app_name"),
            func.count(UsageLog.id).label("requests"),
            func.coalesce(func.sum(UsageLog.tokens_in), 0).label("tokens_in"),
            func.coalesce(func.sum(UsageLog.tokens_out), 0).label("tokens_out"),
            func.coalesce(func.avg(UsageLog.latency_ms), 0.0).label("avg_latency_ms"),
            func.count(UsageLog.id).filter(UsageLog.cache_hit.is_(True)).label("cache_hits"),
        )
        .outerjoin(App, App.id == UsageLog.app_id)
        .where(*where)
        .group_by(UsageLog.app_id, App.name)
        .order_by(func.sum(UsageLog.tokens_in).desc())
    )
    rows = (await db.execute(stmt)).mappings().all()
    out = []
    for r in rows:
        tokens_in = int(r["tokens_in"])
        tokens_out = int(r["tokens_out"])
        requests = int(r["requests"])
        cache_hits = int(r["cache_hits"])
        out.append(
            AppTokenUsage(
                app_id=str(r["app_id"]) if r["app_id"] else None,
                app_name=str(r["app_name"]),
                requests=requests,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                total_tokens=tokens_in + tokens_out,
                avg_latency_ms=round(float(r["avg_latency_ms"]), 2),
                cache_hits=cache_hits,
                cache_hit_rate=round(cache_hits / requests, 4) if requests else 0.0,
            )
        )
    return out


@router.get("/series", response_model=List[TimeSeriesPoint])
async def dashboard_series(
    granularity: str = Query(default="day", pattern="^(hour|day|week|month|year)$"),
    days: int = Query(default=30, ge=1, le=3650),
    app_id: Optional[UUID] = Query(default=None),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Token/request usage bucketed by hour, day, week, month (or year)."""
    unit = _GRAN_MAP[granularity]
    cutoff = _cutoff(days)
    bucket = func.date_trunc(unit, UsageLog.created_at).label("bucket")
    where = [UsageLog.created_at >= cutoff]
    where.extend(await _scope_clauses(db, user, app_id))

    stmt = (
        select(
            bucket,
            func.count(UsageLog.id).label("requests"),
            func.coalesce(func.sum(UsageLog.tokens_in), 0).label("tokens_in"),
            func.coalesce(func.sum(UsageLog.tokens_out), 0).label("tokens_out"),
            func.count(UsageLog.id).filter(UsageLog.cache_hit.is_(True)).label("cache_hits"),
        )
        .where(*where)
        .group_by(bucket)
        .order_by(bucket.asc())
    )
    rows = (await db.execute(stmt)).mappings().all()
    points = []
    for r in rows:
        points.append(
            TimeSeriesPoint(
                bucket=r["bucket"],
                granularity=granularity,
                requests=int(r["requests"]),
                tokens_in=int(r["tokens_in"]),
                tokens_out=int(r["tokens_out"]),
                total_tokens=int(r["tokens_in"]) + int(r["tokens_out"]),
                cache_hits=int(r["cache_hits"]),
            )
        )
    return points


@router.get("/messages", response_model=List[TokenUsagePoint])
async def dashboard_messages(
    days: int = Query(default=7, ge=1, le=3650),
    app_id: Optional[UUID] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Per-message / per-question input & output tokens, newest first."""
    cutoff = _cutoff(days)
    where = [UsageLog.created_at >= cutoff]
    where.extend(await _scope_clauses(db, user, app_id))
    stmt = (
        select(
            UsageLog.created_at,
            UsageLog.app_id,
            func.coalesce(App.name, "unknown (deleted)").label("app_name"),
            UsageLog.query,
            UsageLog.mode,
            UsageLog.tokens_in,
            UsageLog.tokens_out,
            UsageLog.latency_ms,
            UsageLog.cache_hit,
        )
        .outerjoin(App, App.id == UsageLog.app_id)
        .where(*where)
        .order_by(UsageLog.created_at.desc())
        .limit(limit)
    )
    rows = (await db.execute(stmt)).mappings().all()
    out = []
    for r in rows:
        ins = int(r["tokens_in"] or 0)
        outs = int(r["tokens_out"] or 0)
        out.append(
            TokenUsagePoint(
                created_at=r["created_at"],
                app_id=str(r["app_id"]) if r["app_id"] else None,
                app_name=str(r["app_name"]),
                query=(r["query"] or "")[:240],
                mode=r["mode"] or "simple",
                tokens_in=ins,
                tokens_out=outs,
                total_tokens=ins + outs,
                latency_ms=int(r["latency_ms"] or 0),
                cache_hit=bool(r["cache_hit"]),
            )
        )
    return out