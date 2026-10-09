"""Router for Tenant Monitoring and Analytics Stats."""

from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import cast, case, Date, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App, UsageLog, User
from app.schemas import DailyStat, StatsResponse
from app.security import ensure_app_access, require_console_user

router = APIRouter(prefix="/apps", tags=["Monitoring & Analytics"])


@router.get("/{app_id}/stats", response_model=StatsResponse)
async def get_app_stats(
    app_id: UUID,
    days: int = Query(default=30, ge=1, le=365, description="Number of days of stats to aggregate"),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Return daily aggregated usage metrics for a given tenant app over the specified window."""
    # Verify app existence + ownership
    app_stmt = select(App).where(App.id == app_id)
    app = (await db.execute(app_stmt)).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application with ID '{app_id}' not found.",
        )
    ensure_app_access(user, app)

    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)

    date_col = cast(UsageLog.created_at, Date).label("log_date")

    stats_stmt = (
        select(
            date_col,
            func.count(UsageLog.id).label("total_queries"),
            func.coalesce(func.avg(UsageLog.latency_ms), 0.0).label("avg_latency_ms"),
            func.coalesce(func.sum(UsageLog.tokens_in), 0).label("total_tokens_in"),
            func.coalesce(func.sum(UsageLog.tokens_out), 0).label("total_tokens_out"),
            func.coalesce(
                func.avg(case((UsageLog.cache_hit.is_(True), 1.0), else_=0.0)), 0.0
            ).label("cache_hit_rate"),
        )
        .where(UsageLog.app_id == app_id, UsageLog.created_at >= cutoff_date)
        .group_by(date_col)
        .order_by(date_col.desc())
    )

    result = await db.execute(stats_stmt)
    rows = result.all()

    daily_stats = [
        DailyStat(
            date=row.log_date,
            total_queries=row.total_queries,
            avg_latency_ms=round(float(row.avg_latency_ms), 2),
            total_tokens_in=int(row.total_tokens_in),
            total_tokens_out=int(row.total_tokens_out),
            cache_hit_rate=round(float(row.cache_hit_rate), 4),
        )
        for row in rows
    ]

    return StatsResponse(app_id=app_id, daily_stats=daily_stats)
