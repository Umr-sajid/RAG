"""Per-account limits for the tenant API: lifetime token quota + rate limiting.

Enforced at the very start of ``run_query`` so BOTH ``POST /query/{app_id}``
and every inbound webhook go through the same gate — the AI pipeline itself is
untouched.

Rules per app's owning user (``users`` row):

- **Disabled account** → hard kill switch: every owned app refuses instantly.
- **Rate limit** — fixed-window requests/minute across ALL of that account's
  apps (Redis INCR + 60s TTL). ``rate_limit_per_min`` NULL = server default.
  Unowned (platform/admin-created) apps are keyed per-app at the default rate.
- **Lifetime token quota** — ``token_limit_total`` caps tokens_in+tokens_out
  summed over all of the account's usage history. Once reached, every call
  fails until an admin raises/removes the cap. The live count is an exact Redis
  counter seeded from PostgreSQL and refreshed hourly; if Redis is unavailable
  the check falls back to a direct DB aggregate (slower, still correct).

Rate-limit checks fail OPEN on a Redis outage (matching the webhook limiter's
philosophy); the quota check never silently disappears.
"""

import logging
from uuid import UUID

from fastapi import HTTPException, status
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import App, UsageLog, User

logger = logging.getLogger(__name__)

DEFAULT_RATE_LIMIT_PER_MIN = 60

# The cached token-usage counter re-seeds from PostgreSQL this often, healing
# any drift between the Redis counter and committed usage_logs rows.
_TOKEN_CACHE_TTL_SECONDS = 3600


def _owner_key(app: App, owner: User | None) -> str:
    """Stable bucket key: one bucket per account, or per unowned app."""
    return str(owner.id) if owner else f"app:{app.id}"


def _rate_limit_for(owner: User | None) -> int:
    return (
        owner.rate_limit_per_min
        if owner and owner.rate_limit_per_min
        else DEFAULT_RATE_LIMIT_PER_MIN
    )


async def _check_rate_limit(redis: Redis, app: App, owner: User | None) -> None:
    key = f"rag:rl:{_owner_key(app, owner)}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, 60)
        if count > _rate_limit_for(owner):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "Rate limit exceeded: this account allows "
                    f"{_rate_limit_for(owner)} requests per minute. Slow down and retry."
                ),
            )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - fail open on Redis outages
        logger.warning("Rate-limit check failed (failing open): %s", e)


def _quota_error(limit: int, used: int) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=(
            "Token quota exhausted: this account has used "
            f"{used:,} of its {limit:,} lifetime token allowance. "
            "Contact the administrator to raise the limit."
        ),
    )


async def _db_tokens_used(db: AsyncSession, owner_id: UUID) -> int:
    stmt = (
        select(
            func.coalesce(func.sum(UsageLog.tokens_in), 0)
            + func.coalesce(func.sum(UsageLog.tokens_out), 0)
        )
        .select_from(UsageLog)
        .join(App, App.id == UsageLog.app_id)
        .where(App.owner_id == owner_id)
    )
    return int((await db.execute(stmt)).scalar_one() or 0)


async def get_tokens_used(db: AsyncSession, redis: Redis, owner_id: UUID) -> int:
    """Lifetime tokens used by an account — exact Redis counter, DB-seeded."""
    key = f"rag:tok:{owner_id}"
    try:
        val = await redis.get(key)
        if val is not None:
            return int(val)
    except Exception as e:  # noqa: BLE001 - fall through to DB
        logger.warning("Token counter read failed; using DB: %s", e)
        return await _db_tokens_used(db, owner_id)

    # Counter missing (fresh deploy, Redis restart, hourly expiry): seed from DB.
    total = await _db_tokens_used(db, owner_id)
    try:
        # NX keeps an existing counter another writer just created.
        await redis.set(key, total, ex=_TOKEN_CACHE_TTL_SECONDS, nx=True)
        stored = await redis.get(key)
        return int(stored) if stored is not None else total
    except Exception as e:  # noqa: BLE001
        logger.warning("Token counter seed failed: %s", e)
        return total


async def record_usage(redis: Redis, app: App, owner: User | None, tokens_in: int, tokens_out: int) -> None:
    """Add a completed answer's real token cost to the live counter."""
    delta = max(int(tokens_in or 0), 0) + max(int(tokens_out or 0), 0)
    if not delta or not owner:
        return
    key = f"rag:tok:{owner.id}"
    try:
        await redis.incrby(key, delta)
        await redis.expire(key, _TOKEN_CACHE_TTL_SECONDS)
    except Exception as e:  # noqa: BLE001 - usage bookkeeping must never break answers
        logger.warning("Could not update token counter: %s", e)


async def clear_owner_cache(redis: Redis, owner_id: UUID | str) -> None:
    """Purge an account's counters (user deletion / manual reset)."""
    try:
        await redis.delete(f"rag:tok:{owner_id}")
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not clear token counter for %s: %s", owner_id, e)


async def enforce_query_limits(db: AsyncSession, redis: Redis, app: App) -> User | None:
    """Gate a single tenant API/webhook request. Returns the owning user (or None).

    Order matters: disabled-account kill switch first, then rate limiting
    (cheap abuse protection), then the lifetime token quota (needs one read).
    """
    owner: User | None = None
    if app.owner_id:
        owner = (
            await db.execute(select(User).where(User.id == app.owner_id))
        ).scalar_one_or_none()
        if owner and not owner.enabled:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "This account has been disabled by the administrator. "
                    "Contact support to restore access."
                ),
            )

    await _check_rate_limit(redis, app, owner)

    if owner and owner.token_limit_total is not None:
        limit = int(owner.token_limit_total)
        used = await get_tokens_used(db, redis, owner.id)
        if used >= limit:
            raise _quota_error(limit, used)

    return owner
