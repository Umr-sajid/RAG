"""Redis query response caching service."""

import hashlib
import json
import logging
from typing import Any, Optional

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


def _make_cache_key(app_id: str, query: str) -> str:
    """Generate SHA-256 hash cache key for given app_id and query."""
    raw = f"{app_id}:{query.strip().lower()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"rag:cache:{app_id}:{digest}"


async def get_cached_response(redis: aioredis.Redis, app_id: str, query: str) -> Optional[dict[str, Any]]:
    """Retrieve cached response dict from Redis if hit."""
    try:
        key = _make_cache_key(app_id, query)
        cached_bytes = await redis.get(key)
        if cached_bytes:
            logger.info("Cache HIT for app_id=%s, key=%s", app_id, key)
            return json.loads(cached_bytes)
    except Exception as e:
        logger.warning("Redis cache get error: %s", e)
    return None


async def set_cached_response(
    redis: aioredis.Redis, app_id: str, query: str, response: dict[str, Any], ttl: int = 3600
) -> None:
    """Store query response in Redis with specified TTL."""
    try:
        key = _make_cache_key(app_id, query)
        payload = json.dumps(response)
        await redis.setex(key, ttl, payload)
        logger.info("Cache SET for app_id=%s, ttl=%ds", app_id, ttl)
    except Exception as e:
        logger.warning("Redis cache set error: %s", e)


async def invalidate_app_cache(redis: aioredis.Redis, app_id: str) -> int:
    """Invalidate all cached queries for a given app_id."""
    count = 0
    try:
        pattern = f"rag:cache:{app_id}:*"
        cursor = 0
        while True:
            cursor, keys = await redis.scan(cursor, match=pattern, count=100)
            if keys:
                await redis.delete(*keys)
                count += len(keys)
            if cursor == 0:
                break
    except Exception as e:
        logger.warning("Redis cache invalidate error: %s", e)
    return count
