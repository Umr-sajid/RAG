"""Redis query response caching service.

Cache keys: ``rag:cache:{app_id}:{sha256(app_id:normalized_query)}`` where the
query is normalized (trimmed, inner whitespace collapsed, trailing
``?!.;…`` quotes stripped, lowercased) so "What is X?" and "what is  X" hit
the same entry. The app_id prefix + per-app deny-sets keep every app's cache
sandboxed — entries can never leak across apps.

Each cached payload stores the original ``query`` text so the console's cache
manager can list "what was cached". Per-entry enable/disable is implemented with
a per-app deny-set in Redis (``rag:cache:disabled:{app_id}`` holding disabled
digests): a disabled entry is not served but stays in the cache, so it can be
re-enabled later without re-generating.
"""

import hashlib
import json
import logging
import re
from typing import Any, Optional

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

_CACHE_PREFIX = "rag:cache:"
_DISABLED_SET_PREFIX = "rag:cache:disabled:"

_WS_RUN_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[?!.;…\"'“”'()\[\]]+$")


def normalize_query(query: str) -> str:
    """Canonical form used for cache keys: trim, collapse whitespace, strip
    trailing punctuation/quotes, lowercase. Display text keeps the original."""
    q = _WS_RUN_RE.sub(" ", (query or "").strip())
    q = _TRAILING_PUNCT_RE.sub("", q).strip()
    return q.lower()


def _make_cache_key(app_id: str, query: str) -> str:
    """Generate SHA-256 hash cache key for given app_id and query."""
    raw = f"{app_id}:{normalize_query(query)}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{_CACHE_PREFIX}{app_id}:{digest}"


def _digest_from_key(cache_key: str) -> str:
    """Return the digest (last segment) of a full cache key."""
    return cache_key.rsplit(":", 1)[-1]


def _disabled_set_key(app_id: str) -> str:
    return f"{_DISABLED_SET_PREFIX}{app_id}"


async def _is_disabled(redis: aioredis.Redis, app_id: str, digest: str) -> bool:
    try:
        return bool(await redis.sismember(_disabled_set_key(app_id), digest))
    except Exception as e:  # noqa: BLE001
        logger.warning("Redis disabled-set check failed: %s", e)
        return False


async def get_cached_response(redis: aioredis.Redis, app_id: str, query: str) -> Optional[dict[str, Any]]:
    """Retrieve cached response dict from Redis if hit and enabled."""
    try:
        key = _make_cache_key(app_id, query)
        if await _is_disabled(redis, app_id, _digest_from_key(key)):
            return None
        cached_bytes = await redis.get(key)
        if cached_bytes:
            logger.info("Cache HIT for app_id=%s, key=%s", app_id, key)
            return json.loads(cached_bytes)
    except Exception as e:
        logger.warning("Redis cache get error: %s", e)
    return None


async def set_cached_response(
    redis: aioredis.Redis, app_id: str, query: str, response: dict[str, Any], ttl: int = 7 * 24 * 3600
) -> bool:
    """Store query response in Redis with specified TTL. Returns True if stored.

    Skips the write when an entry for the same normalized question already
    exists (returns False): re-asking never duplicates/rewrites it, keeps its
    original TTL, never flips a manually-disabled entry back on, and never
    clobbers a hand-written custom answer with a generated one.
    """
    try:
        key = _make_cache_key(app_id, query)
        if await redis.exists(key):
            return False
        # Embed the query text so the cache manager can list entries by question.
        payload = dict(response)
        payload["query"] = query.strip()
        await redis.setex(key, ttl, json.dumps(payload))
        # Re-enabled entries are served again (drop any stale disabled marker).
        await redis.srem(_disabled_set_key(app_id), _digest_from_key(key))
        logger.info("Cache SET for app_id=%s, ttl=%ds", app_id, ttl)
        return True
    except Exception as e:
        logger.warning("Redis cache set error: %s", e)
        return False


async def set_custom_response(
    redis: aioredis.Redis,
    app_id: str,
    query: str,
    answer: str,
    ttl: int = 90 * 24 * 3600,
) -> Optional[str]:
    """Store a hand-written question+answer as a custom cache entry.

    The entry is served exactly like an AI-generated cached answer whenever the
    exact question is asked with ``use_cache`` on. Returns the full Redis key.
    """
    try:
        key = _make_cache_key(app_id, query)
        payload = {
            "answer": answer.strip(),
            "sources": [],
            "usage": {
                "tokens_in": 0,
                "tokens_out": 0,
                "latency_ms": 0,
                "chunks_used": 0,
            },
            "query": query.strip(),
            "custom": True,
        }
        await redis.setex(key, ttl, json.dumps(payload))
        await redis.srem(_disabled_set_key(app_id), _digest_from_key(key))
        logger.info("Custom cache entry SET for app_id=%s, key=%s", app_id, key)
        return key
    except Exception as e:
        logger.warning("Redis custom cache set error: %s", e)
        return None


async def update_cached_response(
    redis: aioredis.Redis,
    app_id: str,
    cache_key: str,
    new_query: Optional[str] = None,
    new_answer: Optional[str] = None,
) -> Optional[str]:
    """Edit a cached entry's question and/or answer in place.

    Changing the question re-keys the entry (the key is a hash of the question)
    — the old key is deleted and a new one created, keeping answer/usage/custom
    flags. Returns the (possibly new) full Redis key, or None on failure.
    """
    try:
        raw = await redis.get(cache_key)
        if not raw:
            return None
        payload = json.loads(raw)
        ttl = await redis.ttl(cache_key)
        if ttl is None or ttl <= 0:
            ttl = 90 * 24 * 3600 if payload.get("custom") else 7 * 24 * 3600

        if new_answer is not None:
            payload["answer"] = new_answer.strip()

        if new_query is not None:
            new_query = new_query.strip()
            if normalize_query(new_query) != normalize_query(payload.get("query") or ""):
                # Question changed → different hash key. Move the entry.
                await redis.delete(cache_key)
                await redis.srem(_disabled_set_key(app_id), _digest_from_key(cache_key))
                cache_key = _make_cache_key(app_id, new_query)
                payload["query"] = new_query
        payload.pop("custom", None)

        await redis.setex(cache_key, ttl, json.dumps(payload))
        await redis.srem(_disabled_set_key(app_id), _digest_from_key(cache_key))
        logger.info("Custom cache entry UPDATED app_id=%s, key=%s", app_id, cache_key)
        return cache_key
    except Exception as e:
        logger.warning("Redis custom cache update error: %s", e)
        return None


async def list_cached_responses(
    redis: aioredis.Redis, app_id: str
) -> list[dict[str, Any]]:
    """List every cached response for an app (for the cache manager UI)."""
    entries: list[dict[str, Any]] = []
    try:
        disabled = set(
            await redis.smembers(_disabled_set_key(app_id))
        )
        pattern = f"{_CACHE_PREFIX}{app_id}:*"
        cursor = 0
        while True:
            cursor, keys = await redis.scan(cursor, match=pattern, count=200)
            for key in keys:
                digest = _digest_from_key(key)
                raw = await redis.get(key)
                ttl = await redis.ttl(key)
                payload: dict[str, Any] = {}
                if raw:
                    try:
                        payload = json.loads(raw)
                    except Exception:  # noqa: BLE001
                        payload = {}
                usage = payload.get("usage") or {}
                entries.append(
                    {
                        "key": digest,
                        "query": (payload.get("query") or "").strip(),
                        "answer": (payload.get("answer") or "")[:240],
                        "tokens_in": int(usage.get("tokens_in", 0) or 0),
                        "tokens_out": int(usage.get("tokens_out", 0) or 0),
                        "ttl": int(ttl if ttl and ttl > 0 else 0),
                        "enabled": digest not in disabled,
                        "custom": bool(payload.get("custom", False)),
                    }
                )
            if cursor == 0:
                break
        entries.sort(key=lambda e: e["query"].lower())
    except Exception as e:
        logger.warning("Redis cache list error: %s", e)
    return entries


async def set_cache_entry_enabled(
    redis: aioredis.Redis, app_id: str, cache_key: str, enabled: bool
) -> bool:
    """Enable/disable a single cached entry (deny-set membership)."""
    try:
        digest = _digest_from_key(cache_key)
        set_key = _disabled_set_key(app_id)
        if enabled:
            await redis.srem(set_key, digest)
        else:
            await redis.sadd(set_key, digest)
        return True
    except Exception as e:
        logger.warning("Redis cache enable/disable failed: %s", e)
        return False


async def delete_cached_response(
    redis: aioredis.Redis, app_id: str, cache_key: str
) -> int:
    """Delete a single cached entry and its disabled marker. Returns 1 if deleted."""
    count = 0
    try:
        count = await redis.delete(cache_key)
        await redis.srem(_disabled_set_key(app_id), _digest_from_key(cache_key))
    except Exception as e:
        logger.warning("Redis cache delete error: %s", e)
    return count


async def invalidate_app_cache(redis: aioredis.Redis, app_id: str) -> int:
    """Invalidate all cached queries for a given app_id (and its deny-set)."""
    count = 0
    try:
        pattern = f"{_CACHE_PREFIX}{app_id}:*"
        cursor = 0
        while True:
            cursor, keys = await redis.scan(cursor, match=pattern, count=100)
            if keys:
                await redis.delete(*keys)
                count += len(keys)
            if cursor == 0:
                break
        await redis.delete(_disabled_set_key(app_id))
    except Exception as e:
        logger.warning("Redis cache invalidate error: %s", e)
    return count