"""Redis query response caching service with conversation-aware scoping.

Cache keys (versioned so pre-scoping entries are never served again):

* shared:  ``rag:cache:v2:{app_id}:g:{sha256(app_id:normalized_query)}``
* session: ``rag:cache:v2:{app_id}:s:{sha256(session_id)[:16]}:{digest}``

The digest is derived from the app id and normalized question only, so a single
disable marker (``rag:cache:v2:disabled:{app_id}``) applies to every scope for
that question.

Shared entries are answers generated without conversation history — they are
generic by construction and safe for every visitor. Session entries are answers
that may contain personal data (name, order details, follow-ups) and are only
ever read back for the same ``session_id``. Admin-authored custom entries are
shared and are served to everyone, including session-scoped callers.
"""

import hashlib
import json
import logging
import re
from typing import Any, Optional

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

_CACHE_PREFIX = "rag:cache:v2:"
_DISABLED_SET_PREFIX = "rag:cache:v2:disabled:"

_WS_RUN_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[?!.;…\"'“”'()\[\]]+$")


def normalize_query(query: str) -> str:
    """Canonical form used for cache keys: trim, collapse whitespace, strip
    trailing punctuation/quotes, lowercase. Display text keeps the original."""
    q = _WS_RUN_RE.sub(" ", (query or "").strip())
    q = _TRAILING_PUNCT_RE.sub("", q).strip()
    return q.lower()


def _query_digest(app_id: str, query: str) -> str:
    """Question-only digest — identical across cache scopes."""
    raw = f"{app_id}:{normalize_query(query)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _session_scope(session_id: str) -> str:
    """Short, non-reversible scope segment for a conversation thread."""
    return "s:" + hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


def _scope_segment(session_id: Optional[str]) -> str:
    return _session_scope(session_id) if session_id else "g"


def _make_key(app_id: str, query: str, scope: str) -> str:
    return f"{_CACHE_PREFIX}{app_id}:{scope}:{_query_digest(app_id, query)}"


def _make_cache_key(app_id: str, query: str, session_id: Optional[str] = None) -> str:
    """Generate the full cache key for a question in a cache scope."""
    return _make_key(app_id, query, _scope_segment(session_id))


def full_cache_key(app_id: str, relative_key: str) -> str:
    """Build a full Redis key from a console-facing relative key.

    Relative keys are ``g:{digest}`` (shared) or ``s:{scope}:{digest}``
    (session). A bare digest is accepted as a shared key for compatibility.
    """
    rel = relative_key if ":" in relative_key else f"g:{relative_key}"
    return f"{_CACHE_PREFIX}{app_id}:{rel}"


def relative_cache_key(full_key: str) -> str:
    """Return the console-facing key (everything after the app id prefix)."""
    rest = full_key[len(_CACHE_PREFIX):]
    return rest.split(":", 1)[1] if ":" in rest else rest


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


async def get_cached_response(
    redis: aioredis.Redis,
    app_id: str,
    query: str,
    session_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Retrieve a cached response from the shared or session-scoped cache.

    ``session_id=None`` reads the shared cache. Passing a session id reads only
    that conversation's private entries — never the shared one.
    """
    try:
        key = _make_cache_key(app_id, query, session_id)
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
    redis: aioredis.Redis,
    app_id: str,
    query: str,
    response: dict[str, Any],
    ttl: int = 7 * 24 * 3600,
    session_id: Optional[str] = None,
) -> bool:
    """Store a response in the shared or session-scoped cache.

    Skips the write when an entry for the same question in that scope already
    exists (returns False): re-asking never duplicates/rewrites it, keeps its
    original TTL, never flips a manually-disabled entry back on, and never
    clobbers a hand-written custom answer.
    """
    try:
        key = _make_cache_key(app_id, query, session_id)
        if await redis.exists(key):
            return False
        payload = dict(response)
        payload["query"] = query.strip()
        payload["scope"] = "session" if session_id else "shared"
        await redis.setex(key, ttl, json.dumps(payload))
        logger.info("Cache SET for app_id=%s, scope=%s, ttl=%ds", app_id, payload["scope"], ttl)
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
    """Store a hand-written question+answer as a shared custom cache entry.

    The entry is served exactly like a shared AI-cached answer, including to
    session-scoped callers (custom answers intentionally override personal
    cache). Returns the full Redis key.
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
            "scope": "shared",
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

    Changing the question re-keys the entry inside the same scope (shared or
    session). Returns the (possibly new) full Redis key, or None on failure.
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
                scope = relative_cache_key(cache_key).rsplit(":", 1)[0]
                await redis.delete(cache_key)
                await redis.srem(_disabled_set_key(app_id), _digest_from_key(cache_key))
                cache_key = _make_key(app_id, new_query, scope)
                payload["query"] = new_query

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
    """List shared cached responses for an app (for the cache manager UI).

    Session-scoped entries are intentionally hidden: they are private,
    short-lived, and would otherwise appear as duplicate questions.
    """
    entries: list[dict[str, Any]] = []
    try:
        disabled = set(await redis.smembers(_disabled_set_key(app_id)))
        pattern = f"{_CACHE_PREFIX}{app_id}:g:*"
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
                        "key": relative_cache_key(key),
                        "scope": "shared",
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
    """Enable/disable a question's cached answers in every scope (deny-set)."""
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
    """Invalidate every cached query (both scopes) for a given app_id."""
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
