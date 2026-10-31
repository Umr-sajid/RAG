"""Unit tests for conversation-aware cache scoping (no DB, no network).

Run: /home/ubuntu/RAG/venv/bin/python -m pytest tests/test_caching.py -q
"""

import asyncio
import fnmatch
import sys

sys.path.insert(0, "/home/ubuntu/RAG-test")

from app.services import caching


class FakeRedis:
    """Minimal in-memory stand-in for the Redis methods caching.py uses."""

    def __init__(self):
        self.kv = {}
        self.ttls = {}
        self.sets = {}

    async def get(self, key):
        return self.kv.get(key)

    async def setex(self, key, ttl, value):
        self.kv[key] = value
        self.ttls[key] = ttl
        return True

    async def exists(self, key):
        return 1 if key in self.kv else 0

    async def delete(self, *keys):
        n = 0
        for k in keys:
            existed = k in self.kv or k in self.sets
            self.kv.pop(k, None)
            self.ttls.pop(k, None)
            self.sets.pop(k, None)
            if existed:
                n += 1
        return n

    async def ttl(self, key):
        return self.ttls.get(key, -2)

    async def sismember(self, key, member):
        return member in self.sets.get(key, set())

    async def sadd(self, key, *members):
        s = self.sets.setdefault(key, set())
        s.update(members)
        return len(members)

    async def srem(self, key, *members):
        s = self.sets.get(key, set())
        n = sum(1 for m in members if m in s)
        for m in members:
            s.discard(m)
        return n

    async def smembers(self, key):
        return set(self.sets.get(key, set()))

    async def scan(self, cursor=0, match=None, count=200):
        keys = [k for k in self.kv if match is None or fnmatch.fnmatchcase(k, match)]
        return (0, keys)


def run(coro):
    return asyncio.run(coro)


def _payload(answer="answer"):
    return {"answer": answer, "sources": [], "usage": {"tokens_in": 1, "tokens_out": 2}}


def test_normalize_query():
    assert caching.normalize_query("  What   is X ? ") == "what is x"
    assert caching.normalize_query("Prices?!") == "prices"
    assert caching.normalize_query("") == ""


def test_scope_key_shape_and_isolation():
    app = "app-1"
    shared = caching._make_cache_key(app, "What is X?")
    alice = caching._make_cache_key(app, "What is X?", session_id="alice")
    bob = caching._make_cache_key(app, "what is x", session_id="bob")
    assert ":g:" in shared
    assert ":s:" in alice and ":s:" in bob
    assert shared != alice and alice != bob
    assert alice == caching._make_cache_key(app, "WHAT IS X", session_id="alice")
    # Digest is question-only so one disable marker covers every scope.
    assert (
        caching._digest_from_key(shared)
        == caching._digest_from_key(alice)
        == caching._digest_from_key(bob)
    )


def test_relative_full_key_roundtrip():
    full = caching._make_cache_key("app-2", "hello", session_id="sess")
    rel = caching.relative_cache_key(full)
    assert rel.startswith("s:")
    assert caching.full_cache_key("app-2", rel) == full
    # Legacy bare digest is treated as a shared key.
    digest = caching._digest_from_key(full)
    assert caching.full_cache_key("app-2", digest).endswith(":g:" + digest)


def test_session_answer_never_visible_to_another_session_or_shared():
    async def go():
        r = FakeRedis()
        await caching.set_cached_response(
            r, "app", "what is my name", _payload("Your name is Ali"), session_id="alice"
        )
        assert (
            await caching.get_cached_response(
                r, "app", "what is my name", session_id="alice"
            )
        )["answer"] == "Your name is Ali"
        assert await caching.get_cached_response(
            r, "app", "what is my name", session_id="bob"
        ) is None
        assert await caching.get_cached_response(r, "app", "what is my name") is None

    run(go())


def test_shared_answer_stays_shared_and_private_to_shared_reads():
    async def go():
        r = FakeRedis()
        await caching.set_cached_response(r, "app", "what are your hours", _payload("9-5"))
        assert (await caching.get_cached_response(r, "app", "what are your hours"))[
            "answer"
        ] == "9-5"
        assert await caching.get_cached_response(
            r, "app", "what are your hours", session_id="alice"
        ) is None

    run(go())


def test_custom_answer_is_shared_and_flagged():
    async def go():
        r = FakeRedis()
        key = await caching.set_custom_response(r, "app", "price match", "Yes we match")
        assert key is not None
        got = await caching.get_cached_response(r, "app", "price match")
        assert got["answer"] == "Yes we match"
        assert got["custom"] is True
        assert got["scope"] == "shared"

    run(go())


def test_custom_edit_keeps_custom_flag():
    async def go():
        r = FakeRedis()
        key = await caching.set_custom_response(r, "app", "price match", "Yes we match")
        updated = await caching.update_cached_response(
            r, "app", key, new_answer="We price match within 30 days."
        )
        got = await caching.get_cached_response(r, "app", "price match")
        assert updated is not None
        assert got["custom"] is True
        assert got["answer"] == "We price match within 30 days."

    run(go())


def test_disable_blocks_every_scope_and_new_write_does_not_re_enable():
    async def go():
        r = FakeRedis()
        await caching.set_cached_response(r, "app", "q", _payload("shared"))
        await caching.set_cached_response(r, "app", "q", _payload("private"), session_id="a")
        key = caching._make_cache_key("app", "q")
        assert await caching.set_cache_entry_enabled(r, "app", key, False)
        assert await caching.get_cached_response(r, "app", "q") is None
        assert await caching.get_cached_response(r, "app", "q", session_id="a") is None
        # A different session writing the question must not undo the disable.
        await caching.set_cached_response(r, "app", "q", _payload("private2"), session_id="b")
        assert await caching.get_cached_response(r, "app", "q", session_id="b") is None
        assert await caching.get_cached_response(r, "app", "q") is None

    run(go())


def test_update_question_preserves_scope():
    async def go():
        r = FakeRedis()
        await caching.set_cached_response(
            r, "app", "what is my name", _payload("Ali"), session_id="alice"
        )
        old = caching._make_cache_key("app", "what is my name", session_id="alice")
        new = await caching.update_cached_response(
            r, "app", old, new_query="what is my full name"
        )
        assert new is not None
        assert ":s:" in new
        assert (await caching.get_cached_response(
            r, "app", "what is my full name", session_id="alice"
        ))["answer"] == "Ali"
        assert await caching.get_cached_response(r, "app", "what is my full name") is None
        assert await caching.get_cached_response(
            r, "app", "what is my full name", session_id="bob"
        ) is None

    run(go())


def test_list_returns_shared_entries_only_with_usable_keys():
    async def go():
        r = FakeRedis()
        await caching.set_cached_response(r, "app", "faq one", _payload("one"))
        await caching.set_cached_response(r, "app", "faq two", _payload("two"))
        await caching.set_cached_response(
            r, "app", "personal q", _payload("secret"), session_id="alice"
        )
        entries = await caching.list_cached_responses(r, "app")
        assert len(entries) == 2
        assert all(e["scope"] == "shared" for e in entries)
        assert all(e["key"].startswith("g:") for e in entries)
        for e in entries:
            assert await r.get(caching.full_cache_key("app", e["key"]))

    run(go())


def test_invalidate_clears_both_scopes_and_disable_set():
    async def go():
        r = FakeRedis()
        await caching.set_cached_response(r, "app", "faq", _payload("one"))
        await caching.set_cached_response(r, "app", "faq", _payload("two"), session_id="a")
        await caching.set_cache_entry_enabled(
            r, "app", caching._make_cache_key("app", "faq"), False
        )
        count = await caching.invalidate_app_cache(r, "app")
        assert count == 2
        assert await caching.get_cached_response(r, "app", "faq") is None
        assert await caching.get_cached_response(r, "app", "faq", session_id="a") is None
        assert await r.smembers("rag:cache:v2:disabled:app") == set()

    run(go())


def test_personal_query_markers():
    from app.routers.query import _PERSONAL_QUERY_RE

    for q in (
        "My name is Ali and what is the cheapest mouse you have to offer",
        "what is my name?",
        "what's my order status",
        "my email is ali@example.com",
        "call me later",
        "status of ORD-000001",
        "reach me on +92 300 1234567",
        "order 123456",
    ):
        assert _PERSONAL_QUERY_RE.search(q), q
    for q in (
        "what is the cheapest mouse you have to offer",
        "what are your opening hours",
        "I want to buy a keyboard",
        "what is your name",
        "what happened on 2026-10-31",
    ):
        assert not _PERSONAL_QUERY_RE.search(q), q
