"""Unit tests for BYOK embedding presets/mode (no DB, no network).

Run: /home/ubuntu/RAG/venv/bin/python -m pytest tests/test_embedding_byok.py -q
"""

import asyncio
import sys
from types import SimpleNamespace

sys.path.insert(0, "/home/ubuntu/RAG-test")

from app.services import embedding
from app.services.embedding import REQUIRED_DIMENSION


def run(coro):
    return asyncio.run(coro)


class FakeDB:
    """Minimal stand-in: get() returns preset/global rows; execute() returns app preset rows."""

    def __init__(self, preset=None, global_row=None):
        self.preset = preset
        self.global_row = global_row

    async def get(self, model, pk):
        if model.__name__ == "EmbeddingPreset":
            return self.preset
        if model.__name__ == "LlmPreset":
            return None
        return None

    async def execute(self, stmt):
        class R:
            def __init__(self, v):
                self._v = v

            def scalar_one_or_none(self):
                return self._v

        return R(self.global_row)


def _app(mode="local", preset_id=None, model=None):
    return SimpleNamespace(
        id="app-1",
        embedding_mode=mode,
        embedding_preset_id=preset_id,
        embedding_model=model,
        llm_connection=None,
        llm_base_url=None,
        llm_api_key=None,
        llm_model=None,
        llm_preset_id=None,
    )


def _preset(api_key="sk-xxxx", model="text-embedding-xyz"):
    return SimpleNamespace(
        api_key=api_key,
        base_url="https://api.example.com/v1",
        model=model,
        batch_size=32,
        pace_seconds=1.5,
        dimension=REQUIRED_DIMENSION,
    )


# --- resolve_embedding_config ---------------------------------------------

def test_local_mode_is_none():
    assert run(embedding.resolve_embedding_config(FakeDB(), _app("local"))) is None


def test_preset_mode_ok():
    from uuid import uuid4

    cfg = run(embedding.resolve_embedding_config(FakeDB(preset=_preset()), _app("preset", preset_id=uuid4())))
    assert cfg is not None
    assert cfg["api_key"] == "sk-xxxx"
    assert cfg["model"] == "text-embedding-xyz"
    assert cfg["base_url"] == "https://api.example.com/v1"


def test_preset_mode_model_override():
    from uuid import uuid4

    cfg = run(embedding.resolve_embedding_config(
        FakeDB(preset=_preset()), _app("preset", preset_id=uuid4(), model="override-model")))
    assert cfg["model"] == "override-model"


def test_preset_missing_falls_back_local():
    from uuid import uuid4

    assert run(embedding.resolve_embedding_config(FakeDB(preset=None), _app("preset", preset_id=uuid4()))) is None


def test_same_without_model_falls_back_local():
    assert run(embedding.resolve_embedding_config(FakeDB(), _app("same", model=None))) is None


def test_same_with_llm_override():
    app = _app("same", model="text-embedding-same")
    app.llm_api_key = "sk-llm"
    app.llm_model = "chat-model"
    cfg = run(embedding.resolve_embedding_config(FakeDB(), app))
    assert cfg is not None
    assert cfg["model"] == "text-embedding-same"
    assert cfg["api_key"] == "sk-llm"


# --- embed_texts routing + dimension guard ---------------------------------

def test_embed_empty():
    assert run(embedding.embed_texts([])) == []


def test_embed_local_routing(monkeypatch):
    async def fake_local(texts, cb=None):
        return [[0.1] * REQUIRED_DIMENSION for _ in texts]

    async def fake_remote(texts, cfg, cb=None):
        raise AssertionError("remote must not be called for local")

    monkeypatch.setattr(embedding, "_embed_local", fake_local)
    monkeypatch.setattr(embedding, "_embed_remote", fake_remote)
    out = run(embedding.embed_texts(["hello"], app=_app("local"), db=FakeDB()))
    assert len(out[0]) == REQUIRED_DIMENSION


def test_embed_remote_dimension_guard():
    class FakeResp:
        data = [SimpleNamespace(embedding=[0.1] * 768)]

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        class embeddings:
            @staticmethod
            async def create(**kw):
                return FakeResp()

    cfg = {"base_url": "https://x", "api_key": "sk", "model": "m384-mismatch", "batch_size": 1, "pace_seconds": 0}
    import openai

    orig = openai.AsyncOpenAI
    openai.AsyncOpenAI = FakeClient
    try:
        try:
            run(embedding._embed_remote(["hi"], cfg))
            raise AssertionError("expected dimension error")
        except ValueError as e:
            assert "384" in str(e)
    finally:
        openai.AsyncOpenAI = orig


def test_test_connection_dimension_gate():
    class FakeResp:
        data = [SimpleNamespace(embedding=[0.0] * 1536)]

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        class embeddings:
            @staticmethod
            async def create(**kw):
                return FakeResp()

    import openai

    orig = openai.AsyncOpenAI
    openai.AsyncOpenAI = FakeClient
    try:
        ok, msg, _lat, dim = run(embedding.test_embedding_connection("https://x", "sk", "big-model"))
        assert ok is False and dim == 1536 and "384" in msg
    finally:
        openai.AsyncOpenAI = orig


def test_test_connection_ok():
    class FakeResp:
        data = [SimpleNamespace(embedding=[0.0] * REQUIRED_DIMENSION)]

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        class embeddings:
            @staticmethod
            async def create(**kw):
                return FakeResp()

    import openai

    orig = openai.AsyncOpenAI
    openai.AsyncOpenAI = FakeClient
    try:
        ok, msg, _lat, dim = run(embedding.test_embedding_connection("https://x", "sk", "fits-model"))
        assert ok is True and dim == REQUIRED_DIMENSION
    finally:
        openai.AsyncOpenAI = orig


# --- schemas ---------------------------------------------------------------

def test_schema_mode_validation():
    from app.schemas import AppUpdate

    AppUpdate(embedding_mode="same")
    AppUpdate(embedding_mode="preset")
    try:
        AppUpdate(embedding_mode="bogus")
        raise AssertionError("expected validation error")
    except Exception:
        pass


def test_schema_preset_defaults():
    from app.schemas import EmbeddingPresetCreate

    p = EmbeddingPresetCreate(name="t", api_key="sk", model="m")
    assert p.base_url is None
