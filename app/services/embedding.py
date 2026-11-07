"""Embedding service supporting local ONNX models (fastembed) or remote OpenAI-compatible APIs.

Per-app BYOK: an app's embedding mode decides which provider produces its
vectors. 'local' (default) keeps the built-in BGE-small — behavior is
unchanged. 'same' reuses the app's effective AI (LLM) connection
credentials with an embedding model. 'preset' uses a saved
`embedding_presets` row. Only 384-dimension outputs are accepted (the
`chunks.embedding` column is fixed at Vector(384)), enforced by a probe
in the router before anything is saved.
"""

import asyncio
import logging
import time
from typing import Awaitable, Callable, List, Optional, Tuple

import openai
from sqlalchemy import select
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)

REQUIRED_DIMENSION = 384
PREFERRED_BATCH_SIZE = 32

_local_model = None
_local_lock = asyncio.Lock()

ProgressCb = Callable[[int, int], Awaitable[None]]


def _get_local_model():
    """Lazily load the shared fastembed model (cached singleton)."""
    global _local_model
    if _local_model is None:
        from fastembed import TextEmbedding

        _local_model = TextEmbedding(model_name=get_settings().EMBEDDING_MODEL)
    return _local_model


async def _embed_local(texts: list[str], progress_cb: Optional[ProgressCb] = None) -> list[list[float]]:
    """Embed texts using the local fastembed ONNX model in a worker thread.

    Local embedding is CPU-bound but fast; still batch it so callers get
    granular progress on very large documents instead of one atomic jump.
    """
    total = len(texts)
    if progress_cb is not None:
        await progress_cb(0, total)
    async with _local_lock:
        model = await asyncio.to_thread(_get_local_model)
        all_embeddings: list[list[float]] = []
        batch_size = 64
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            embeddings = await asyncio.to_thread(
                lambda b=batch: [v.tolist() for v in model.embed(b)]
            )
            all_embeddings.extend(embeddings)
            done = min(i + len(batch), total)
            if progress_cb is not None:
                await progress_cb(done, total)
    return all_embeddings


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=5, max=40))
async def _embed_batch(
    client: openai.AsyncOpenAI, batch: list[str], model: str, dimension: int
) -> list[list[float]]:
    """Embed a single batch via remote API with retries."""
    response = await client.embeddings.create(
        input=batch,
        model=model,
        dimensions=dimension,
    )
    return [data.embedding for data in response.data]


async def _embed_remote(
    texts: list[str],
    config: dict,
    progress_cb: Optional[ProgressCb] = None,
) -> list[list[float]]:
    """Embed texts via an OpenAI-compatible embedding API.

    ``config`` carries base_url / api_key / model / batch_size / pace_seconds.
    Every returned vector is validated against REQUIRED_DIMENSION first.
    """
    client = openai.AsyncOpenAI(
        api_key=config["api_key"],
        base_url=config.get("base_url") or get_settings().EMBEDDING_BASE_URL,
    )
    batch_size = int(config.get("batch_size") or PREFERRED_BATCH_SIZE)
    pace = float(config.get("pace_seconds") or 0)
    model = config["model"]

    all_embeddings = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        embeddings = await _embed_batch(client, batch, model, REQUIRED_DIMENSION)
        for emb in embeddings:
            if len(emb) != REQUIRED_DIMENSION:
                raise ValueError(
                    f"Model '{model}' returns {len(emb)}-dimension vectors but this "
                    f"knowledge base uses {REQUIRED_DIMENSION}. Use a model that fits."
                )
        all_embeddings.extend(embeddings)
        done = min(i + len(batch), total)
        if progress_cb is not None:
            await progress_cb(done, total)
        # Pace requests to stay within free-tier per-minute quotas.
        if pace > 0 and i + batch_size < total:
            await asyncio.sleep(pace)

    return all_embeddings


async def resolve_embedding_config(db, app) -> Optional[dict]:
    """Resolve the effective embedding connection for an app.

    Returns None for mode='local' (caller uses the built-in model). Otherwise
    a dict with base_url / api_key / model / batch_size / pace_seconds, or
    None when credentials are incomplete (caller falls back to local so a
    misconfigured app never hard-fails its queries).

    Precedence mirrors the LLM config: saved preset row > per-app fields >
    the effective AI connection ('same' mode) > provider env default.
    """
    mode = (getattr(app, "embedding_mode", None) or "local").lower()
    if mode == "local":
        return None

    from app.models import EmbeddingPreset, GlobalSetting, LlmPreset

    if mode == "preset":
        preset_id = getattr(app, "embedding_preset_id", None)
        if not preset_id:
            logger.warning("App %s mode=preset without a preset; using local", app.id)
            return None
        preset = await db.get(EmbeddingPreset, preset_id)
        if preset is None:
            logger.warning("App %s preset missing; using local", app.id)
            return None
        if not (preset.api_key or "").strip():
            logger.warning("App %s preset has no API key; using local", app.id)
            return None
        return {
            "base_url": preset.base_url or get_settings().EMBEDDING_BASE_URL,
            "api_key": preset.api_key,
            "model": (getattr(app, "embedding_model", None) or preset.model or "").strip(),
            "batch_size": int(preset.batch_size or PREFERRED_BATCH_SIZE),
            "pace_seconds": float(preset.pace_seconds if preset.pace_seconds is not None else 1.5),
        }

    # mode == "same": reuse the app's effective AI (LLM) connection.
    if not (getattr(app, "embedding_model", None) or "").strip():
        logger.warning("App %s mode=same without an embedding model; using local", app.id)
        return None

    llm_cfg = await _resolve_llm_connection(db, app)
    if llm_cfg is None:
        logger.warning("App %s mode=same but no AI connection configured; using local", app.id)
        return None
    return {
        "base_url": llm_cfg.get("base_url") or get_settings().EMBEDDING_BASE_URL,
        "api_key": llm_cfg.get("api_key") or get_settings().EMBEDDING_API_KEY,
        "model": app.embedding_model.strip(),
        "batch_size": PREFERRED_BATCH_SIZE,
        "pace_seconds": 1.5,
    }


async def _resolve_llm_connection(db, app) -> Optional[dict]:
    """Effective AI (LLM) connection for an app — mirrors query._resolve_llm_config.

    Preset -> per-app llm_* -> global singleton. Returns base_url/api_key
    when a DB-level override exists, else None (env defaults apply).
    """
    from app.models import GlobalSetting, LlmPreset

    def _pick(row) -> Optional[dict]:
        conn = getattr(row, "llm_connection", None)
        if conn == "local":
            if not getattr(row, "llm_base_url", None):
                return None
            return {"base_url": row.llm_base_url, "api_key": ""}
        if conn == "cloud":
            if not getattr(row, "llm_api_key", None):
                return None
            cfg = {"api_key": row.llm_api_key, "model": row.llm_model}
            if getattr(row, "llm_base_url", None):
                cfg["base_url"] = row.llm_base_url
            return cfg
        base_url = getattr(row, "llm_base_url", None)
        api_key = getattr(row, "llm_api_key", None)
        if base_url and api_key:
            return {"base_url": base_url, "api_key": api_key}
        if api_key:
            return {"api_key": api_key}
        return None

    if getattr(app, "llm_preset_id", None):
        try:
            preset = await db.get(LlmPreset, app.llm_preset_id)
        except Exception:  # noqa: BLE001
            preset = None
        if preset is not None:
            picked = _pick(preset)
            if picked:
                return picked
    pick = _pick(app)
    if pick:
        return pick
    try:
        stmt = select(GlobalSetting).where(GlobalSetting.id.is_(True))
        row = (await db.execute(stmt)).scalar_one_or_none()
    except Exception:  # noqa: BLE001
        row = None
    if row:
        return _pick(row)
    return None


async def embed_texts(
    texts: list[str],
    progress_cb: Optional[ProgressCb] = None,
    embedding_config: Optional[dict] = None,
    app=None,
    db=None,
) -> list[list[float]]:
    """Embed text strings.

    ``embedding_config`` is a resolved connection dict (see
    ``resolve_embedding_config``). ``app``+``db`` resolve it here for
    callers that hold both. Neither given → the server env default, i.e.
    local BGE-small unless the server itself is configured remote.
    ``progress_cb(done, total)`` is called after each completed batch so
    callers (file upload jobs) can report smooth, granular progress.
    """
    if not texts:
        if progress_cb is not None:
            await progress_cb(0, 0)
        return []

    if embedding_config is None and app is not None and db is not None:
        embedding_config = await resolve_embedding_config(db, app)

    if embedding_config is not None:
        model = (embedding_config.get("model") or "").strip()
        api_key = (embedding_config.get("api_key") or "").strip()
        if not model or not api_key:
            logger.warning("Incomplete embedding config (model/key); using local")
        else:
            return await _embed_remote(texts, embedding_config, progress_cb)

    if get_settings().EMBEDDING_PROVIDER == "local":
        return await _embed_local(texts, progress_cb)
    settings = get_settings()
    return await _embed_remote(
        texts,
        {
            "base_url": settings.EMBEDDING_BASE_URL,
            "api_key": settings.EMBEDDING_API_KEY,
            "model": settings.EMBEDDING_MODEL,
            "batch_size": PREFERRED_BATCH_SIZE,
            "pace_seconds": 1.5,
        },
        progress_cb,
    )


async def embed_query(text: str, embedding_config: Optional[dict] = None, app=None, db=None) -> list[float]:
    """Embed a single query string with the same config as document embeddings."""
    embeddings = await embed_texts([text], None, embedding_config, app, db)
    return embeddings[0]


async def list_embedding_models(
    base_url: str,
    api_key: str,
    timeout: float = 12.0,
) -> Tuple[bool, str, List[str]]:
    """Fetch model IDs from an OpenAI-compatible embeddings endpoint.

    Server-side only: the console passes the user's own credentials and the
    key never leaves the server. Returns ``(ok, message, models)``.
    """
    if not (api_key or "").strip():
        return False, "Enter your API key to load models.", []
    effective_base = (base_url or "").strip() or get_settings().EMBEDDING_BASE_URL
    try:
        client = openai.AsyncOpenAI(api_key=api_key.strip(), base_url=effective_base)
        listing = await asyncio.wait_for(client.models.list(), timeout=timeout)
        models = sorted({m.id for m in listing.data})
        if not models:
            return True, "Endpoint reached, but no models listed.", []
        return True, f"Found {len(models)} model(s).", models
    except asyncio.TimeoutError:
        return False, f"Model list timed out after {timeout:.0f}s — is the server running?", []
    except Exception as exc:  # noqa: BLE001
        return False, f"Could not fetch models: {str(exc)[:200]}", []


async def test_embedding_connection(
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 20.0,
) -> Tuple[bool, str, Optional[int], Optional[int]]:
    """Probe an embedding endpoint with one short text.

    Returns ``(ok, message, latency_ms, dimension)``. The dimension lets the
    console block incompatible models before anything is saved or indexed.
    """
    if not (api_key or "").strip():
        return False, "Enter your API key to test the connection.", None, None
    if not (model or "").strip():
        return False, "Pick a model first, then test.", None, None
    effective_base = (base_url or "").strip() or get_settings().EMBEDDING_BASE_URL
    client = openai.AsyncOpenAI(api_key=api_key.strip(), base_url=effective_base)
    started = time.perf_counter()
    try:
        response = await asyncio.wait_for(
            client.embeddings.create(input=["Hello"], model=model.strip(), dimensions=REQUIRED_DIMENSION),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        return False, f"Test timed out after {timeout:.0f}s.", None, None
    except Exception as exc:  # noqa: BLE001
        return False, f"Connection failed: {str(exc)[:200]}", None, None
    latency_ms = int((time.perf_counter() - started) * 1000)
    try:
        dim = len(response.data[0].embedding)
    except (IndexError, AttributeError):
        return False, "Endpoint answered but returned no embeddings.", latency_ms, None
    if dim != REQUIRED_DIMENSION:
        return False, (
            f"Model returns {dim} numbers per text but search needs {REQUIRED_DIMENSION}. "
            "Pick a different model — the list only shows ones that fit."
        ), latency_ms, dim
    return True, f"Connected — this model fits perfectly ({dim} numbers, {latency_ms} ms).", latency_ms, dim
