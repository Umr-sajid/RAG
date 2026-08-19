"""Embedding service supporting local ONNX models (fastembed) or remote OpenAI-compatible APIs."""

import asyncio
import logging
from typing import Awaitable, Callable, Optional

import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)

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


async def _embed_remote(texts: list[str], progress_cb: Optional[ProgressCb] = None) -> list[list[float]]:
    """Embed texts via the configured OpenAI-compatible embedding API."""
    settings = get_settings()
    client = openai.AsyncOpenAI(
        api_key=settings.EMBEDDING_API_KEY,
        base_url=settings.EMBEDDING_BASE_URL,
    )

    all_embeddings = []
    batch_size = 32
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        embeddings = await _embed_batch(
            client, batch, settings.EMBEDDING_MODEL, settings.EMBEDDING_DIMENSION
        )
        all_embeddings.extend(embeddings)
        done = min(i + len(batch), total)
        if progress_cb is not None:
            await progress_cb(done, total)
        # Pace requests to stay within free-tier per-minute quotas.
        if i + batch_size < total:
            await asyncio.sleep(1.5)

    return all_embeddings


async def embed_texts(
    texts: list[str], progress_cb: Optional[ProgressCb] = None
) -> list[list[float]]:
    """Embed text strings using the configured embedding provider.

    ``progress_cb(done, total)`` is called after each completed batch so callers
    (file upload jobs) can report smooth, granular progress on large documents.
    """
    if not texts:
        if progress_cb is not None:
            await progress_cb(0, 0)
        return []

    if get_settings().EMBEDDING_PROVIDER == "local":
        return await _embed_local(texts, progress_cb)
    return await _embed_remote(texts, progress_cb)


async def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    embeddings = await embed_texts([text])
    return embeddings[0]
