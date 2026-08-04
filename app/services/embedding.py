"""Embedding service supporting local ONNX models (fastembed) or remote OpenAI-compatible APIs."""

import asyncio
import logging

import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)

_local_model = None
_local_lock = asyncio.Lock()


def _get_local_model():
    """Lazily load the shared fastembed model (cached singleton)."""
    global _local_model
    if _local_model is None:
        from fastembed import TextEmbedding

        _local_model = TextEmbedding(model_name=get_settings().EMBEDDING_MODEL)
    return _local_model


async def _embed_local(texts: list[str]) -> list[list[float]]:
    """Embed texts using the local fastembed ONNX model in a worker thread."""
    async with _local_lock:
        model = await asyncio.to_thread(_get_local_model)
        embeddings = await asyncio.to_thread(
            lambda: [v.tolist() for v in model.embed(texts)]
        )
    return embeddings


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


async def _embed_remote(texts: list[str]) -> list[list[float]]:
    """Embed texts via the configured OpenAI-compatible embedding API."""
    settings = get_settings()
    client = openai.AsyncOpenAI(
        api_key=settings.EMBEDDING_API_KEY,
        base_url=settings.EMBEDDING_BASE_URL,
    )

    all_embeddings = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embeddings = await _embed_batch(
            client, batch, settings.EMBEDDING_MODEL, settings.EMBEDDING_DIMENSION
        )
        all_embeddings.extend(embeddings)
        # Pace requests to stay within free-tier per-minute quotas.
        if i + batch_size < len(texts):
            await asyncio.sleep(1.5)

    return all_embeddings


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed text strings using the configured embedding provider."""
    if not texts:
        return []

    if get_settings().EMBEDDING_PROVIDER == "local":
        return await _embed_local(texts)
    return await _embed_remote(texts)


async def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    embeddings = await embed_texts([text])
    return embeddings[0]
