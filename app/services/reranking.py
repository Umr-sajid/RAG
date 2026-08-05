"""Reranking service: local cross-encoder (fast, offline) with LLM fallback."""

import asyncio
import json
import logging

import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.schemas import ChunkScore

logger = logging.getLogger(__name__)

_cross_encoder = None
_cross_encoder_lock = asyncio.Lock()


def _get_cross_encoder():
    """Lazily load the shared local cross-encoder reranker (cached singleton)."""
    global _cross_encoder
    if _cross_encoder is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _cross_encoder = TextCrossEncoder(
            model_name=get_settings().RERANK_LOCAL_MODEL
        )
    return _cross_encoder


async def rerank_chunks_local(
    query: str, candidates: list[ChunkScore], top_k: int = 5
) -> list[ChunkScore]:
    """Rerank candidate chunks with a local cross-encoder (ms-fast, offline)."""
    if not candidates or len(candidates) <= top_k:
        return candidates

    async with _cross_encoder_lock:
        model = await asyncio.to_thread(_get_cross_encoder)
        scores = await asyncio.to_thread(
            lambda: list(model.rerank(query, [c.content for c in candidates], batch_size=len(candidates)))
        )

    reranked = sorted(zip(candidates, scores), key=lambda cs: cs[1], reverse=True)
    return [ChunkScore(
        chunk_id=c.chunk_id,
        content=c.content,
        score=float(s),
        token_count=c.token_count,
        document_id=c.document_id,
        source_uri=c.source_uri,
        parent_chunk_id=c.parent_chunk_id,
        parent_content=c.parent_content,
    ) for c, s in reranked[:top_k]]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=5))
async def rerank_chunks(
    query: str, candidates: list[ChunkScore], top_k: int = 5
) -> list[ChunkScore]:
    """Rerank candidate chunks via a single batched cheap LLM call.

    Scores top candidate chunks from 1-10 for relevance to the user's query and returns top_k chunks.
    Falls back gracefully to original candidate ranking if LLM call fails.
    """
    if not candidates:
        return []

    if len(candidates) <= top_k:
        return candidates

    settings = get_settings()
    client = openai.AsyncOpenAI(
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
    )

    # Build batched scoring prompt
    prompt_lines = [
        f"Query: {query}",
        "",
        "Evaluate the relevance of each chunk to the query above.",
        "Assign a score from 1 (irrelevant) to 10 (highly relevant).",
        "Return a JSON object with a 'scores' array of objects containing 'index' (int) and 'score' (float).",
        "",
        "CHUNKS:",
    ]

    for idx, chunk in enumerate(candidates):
        snippet = chunk.content.replace("\n", " ")[:300]
        prompt_lines.append(f"[{idx}] {snippet}")

    prompt_text = "\n".join(prompt_lines)

    try:
        response = await client.chat.completions.create(
            model=settings.RERANK_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise search relevance reranker. Return ONLY valid JSON matching the requested structure.",
                },
                {"role": "user", "content": prompt_text},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=500,
        )

        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)
        scores_list = parsed.get("scores", [])

        score_dict: dict[int, float] = {}
        for item in scores_list:
            if isinstance(item, dict) and "index" in item and "score" in item:
                score_dict[int(item["index"])] = float(item["score"])

        # Re-score candidates
        reranked = []
        for idx, chunk in enumerate(candidates):
            llm_score = score_dict.get(idx, chunk.score)
            reranked.append(
                ChunkScore(
                    chunk_id=chunk.chunk_id,
                    content=chunk.content,
                    score=llm_score,
                    token_count=chunk.token_count,
                    document_id=chunk.document_id,
                    source_uri=chunk.source_uri,
                    parent_chunk_id=chunk.parent_chunk_id,
                    parent_content=chunk.parent_content,
                )
            )

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_k]

    except Exception as e:
        logger.warning("Reranking LLM call failed or returned unparseable JSON: %s", e)
        # Fallback to original RRF ranking order
        return candidates[:top_k]
