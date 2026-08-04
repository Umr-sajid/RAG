"""Router for RAG Query execution endpoint."""

import logging
import re
import time
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import verify_api_key
from app.config import get_settings
from app.database import get_db, get_redis
from app.models import App, UsageLog
from app.schemas import ChunkScore, QueryRequest, QueryResponse, SourceChunk, UsageInfo
from app.services.agentic import agentic_query
from app.services.caching import get_cached_response, set_cached_response
from app.services.embedding import embed_query
from app.services.generation import build_context, generate_answer
from app.services.reranking import rerank_chunks
from app.services.retrieval import hybrid_search

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query Pipeline"])

_LOOKUP_HINT_RE = re.compile(r"(price|cost|how much|worth|costs|pricing)\b", re.IGNORECASE)


def _try_structured_lookup(query: str, chunks: List[ChunkScore]) -> Optional[str]:
    """Attempt a direct structured answer from catalog/table chunks.

    Returns a formatted answer string if the query is a price/cost lookup and a
    matching record is found in the top chunks (pipe-delimited table rows), else None.
    """
    if not chunks or not _LOOKUP_HINT_RE.search(query):
        return None

    for chunk in chunks[:3]:
        lines = chunk.content.strip().splitlines()
        if len(lines) < 2:
            continue

        header = [h.strip().lower() for h in lines[0].split("|")]
        name_idx = next((i for i, h in enumerate(header) if "name" in h), None)
        if name_idx is None:
            name_idx = next((i for i, h in enumerate(header) if "product" in h and "id" not in h), None)
        price_idx = next((i for i, h in enumerate(header) if "price" in h or "cost" in h), None)
        stock_idx = next((i for i, h in enumerate(header) if "stock" in h), None)
        id_idx = next((i for i, h in enumerate(header) if "id" in h and "name" not in h), None)
        if name_idx is None or price_idx is None:
            continue

        # Entity token from query: alphanumeric phrase ending in a number.
        m = re.search(r"[A-Za-z][A-Za-z0-9\-_ ]{1,30}?\d[\d\-\.]*", query, re.IGNORECASE)
        target = m.group(0).strip().lower() if m else query.strip().lower()

        for line in lines[1:]:
            cols = [c.strip() for c in line.split("|")]
            if len(cols) <= max(name_idx, price_idx):
                continue
            name = cols[name_idx]
            price = cols[price_idx]
            if target in name.lower() or name.lower() in target:
                stock = cols[stock_idx] if stock_idx is not None and len(cols) > stock_idx else "?"
                pid = cols[id_idx] if id_idx is not None and len(cols) > id_idx else "?"
                return (
                    f"The price of {name} is {price}. "
                    f"(product ID: {pid}, in stock: {stock})"
                )
    return None


@router.post("/{app_id}", response_model=QueryResponse)
async def run_query(
    request: QueryRequest,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Execute end-to-end RAG query pipeline (Hybrid Search + RRF + Regex Boost + LLM Reranking + Agentic mode + Redis Cache)."""
    start_time = time.perf_counter()
    settings = get_settings()

    query_text = request.query.strip()
    effective_mode = request.mode or app.mode or "simple"
    effective_top_k = request.top_k or app.top_k or 15

    # 1. Check Redis Cache
    cached_payload = await get_cached_response(redis, str(app.id), query_text)
    if cached_payload:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        if isinstance(cached_payload.get("usage"), dict):
            cached_payload["usage"]["latency_ms"] = elapsed_ms

        # Log cached query hit to usage_logs
        log_entry = UsageLog(
            app_id=app.id,
            query=query_text,
            mode=effective_mode,
            tokens_in=cached_payload.get("usage", {}).get("tokens_in", 0),
            tokens_out=cached_payload.get("usage", {}).get("tokens_out", 0),
            latency_ms=elapsed_ms,
            cache_hit=True,
            retrieved_chunk_ids=[s["chunk_id"] for s in cached_payload.get("sources", [])],
        )
        db.add(log_entry)
        await db.commit()

        cached_payload["cached"] = True
        return cached_payload

    # 2. Embed Query
    query_embedding = await embed_query(query_text)

    tool_calls_log = None

    if effective_mode == "agentic":
        # 3a. Agentic RAG Pipeline
        agent_res = await agentic_query(
            db=db,
            redis=redis,
            app=app,
            query=query_text,
            query_embedding=query_embedding,
        )
        answer = agent_res["answer"]
        sources = [
            SourceChunk(
                chunk_id=c.chunk_id,
                content=c.content,
                score=c.score,
                document_source=c.source_uri,
            )
            for c in agent_res["sources"]
        ]
        used_chunk_ids = agent_res["used_chunk_ids"]
        tokens_in = agent_res["tokens_in"]
        tokens_out = agent_res["tokens_out"]
        tool_calls_log = agent_res["tool_calls"]

    else:
        # 3b. Simple RAG Pipeline
        # Hybrid search (BM25 + pgvector + RRF + Regex Boost + exact-match)
        candidates, exact_match = await hybrid_search(
            db=db,
            app_id=app.id,
            query=query_text,
            query_embedding=query_embedding,
            top_k=effective_top_k,
            regex_patterns=app.regex_boost_patterns,
        )

        # Direct structured lookup fast-path for catalog/price queries.
        direct_answer = _try_structured_lookup(query_text, candidates)
        if direct_answer:
            used_chunk_ids = [str(c.chunk_id) for c in candidates[: app.rerank_top_k or 5]]
            used_id_set = set(used_chunk_ids)
            answer = direct_answer
            tokens_in = 0
            tokens_out = 0
            sources = [
                SourceChunk(
                    chunk_id=c.chunk_id,
                    content=c.content,
                    score=c.score,
                    document_source=c.source_uri,
                )
                for c in candidates[: app.rerank_top_k or 5]
                if str(c.chunk_id) in used_id_set
            ]
        else:
            # LLM Reranking — skipped when an exact match was found (authoritative)
            if exact_match:
                reranked = candidates[: app.rerank_top_k or 5]
            else:
                reranked = await rerank_chunks(
                    query=query_text,
                    candidates=candidates,
                    top_k=app.rerank_top_k or 5,
                )

            # Context assembly capped at max_context_tokens
            context_str, used_chunk_ids = build_context(
                reranked, max_tokens=app.max_context_tokens or 2500
            )

            # Synthesis LLM Generation
            gen_res = await generate_answer(
                query=query_text,
                context=context_str,
                max_tokens=app.max_output_tokens or 800,
                app_name=app.name,
            )

            answer = gen_res["answer"]
            tokens_in = gen_res["tokens_in"]
            tokens_out = gen_res["tokens_out"]

            used_id_set = set(used_chunk_ids)
            sources = [
                SourceChunk(
                    chunk_id=c.chunk_id,
                    content=c.content,
                    score=c.score,
                    document_source=c.source_uri,
                )
                for c in reranked
                if str(c.chunk_id) in used_id_set
            ]

    elapsed_ms = int((time.perf_counter() - start_time) * 1000)

    usage_info = UsageInfo(
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=elapsed_ms,
        chunks_used=len(sources),
    )

    response_obj = QueryResponse(
        answer=answer,
        sources=sources,
        usage=usage_info,
        cached=False,
        tool_calls=tool_calls_log,
    )

    # 4. Cache result in Redis
    ttl = settings.DEFAULT_CACHE_TTL
    await set_cached_response(redis, str(app.id), query_text, response_obj.model_dump(mode="json"), ttl=ttl)

    # 5. Log usage in PostgreSQL database
    log_entry = UsageLog(
        app_id=app.id,
        query=query_text,
        mode=effective_mode,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=elapsed_ms,
        cache_hit=False,
        retrieved_chunk_ids=[str(s.chunk_id) for s in sources],
    )
    db.add(log_entry)
    await db.commit()

    return response_obj
