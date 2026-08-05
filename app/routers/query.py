"""Router for RAG Query execution endpoint."""

import logging
import re
import time
from typing import List, Optional, Tuple
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import verify_api_key
from app.config import get_settings
from app.database import get_db, get_redis
from app.models import App, Message, UsageLog
from app.schemas import ChunkScore, QueryRequest, QueryResponse, SourceChunk, UsageInfo
from app.services.agentic import agentic_query
from app.services.caching import get_cached_response, set_cached_response
from app.services.embedding import embed_query
from app.services.generation import build_context, generate_answer
from app.services.reranking import rerank_chunks, rerank_chunks_local
from app.services.retrieval import (
    _extract_lookup_tokens,
    _token_to_word_regex,
    hybrid_search,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query Pipeline"])

_LOOKUP_HINT_RE = re.compile(r"(price|cost|how much|worth|costs|pricing)\b", re.IGNORECASE)

_GREETING_RE = re.compile(
    r"^(hi+|hey|hello+|howdy|yo|good\s?(morning|afternoon|evening)|"
    r"what('s| is) up|sup|namaste|salam|assalam\s?u\s?alaikum|hola|bonjour)"
    r"[!.?]*$",
    re.IGNORECASE,
)
_GREETING_RESPONSES = [
    "Hi! I'm your product assistant. Ask me about prices, availability, or specs "
    "and I'll find the answer for you.",
    "Hello! How can I help you today? Try asking things like \"What's the price of "
    "the iPhone 14?\" or \"Is the MacBook in stock?\".",
    "Hey there! I can look up products, prices, and stock for you. What are you "
    "interested in?",
]
_IM_INTENT_RE = re.compile(r"\b(pric|cost|stock|buy|availab|spec|what|how|is|are|tell|show|recommend)\b", re.IGNORECASE)
_THANKS_RE = re.compile(r"^(thanks|thank you|ty|thx|great|awesome|perfect)[!.?]*$", re.IGNORECASE)
_BYE_RE = re.compile(r"^(bye+|goodbye|see you|cya|later|gtg)[!.?]*$", re.IGNORECASE)


def _try_greeting(query: str) -> Optional[str]:
    """Return an instant conversational reply for pure greetings/small-talk (0 tokens, no RAG/LLM)."""
    q = query.strip().lower()
    if _THANKS_RE.match(q):
        return "You're welcome! Let me know if you need anything else."
    if _BYE_RE.match(q):
        return "Goodbye! Feel free to come back anytime you have a product question."
    if _GREETING_RE.match(q):
        return _GREETING_RESPONSES[hash(q) % len(_GREETING_RESPONSES)]
    return None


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


_VARIANT_WORDS = {"pro", "max", "mini", "plus", "ultra", "air", "se", "xtreme", "lite"}
_VARIANT_SUFFIXES = re.compile(
    r"\b(?:pro\s?max|pro|max|mini|plus|ultra|air|se|xtreme|lite)\b",
    re.IGNORECASE,
)
_MEMORY_SUFFIXES = re.compile(r"\b\d+\s?(gb|tb)\b", re.IGNORECASE)
_BASE_ENTITY_RE = re.compile(r"\b([a-z][a-z0-9\-_ ]{1,40}?)\s+(\d{1,4})\b", re.IGNORECASE)
_HAVE_QUERY_RE = re.compile(
    r"\b(do you have|you got|have you got|got any|do u have|is .* available)\b", re.IGNORECASE
)
_STOCK_SUFFIXES = re.compile(r"\b(64|128|256|512|1024)\s?(gb|tb)\b", re.IGNORECASE)


def _parse_table_rows(content: str) -> List[dict]:
    """Parse a pipe-delimited catalog table chunk into product row dicts."""
    lines = content.strip().splitlines()
    if len(lines) < 2:
        return []
    header = [h.strip().lower() for h in lines[0].split("|")]
    name_idx = next((i for i, h in enumerate(header) if "name" in h), None)
    price_idx = next((i for i, h in enumerate(header) if "price" in h or "cost" in h), None)
    stock_idx = next((i for i, h in enumerate(header) if "stock" in h), None)
    id_idx = next((i for i, h in enumerate(header) if h == "id" or (h == "product_id")), None)
    if name_idx is None:
        return []
    rows = []
    for line in lines[1:]:
        cols = [c.strip() for c in line.split("|")]
        if len(cols) <= name_idx:
            continue
        rows.append(
            {
                "name": cols[name_idx],
                "price": cols[price_idx] if price_idx is not None and len(cols) > price_idx else "?",
                "stock": cols[stock_idx] if stock_idx is not None and len(cols) > stock_idx else "?",
                "id": cols[id_idx] if id_idx is not None and len(cols) > id_idx else "?",
            }
        )
    return rows


def _strip_variants(token: str) -> str:
    """Reduce an entity token to its base model name (e.g. 'iphone 14 pro 256gb' -> 'iphone 14')."""
    lowered = _MEMORY_SUFFIXES.sub(" ", token.lower()).strip()
    lowered = _VARIANT_SUFFIXES.sub(" ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    if lowered != token.lower():
        return lowered
    return None


def _asked_entity_from_query(query: str, base: str) -> str:
    """Rebuild the full product phrase the user asked for (base + variant words, e.g. 'iphone 14 pro')."""
    lowered = query.lower()
    pos = lowered.find(base)
    if pos == -1:
        return base
    rest = lowered[pos + len(base):]
    words: List[str] = []
    for w in re.findall(r"[a-z0-9]+", rest):
        if w in _VARIANT_WORDS or re.match(r"^\d{1,4}(?:gb|tb)$", w):
            words.append(w)
        else:
            break
    asked = (base + " " + " ".join(words)).strip()
    return asked


def _base_entity_from_query(query: str) -> Optional[str]:
    """Extract the single base-model entity (words + small number) from a query."""
    m = re.search(_BASE_ENTITY_RE, query)
    if not m:
        return None
    num = int(m.group(2))
    if not (1 <= num <= 10000):
        return None
    return f"{m.group(1).strip().lower()} {num}"


async def _try_closest_match(
    db: AsyncSession,
    app_id: UUID,
    query: str,
) -> Optional[Tuple[str, List[SourceChunk], List[str]]]:
    """Answer 'we don't have X, but Y (in/out of stock)' using nearest catalog models.

    Returns (reply, sources, used_chunk_ids) when a base-model nearest match is
    found, else None. Zero LLM tokens — data only.
    """
    tokens = _extract_lookup_tokens(query)
    base_candidates: List[str] = []
    for t in tokens:
        stripped = _strip_variants(t)
        b = (stripped or t)
        b = re.sub(r"[\-\.]+$", "", b).strip()
        if not re.search(r"\d", b):
            continue
        if b not in base_candidates:
            base_candidates.append(b)
    if not base_candidates:
        ent = _base_entity_from_query(query)
        if ent:
            base_candidates.append(ent)
    if len(base_candidates) != 1:
        return None

    base = base_candidates[0]
    base_num = int(re.search(r"(\d+)\s*$", base).group(1))
    asked = _asked_entity_from_query(query, base)
    family = base.split()[0] if base.split() else base

    patterns = [_token_to_word_regex(base)]
    where_clause = " OR ".join(["c.content ~* :p%d" % i for i in range(len(patterns))])
    params: dict[str, Any] = {"app_id": str(app_id), "limit": 50}
    for i, p in enumerate(patterns):
        params["p%d" % i] = p
    sql = text(f"""
        SELECT c.id AS chunk_id, c.content, c.document_id, d.source_uri
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id AND ({where_clause})
        LIMIT :limit
    """)
    res = await db.execute(sql, params)
    rows = res.mappings().all()

    # Fallback: base model isn't in the catalog at all — pull the whole family so we
    # can still compute the numerically nearest models.
    if not rows:
        fam_pattern = _token_to_word_regex(family)
        sql2 = text("""
            SELECT c.id AS chunk_id, c.content, c.document_id, d.source_uri
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.app_id = :app_id AND c.content ~* :fam
            LIMIT 200
        """)
        res2 = await db.execute(sql2, {"app_id": str(app_id), "fam": fam_pattern})
        rows = res2.mappings().all()

    if not rows:
        return None

    products: List[dict] = []
    chunk_meta: dict[str, dict] = {}
    used_chunk_ids: List[str] = []
    for row in rows:
        chunk_id = str(row["chunk_id"])
        chunk_meta[chunk_id] = dict(row)
        for p in _parse_table_rows(row["content"]):
            name = p["name"].strip()
            if not name or not name[0].isalpha():
                continue
            p["name"] = name
            p["chunk_id"] = chunk_id
            products.append(p)
            if chunk_id not in used_chunk_ids:
                used_chunk_ids.append(chunk_id)
    if not products:
        return None

    def _num_of(p: dict) -> int:
        m = re.search(r"(\d{1,4})\s*$", p["name"])
        return int(m.group(1)) if m else None

    def _stock_flag(p: dict) -> bool:
        return p["stock"].strip().lower() in ("true", "yes", "y", "1", "in stock")

    def _desc(p: dict) -> str:
        stock = "in stock" if _stock_flag(p) else "out of stock"
        price = f" ({p['price']})" if p["price"] != "?" else ""
        return f"{p['name']} — {stock}{price}"

    base_lower = base.lower()
    base_products = [p for p in products if p["name"].strip().lower() == base_lower]

    # Only fire when a variant was requested or the base itself is missing from the catalog.
    if base_products and asked.strip().lower() == base_lower:
        return None

    # Guard: the base's product family must actually exist in the catalog (e.g. "iphone"),
    # otherwise a generic token like "the 10" would spuriously match.
    if not any(p["name"].strip().lower().startswith(family) for p in products):
        return None

    candidates_pool = [p for p in products if _num_of(p) is not None]
    if not candidates_pool:
        return None
    candidates_pool.sort(key=lambda p: abs(_num_of(p) - base_num))
    nearest = candidates_pool[: min(3, len(candidates_pool))]

    asked_disp = asked if asked != base else base
    parts = [f"We don't carry \"{asked_disp}\" — that exact item isn't in our catalog."]

    if base_products:
        bp = base_products[0]
        parts.append(f"The closest we have is {_desc(bp)}.")
        in_stock_near = next(
            (p for p in nearest if _stock_flag(p) and p["name"].strip().lower() != base_lower),
            None,
        )
        if in_stock_near:
            parts.append(f"For an in-stock option, {_desc(in_stock_near)}.")
        has_in_stock = in_stock_near is not None
        in_stock_name = in_stock_near["name"] if in_stock_near else None
        in_stock_price = in_stock_near["price"] if in_stock_near else None
    else:
        closest = _num_of(nearest[0])
        if closest in (base_num - 1, base_num + 1):
            parts.append(f"We have {_desc(nearest[0])} instead.")
        else:
            parts.append(f"The closest model we carry is {_desc(nearest[0])}.")
        in_stock_near = next((p for p in nearest if _stock_flag(p)), None)
        if in_stock_near and _num_of(in_stock_near) != closest:
            parts.append(f"For an in-stock option, {_desc(in_stock_near)}.")
        has_in_stock = in_stock_near is not None
        in_stock_name = in_stock_near["name"] if in_stock_near else None
        in_stock_price = in_stock_near["price"] if in_stock_near else None

    if _HAVE_QUERY_RE.search(query):
        if has_in_stock:
            parts.append(
                f"So yes — while we don't carry \"{asked_disp}\", we do have "
                f"{in_stock_name} ({in_stock_price}) in stock."
            )
        else:
            parts.append(
                f"So no — we don't have \"{asked_disp}\" and the closest matches "
                f"({', '.join(p['name'] for p in nearest)}) are all out of stock."
            )

    reply = " ".join(parts)

    source_chunks = []
    seen = set()
    for p in nearest:
        chunk_id = p.get("chunk_id")
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        meta = chunk_meta.get(chunk_id)
        if meta:
            source_chunks.append(
                SourceChunk(
                    chunk_id=meta["chunk_id"],
                    content=meta["content"],
                    score=1.0,
                    document_source=meta["source_uri"],
                )
            )

    return reply, source_chunks, used_chunk_ids


def _sources_json(sources: List[SourceChunk]) -> List[dict]:
    """Compact source list for conversation persistence (no heavy content)."""
    return [
        {
            "chunk_id": str(s.chunk_id),
            "score": round(float(s.score), 4),
            "source": s.document_source,
        }
        for s in sources
    ]


def _fallback_answer(query: str, reranked: List[ChunkScore]) -> str:
    """Context-based fallback when the LLM is temporarily unavailable (e.g. rate-limited)."""
    if not reranked:
        return (
            "I wasn't able to find an answer in the knowledge base right now. "
            "Please try again in a moment."
        )
    top = reranked[0]
    content = top.content.strip()
    if "product_name" in content and "|" in content:
        snippet = "\n".join(content.splitlines()[:7])
    else:
        snippet = content[:400]
    return (
        f"Here's the most relevant information I found:\n\n{snippet}\n\n"
        "(A full answer couldn't be generated because the language service is temporarily unavailable.)"
    )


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

    # 0. Greeting / small-talk fast-path (pure conversational input, no RAG/LLM)
    greeting = _try_greeting(query_text)
    if greeting and not _IM_INTENT_RE.search(query_text):
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        log_entry = UsageLog(
            app_id=app.id,
            query=query_text,
            mode=effective_mode,
            tokens_in=0,
            tokens_out=0,
            latency_ms=elapsed_ms,
            cache_hit=False,
            retrieved_chunk_ids=[],
        )
        db.add(log_entry)
        db.add(Message(app_id=app.id, role="user", content=query_text, sources=[], meta={"mode": effective_mode}))
        db.add(Message(app_id=app.id, role="bot", content=greeting, sources=[], meta={}))
        await db.commit()
        return QueryResponse(
            answer=greeting,
            sources=[],
            usage=UsageInfo(
                tokens_in=0, tokens_out=0, latency_ms=elapsed_ms, chunks_used=0
            ),
            cached=False,
            tool_calls=None,
        )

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
        db.add(Message(app_id=app.id, role="user", content=query_text, sources=[], meta={"mode": effective_mode}))
        db.add(Message(
            app_id=app.id,
            role="bot",
            content=cached_payload.get("answer", ""),
            sources=cached_payload.get("sources", []),
            meta={"cache_hit": True},
        ))
        await db.commit()

        cached_payload["cached"] = True
        return cached_payload

    # 1.5 Closest-match fast-path: exact entity absent but nearest catalog model exists.
    closest = await _try_closest_match(db, app.id, query_text)
    if closest:
        reply, source_chunks, used_chunk_ids = closest
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        log_entry = UsageLog(
            app_id=app.id,
            query=query_text,
            mode=effective_mode,
            tokens_in=0,
            tokens_out=0,
            latency_ms=elapsed_ms,
            cache_hit=False,
            retrieved_chunk_ids=used_chunk_ids,
        )
        db.add(log_entry)
        db.add(Message(app_id=app.id, role="user", content=query_text, sources=[], meta={"mode": effective_mode}))
        db.add(Message(app_id=app.id, role="bot", content=reply, sources=_sources_json(source_chunks), meta={}))
        await db.commit()
        return QueryResponse(
            answer=reply,
            sources=source_chunks,
            usage=UsageInfo(
                tokens_in=0, tokens_out=0, latency_ms=elapsed_ms, chunks_used=len(source_chunks)
            ),
            cached=False,
            tool_calls=None,
        )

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
            # Reranking (local cross-encoder by default; LLM fallback) — skipped when an exact match was found (authoritative)
            if exact_match:
                reranked = candidates[: app.rerank_top_k or 5]
            else:
                if get_settings().RERANK_USE_LOCAL:
                    try:
                        reranked = await rerank_chunks_local(
                            query=query_text,
                            candidates=candidates,
                            top_k=app.rerank_top_k or 5,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Local rerank failed (%s); using LLM rerank", exc)
                        reranked = await rerank_chunks(
                            query=query_text,
                            candidates=candidates,
                            top_k=app.rerank_top_k or 5,
                        )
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

            # Synthesis LLM Generation (graceful fallback on transient LLM failure)
            try:
                gen_res = await generate_answer(
                    query=query_text,
                    context=context_str,
                    max_tokens=app.max_output_tokens or 800,
                    app_name=app.name,
                )
            except Exception as exc:
                logger.warning(
                    "LLM generation failed for app %s (%s); serving context-based fallback",
                    app.id,
                    exc,
                )
                gen_res = {
                    "answer": _fallback_answer(query_text, reranked),
                    "tokens_in": 0,
                    "tokens_out": 0,
                }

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
    db.add(Message(app_id=app.id, role="user", content=query_text, sources=[], meta={"mode": effective_mode}))
    db.add(Message(app_id=app.id, role="bot", content=answer, sources=_sources_json(sources), meta={"tokens_in": tokens_in, "tokens_out": tokens_out}))
    await db.commit()

    return response_obj
