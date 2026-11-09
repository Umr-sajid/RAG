"""Router for RAG Query execution endpoint."""

import asyncio
import logging
import re
import time
from typing import List, Optional, Tuple
from uuid import UUID

import openai
from fastapi import APIRouter, Depends, HTTPException, status
from redis.asyncio import Redis
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from tenacity import RetryError

from app.auth import verify_api_key
from app.config import get_settings
from app.database import get_db, get_redis
from app.models import App, LlmPreset, Message, UsageLog, UserLlmSetting
from app.schemas import QueryRequest, QueryResponse, SourceChunk, UsageInfo
from app.services.agentic import agentic_query
from app.services.caching import get_cached_response, set_cached_response
from app.services.embedding import embed_query, resolve_embedding_config
from app.services.generation import DEFAULT_SYSTEM_PROMPT, build_context, generate_answer
from app.services import leadcapture
from app.services.limits import enforce_query_limits, record_usage
from app.services.reranking import rerank_chunks, rerank_chunks_local
from app.services.retrieval import hybrid_search
from app.utils import count_tokens

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query Pipeline"])


_PLAUSIBLE_LLM_URL_RE = re.compile(
    r"localhost|127\.0\.0\.1|0\.0\.0\.0|:[0-9]{2,5}|/v1|openai\.com|openrouter|"
    r"generativelanguage|googleapis|anthropic|azure|together|groq|mistral|"
    r"deepseek|cohere|perplexity|ollama",
    re.IGNORECASE,
)


def _looks_like_llm_endpoint(url: Optional[str]) -> bool:
    """True when a legacy base URL plausibly points at an LLM API server.

    Junk values that were never real endpoints (e.g. ``https://www.google.com``)
    must not silently override a valid global cloud config — they were the cause
    of mysterious ``NotFoundError`` (404) generation failures while the modal's
    connection test (which uses the user's own key/model) stayed green.
    """
    return bool(url and _PLAUSIBLE_LLM_URL_RE.search(url.strip()))


async def _resolve_llm_config(db: AsyncSession, app: App) -> Optional[dict]:
    """Resolve the effective LLM connection for an app.

    Precedence: assigned preset (app.llm_preset_id) -> per-app override
    (app.llm_*) -> the OWNING user's per-user default
    (``user_llm_settings`` — "Same AI for ALL MY apps", their own BYOK key)
    -> None (the caller turns this into HTTP 403: everyone must bring their
    own key; there is no house/global fallback any more).

    ``llm_connection`` makes cloud/local mutually exclusive:
    - "cloud" → the API key is used and base_url is left empty so the
      generation service falls back to the default provider URL.
    - "local"  → the base_url is used and api_key is left empty.

    Returns a dict with keys base_url / api_key / model (only populated keys),
    or None when the app's owner configured nothing.
    """
    def _pick(row) -> Optional[dict]:
        if row is None:
            return None
        conn = getattr(row, "llm_connection", None)
        if conn == "local":
            if not getattr(row, "llm_base_url", None):
                return None
            return {"base_url": row.llm_base_url, "model": row.llm_model}
        if conn == "cloud":
            if not getattr(row, "llm_api_key", None):
                return None
            cfg = {"api_key": row.llm_api_key, "model": row.llm_model}
            # Optional Base URL: empty = default provider, set = e.g. OpenRouter.
            if getattr(row, "llm_base_url", None):
                cfg["base_url"] = row.llm_base_url
            return cfg
        # Legacy rows without llm_connection: infer from what is populated.
        # ('none' is the blackout sentinel — never resolves to a connection.)
        if conn == "none":
            return None
        base_url = getattr(row, "llm_base_url", None)
        api_key = getattr(row, "llm_api_key", None)
        if base_url and api_key:
            return {"base_url": base_url, "api_key": api_key, "model": row.llm_model}
        if base_url and _looks_like_llm_endpoint(base_url):
            return {"base_url": base_url, "model": row.llm_model}
        if api_key:
            return {"api_key": api_key, "model": row.llm_model}
        return None

    # An assigned preset is the explicit choice: it wins over the legacy
    # per-app columns (which are cleared on assignment anyway).
    if getattr(app, "llm_preset_id", None):
        try:
            preset = await db.get(LlmPreset, app.llm_preset_id)
        except Exception:  # noqa: BLE001
            preset = None
        if preset is not None:
            preset_pick = _pick(preset)
            if preset_pick:
                return preset_pick
    pick = _pick(app)
    if pick:
        return pick
    # The owning user's per-user default ("Same AI for ALL MY apps").
    owner_id = getattr(app, "owner_id", None)
    if owner_id:
        try:
            stmt = select(UserLlmSetting).where(UserLlmSetting.user_id == owner_id)
            row = (await db.execute(stmt)).scalar_one_or_none()
        except Exception:  # noqa: BLE001
            row = None
        else:
            pick = _pick(row)
            if pick:
                return pick
    return None

# High-stakes policy language. Anything matching is routed straight to the
# RAG/LLM path (FAQ), never to the cheap catalog/budget/stock fast-paths, so a
# product number ('$13' / 'in stock') inside a refund/return question can never
# hijack the answer. Deliberately broad: casual money/return/timing/condition
# phrasing is treated as a policy question — mis-routing to the accurate FAQ path
# is far cheaper than a hallucinated catalog answer.
_REFUND_INTENT_RE = re.compile(
    r"\b("
    r"refund(?:s|ed|able)?|reimburse(?:ment)?|money[- ]?back|pay[- ]?back|"
    r"buy[- ]?back|give[- ]?back|get[- ]?back|take[- ]?back|ship[- ]?back|send[- ]?back|"
    r"return(?:s|ed)?|exchange|swap(?:ped)?|trade[- ]?in|warranty|guarantee|"
    r"polic(?:y|ies)|cancel(?:lation|led|s)?|claim(?:s)?|damage|damaged|broken|"
    r"defective|defect|fried|faulty|dead on arrival|\bdoa\b|replace(?:ment|ed)?|"
    r"regret|change my mind|not for me|stuck|stripp|clipped|deduct(?:ed|ion)?|"
    r"restock(?:ing)?|reject(?:ed|ion)?|denied|"
    r"sealed|unsealed|opened|unopened|unused|brand[- ]?new|battery|"
    r"receipt|invoice|courier|ship(?:ping|ped)?|deliver(?:y|ed)?|tax(?:es)?|"
    r"fee(?:s)?|charge(?:d)?|percent|day|days|week|weeks|window|deadline|late|"
    r"calendar|preorder|pre-order|deposit|in.?store|online|back"
    r")\b",
    re.IGNORECASE,
)

# Pure greeting / smalltalk. Anchored to the WHOLE trimmed query so a real
# question prefixed with "hi" ("hi, what's the price of X?") does NOT match —
# only queries that are essentially just a greeting get the AI greeting path.
_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+|yo+|hiya+|howdy|greetings|"
    r"good\s*(?:morning|afternoon|evening|day)|"
    r"how\s+are\s+you|how\s*'?s\s+it\s+going|what\s*'?s\s+up|"
    r"thank\s*(?:you)?|thanks|thx|\bty\b|cheers|"
    r"bye+|goodbye+|see\s+ya|later|"
    r"(?:i\s+)?have\s+a\s+question|can\s+you\s+help(?: me)?|"
    r"ok(?:ay)?|alright|sure|great|nice|awesome|perfect"
    r")[\s!.,?]*$",
    re.IGNORECASE,
)

# Personal-data cues in a question. When one appears — even on the first message
# of a session — its answer is cached privately for that conversation instead of
# in the shared per-app cache. Errs on the safe side: a false positive only
# costs a little cache sharing, never correctness.
_PERSONAL_QUERY_RE = re.compile(
    r"(?:"
    r"\b(?:"
    r"my\s+(?:name|email|e-mail|phone|mobile|number|address|order|account|"
    r"invoice|booking|appointment|password|details|info)|"
    r"name\s+is|call\s+me|what(?:'s|\s+is)\s+my|"
    r"remember\s+me|you\s+know\s+me"
    r")\b"
    r"|\b\d{6,}\b"
    r"|[\w.+-]+@[\w.-]+\.\w+"
    r"|\+?(?:\d[\s().-]*){9,}"
    r")",
    re.IGNORECASE,
)

# System prompt for greeting/smalltalk answers: warm, short, human — and never
# referencing retrieval/sources since there is no context behind it.
GREETING_SYSTEM_PROMPT = (
    "You are a friendly, professional assistant. The user sent a brief greeting "
    "or social message (e.g. hello, hi, thanks, bye, how are you). Reply warmly "
    "and naturally in ONE or TWO short sentences, in plain conversational English "
    "without markdown, bullets, or emojis. Acknowledge what they said (welcome a "
    "greeting, thank them back for a thanks, say goodbye for a goodbye) and invite "
    "them to ask about the products or services available. Never mention retrieval, "
    "sources, documents, or the knowledge base."
)


def _greeting_fallback(query: str) -> str:
    """Offline greeting used only if the LLM itself fails to answer."""
    q = query.strip().lower()
    if any(w in q for w in ("thank", "thx", "ty", "cheers")):
        return "You're welcome! Let me know if you need anything else."
    if any(w in q for w in ("bye", "goodbye", "see ya", "later")):
        return "Goodbye! Feel free to come back anytime."
    if "how are you" in q:
        return "I'm doing great, thanks for asking! How can I help you today?"
    return "Hello! How can I help you today?"


# Conversation memory: how many recent exchanges to feed the LLM so it keeps
# track of what is going on in the chat, and the token budget for that block.
CONVERSATION_HISTORY_PAIRS = 10
CONVERSATION_HISTORY_MAX_TOKENS = 2000


async def _load_conversation_history(
    db: AsyncSession,
    app_id: UUID,
    session_id: Optional[str] = None,
    pairs: int = CONVERSATION_HISTORY_PAIRS,
    max_tokens: int = CONVERSATION_HISTORY_MAX_TOKENS,
) -> str:
    """Return the last ``pairs`` customer-question + AI-answer exchanges.

    Memory is isolated per ``session_id`` (thread): each end-user's conversation
    is only ever fed its own history. Requests without a session_id are answered
    statelessly — they never read (or mix) another person's messages.

    The current query is stored only AFTER it is answered, so at generation time
    this is always the *previous* conversation. Oldest entries are dropped first
    when the block exceeds ``max_tokens`` so the freshest context always fits.
    """
    if not session_id:
        return ""
    res = await db.execute(
        select(Message.content, Message.role)
        .where(Message.app_id == app_id, Message.session_id == session_id)
        .order_by(Message.id.desc())
        .limit(pairs * 2)
    )
    rows = res.all()
    if not rows:
        return ""
    lines: List[str] = []
    used = 0
    for content, role in rows:  # newest-first already
        prefix = "Customer" if role == "user" else "Assistant"
        line = f"{prefix}: {content}\n"
        cost = count_tokens(line)
        if used + cost > max_tokens:
            continue  # drop older messages beyond the budget, keep the newest
        lines.append(line)
        used += cost
    if not lines:
        return ""
    lines.reverse()  # chronological, oldest first
    return (
        "[Conversation history — recent exchanges, oldest first]\n"
        + "".join(lines)
    )


async def _has_conversation_history(
    db: AsyncSession, app_id: UUID, session_id: Optional[str]
) -> bool:
    """Cheap existence check used to decide the cache scope before answering.

    Any prior message in this thread means the answer may be personalized, so
    its cache entry must stay private to the session.
    """
    if not session_id:
        return False
    try:
        res = await db.execute(
            select(Message.id)
            .where(Message.app_id == app_id, Message.session_id == session_id)
            .limit(1)
        )
        return res.first() is not None
    except Exception as e:  # noqa: BLE001
        logger.warning("Conversation history check failed for app %s: %s", app_id, e)
        return True  # fail safe: treat as personalized → session-scoped cache


def _with_memory_instruction(system_prompt: Optional[str], history: str) -> str:
    """Augment the answering system prompt so a follow-up that refers to the
    current chat ('it', 'that', 'what did you just say') is answered from the
    conversation history instead of an unrelated retrieved snippet."""
    if not history:
        return system_prompt or ""
    instruction = (
        "\n\n######### CONVERSATION MEMORY\n"
        "A '[Conversation history]' block precedes the source context in the user "
        "message. It is the verbatim record of your previous replies to this customer. "
        "If the current question refers to a product, price, figure, or topic you just "
        "discussed ('it', 'that', 'the one you mentioned', 'what did you just tell me'), "
        "answer from the conversation history and treat it as ground truth — do not let "
        "unrelated retrieved snippets override it."
    )
    return (system_prompt or DEFAULT_SYSTEM_PROMPT) + instruction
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


def _friendly_llm_error(exc: Exception) -> str:
    """Human-readable one-liner for a generation failure, for on-screen display.

    OpenAI SDK errors carry a structured ``message``; connection-level failures
    (DNS, TLS, 404 HTML pages, etc.) surface as bare exceptions whose string is
    either empty or an HTML dump — neither is useful in the chat UI. Return a
    short, actionable explanation instead.
    """
    if isinstance(exc, asyncio.TimeoutError):
        return (
            "The language model took too long to respond. If you're using a "
            "cloud provider, the model or plan may be slow right now; try again "
            "or pick a faster model."
        )
    # tenacity wraps the last underlying exception in a RetryError after the
    # retry budget is exhausted — unwrap it so we can classify the real cause.
    if isinstance(exc, RetryError):
        try:
            exc = exc.last_attempt.result()
        except BaseException as inner:  # noqa: BLE001
            exc = inner
    if isinstance(exc, openai.NotFoundError):
        return (
            "The model name was not found by the API provider (404). Check that "
            "the model selected in the app's LLM settings actually exists for "
            "your account/key."
        )
    if isinstance(exc, openai.AuthenticationError):
        return "The API key was rejected (401). Double-check it in the app's LLM settings."
    if isinstance(exc, openai.PermissionDeniedError):
        return "The API key is not authorized for this model (403). Check plan/region access."
    if isinstance(exc, openai.RateLimitError):
        return "Rate limit hit (429) — the provider is throttling requests. Wait a moment and try again."
    msg = (getattr(exc, "message", None) or str(exc) or "").strip()
    if not msg or "<!DOCTYPE" in msg or "<html" in msg.lower():
        return (
            "The language model could not be reached. Check the app's LLM "
            "connection settings (API key / Base URL / model) and try again."
        )
    return msg[:300]


def _llm_error_response(exc: Exception) -> HTTPException:
    """Return an actionable HTTP error when the answering LLM fails.

    A failure to generate a real answer is NEVER downgraded to a context-snippet
    fallback message — a half-answer about the wrong chunk is worse than a clear
    error. Map the underlying cause to a status code:
        429 rate limit (quota), 401 bad key, 403 not authorized,
        502 model/provider 404, 503 timeout / unreachable.
    """
    if isinstance(exc, asyncio.TimeoutError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_friendly_llm_error(exc),
        )
    if isinstance(exc, RetryError):
        try:
            exc = exc.last_attempt.result()
        except BaseException as inner:  # noqa: BLE001
            exc = inner
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    if isinstance(exc, openai.RateLimitError):
        status_code = status.HTTP_429_TOO_MANY_REQUESTS
    elif isinstance(exc, openai.AuthenticationError):
        status_code = status.HTTP_401_UNAUTHORIZED
    elif isinstance(exc, openai.PermissionDeniedError):
        status_code = status.HTTP_403_FORBIDDEN
    elif isinstance(exc, openai.NotFoundError):
        status_code = status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=status_code, detail=_friendly_llm_error(exc))


async def _run_query_impl(
    request: QueryRequest,
    app: App,
    db: AsyncSession,
    redis: Redis,
):
    """Execute end-to-end RAG query pipeline (Hybrid Search + RRF + Regex Boost + LLM Reranking + Agentic mode + Redis Cache)."""
    start_time = time.perf_counter()
    settings = get_settings()

    # Account gates BEFORE any work: disabled-account kill switch, per-account
    # rate limiting, and the lifetime token quota. Raises 403/429. Covers the
    # webhook path too (webhooks call run_query directly). The owning user is
    # returned for post-answer usage accounting.
    owner = await enforce_query_limits(db, redis, app)

    query_text = request.query.strip()
    effective_mode = request.mode or app.mode or "simple"
    effective_top_k = request.top_k or app.top_k or 15

    # High-stakes policy questions (refund/return/exchange/warranty/policy) get a
    # wider search pool with topical boosting so the FAQ/LLM path answers them
    # from the real knowledge base content.
    policy_intent = _REFUND_INTENT_RE.search(query_text)

    # Pure greeting/smalltalk ("hi", "thanks", "goodbye"…) is answered by the AI
    # too — with a greeting prompt and no context — so it never falls back to the
    # canned "couldn't find anything" message.
    greeting_intent = bool(_GREETING_RE.match(query_text))

    # Effective LLM connection for this app. Everyone must bring their own
    # key: preset -> per-app custom -> owner's "Same AI for ALL MY apps"
    # default — otherwise Hard 403 (no house/global fallback exists).
    llm_config = await _resolve_llm_config(db, app)
    if not llm_config:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No AI selected for this app — pick one of your saved connections in AI Settings (top-bar API button).",
        )

    # Effective embedding connection for this app (default = local model).
    emb_config = await resolve_embedding_config(db, app)

    # Generation wall-clock budget. Cloud providers get a configurable default
    # (GENERATION_TIMEOUT_SECONDS, 25s) — long enough for a real answer (full
    # context + up to 800 output tokens routinely takes 5-15s on free tiers)
    # but short enough that a throttled request fails fast. Local/self-hosted
    # LLM servers (LLaMA, Ollama) are slower, so they get 90s.
    generation_timeout = float(settings.GENERATION_TIMEOUT_SECONDS)
    if llm_config:
        try:
            host = (llm_config.get("base_url") or "").lower()
            if host.startswith("http://") or "localhost" in host or "127.0.0.1" in host or "0.0.0.0" in host:
                generation_timeout = 90.0
        except Exception:  # noqa: BLE001
            pass

    # Per-app defaults for cache and memory behavior. Each app stores its own
    # 'Cache Qs' (store), 'Use cache' (read), and memory-depth defaults set from
    # the console; any explicit request-level value overrides them. The master
    # cache_enabled switch still gates everything below.
    use_cache = request.use_cache if request.use_cache is not None else app.cache_use_default
    store_cache = request.store_cache if request.store_cache is not None else app.cache_store_default
    history_pairs = request.history_pairs or app.history_pairs_default or CONVERSATION_HISTORY_PAIRS

    # Cache scoping: an answer that may be personalized (the thread has prior
    # messages, or the question itself carries personal data) is cached only
    # for that session. Plain, history-free questions use the shared per-app
    # cache. A personal question without a session id is never cached.
    personal_query = bool(_PERSONAL_QUERY_RE.search(query_text))
    has_history = False
    if app.cache_enabled and (use_cache or store_cache):
        has_history = await _has_conversation_history(db, app.id, request.session_id)
    session_scope = has_history or personal_query
    cache_readable = app.cache_enabled and use_cache and (not session_scope or bool(request.session_id))
    cache_writable = app.cache_enabled and store_cache and (not session_scope or bool(request.session_id))

    # 1. Check Redis Cache — only if the app has caching enabled AND the request
    # explicitly asked to reuse cached answers (chat "use cached" on). No cache
    # read happens by default — fresh answers are always generated unless the
    # caller opts in with use_cache: true.
    cached_payload = None
    if cache_readable:
        if session_scope:
            # Admin-authored custom answers are shared and authoritative; serve
            # them even inside a personalized thread. Auto shared answers are
            # never served here (they could miss the thread's context).
            shared_payload = await get_cached_response(redis, str(app.id), query_text)
            if shared_payload and shared_payload.get("custom"):
                cached_payload = shared_payload
            else:
                cached_payload = await get_cached_response(
                    redis, str(app.id), query_text, session_id=request.session_id
                )
        else:
            cached_payload = await get_cached_response(redis, str(app.id), query_text)
    if cached_payload:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        if isinstance(cached_payload.get("usage"), dict):
            cached_payload["usage"]["latency_ms"] = elapsed_ms
            # A cached answer consumed no new tokens — report 0 so the chat
            # badge and dashboard reflect the true cost of a cache hit.
            cached_payload["usage"]["tokens_in"] = 0
            cached_payload["usage"]["tokens_out"] = 0

        # Log cached query hit to usage_logs (zero tokens — nothing was generated)
        log_entry = UsageLog(
            app_id=app.id,
            query=query_text,
            mode=effective_mode,
            tokens_in=0,
            tokens_out=0,
            latency_ms=elapsed_ms,
            cache_hit=True,
            retrieved_chunk_ids=[s["chunk_id"] for s in cached_payload.get("sources", [])],
        )
        db.add(log_entry)
        db.add(Message(app_id=app.id, role="user", content=query_text, sources=[], session_id=request.session_id, meta={"mode": effective_mode}))
        db.add(Message(
            app_id=app.id,
            role="bot",
            content=cached_payload.get("answer", ""),
            sources=cached_payload.get("sources", []),
            session_id=request.session_id,
            meta={"cache_hit": True},
        ))
        await db.commit()

        # Cache hits cost zero tokens, but keep accounting exact anyway.
        await record_usage(redis, app, owner, 0, 0)

        cached_payload["cached"] = True
        return cached_payload

    # Conversation memory: always feed the last few exchanges to the LLM so it
    # remembers what is going on in the chat (fresh questions get fresh context;
    # cached hits above return early and don't need it). Scoped to the caller's
    # session_id — no session_id means a stateless, memory-free request.
    history = await _load_conversation_history(
        db,
        app.id,
        request.session_id,
        pairs=history_pairs,
    )

    # 1b. Pure greeting/smalltalk short-circuit — AI-generated warm reply, no
    #     search/embedding needed (the cache read above already applied).
    #     600 tokens: reasoning models (e.g. gemini-3.6-flash) burn hidden
    #     reasoning tokens first — a tiny budget gets cut mid-sentence
    #     (finish_reason=length), yielding empty/"No response generated".
    if greeting_intent:
        try:
            gen_res = await generate_answer(
                query=query_text,
                context=history,
                max_tokens=600,
                app_name=app.name,
                timeout=generation_timeout,
                system_prompt=_with_memory_instruction(GREETING_SYSTEM_PROMPT, history),
                llm_config=llm_config,
            )
        except Exception as exc:
            logger.warning(
                "Greeting generation failed for app %s (%s); using friendly fallback",
                app.id,
                exc,
            )
            gen_res = {
                "answer": _greeting_fallback(query_text),
                "tokens_in": 0,
                "tokens_out": 0,
            }
        answer = gen_res["answer"]
        tokens_in = gen_res["tokens_in"]
        tokens_out = gen_res["tokens_out"]
        sources: List[SourceChunk] = []
        tool_calls_log = None
        used_chunk_ids: List[str] = []
        gen_error = None

    else:
        # 2. Embed Query
        query_embedding = await embed_query(query_text, emb_config)

        tool_calls_log = None
        gen_error = None

        if effective_mode == "agentic":
            # 3a. Agentic RAG Pipeline
            try:
                agent_res = await agentic_query(
                    db=db,
                    redis=redis,
                    app=app,
                    query=query_text,
                    query_embedding=query_embedding,
                    llm_config=llm_config,
                    embedding_config=emb_config,
                    history=history,
                )
            except Exception as exc:
                # Answering-LLM failures inside the agentic loop must surface as a
                # clean error too (never a fallback message). Only LLM/timeout/retry
                # causes are translated; everything else re-raises as-is.
                if isinstance(exc, (openai.OpenAIError, asyncio.TimeoutError, RetryError)):
                    raise _llm_error_response(exc) from exc
                raise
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
            # Wide-pool search for policy/FAQ questions: retrieve deep, disable the
            # numeric exact-match hijack, and topically boost policy chunks so the
            # real Q&A content is never outscored by section headings.
            search_top_k = effective_top_k
            search_patterns = list(app.regex_boost_patterns or [])
            rerank_k = app.rerank_top_k or 5
            context_budget = app.max_context_tokens or 2500
            exact_enabled = True
            if policy_intent:
                search_top_k = max(search_top_k, 40)
                rerank_k = max(rerank_k, 8)
                context_budget = max(context_budget, 4000)
                exact_enabled = False
                search_patterns.append(
                    {"pattern": r"\b(refund|return|day(s)?|within|window|deduct|shipping|courier|receipt|invoice|exchange|cancel|deposit|stock|purchase)\b", "boost": 2.2}
                )

            # Hybrid search (BM25 + pgvector + RRF + Regex Boost + exact-match)
            candidates, exact_match = await hybrid_search(
                db=db,
                app_id=app.id,
                query=query_text,
                query_embedding=query_embedding,
                top_k=search_top_k,
                regex_patterns=search_patterns,
                exact_match_lookup=exact_enabled,
            )

            # Reranking (local cross-encoder by default; LLM fallback) — skipped when an exact match was found (authoritative).
            # Only the top of the retrieval pool is reranked: the local
            # cross-encoder costs ~160ms/chunk on CPU, so reranking all 40
            # policy-pool candidates alone takes ~6s. The RRF order already
            # surfaces the relevant chunks, so capping the pool keeps quality
            # while cutting the response time dramatically.
            rerank_pool = candidates[: max(rerank_k + 4, 12)]
            if exact_match:
                reranked = rerank_pool[:rerank_k]
            else:
                if get_settings().RERANK_USE_LOCAL:
                    try:
                        reranked = await rerank_chunks_local(
                            query=query_text,
                            candidates=rerank_pool,
                            top_k=rerank_k,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Local rerank failed (%s); using LLM rerank", exc)
                        reranked = await rerank_chunks(
                            query=query_text,
                            candidates=rerank_pool,
                            top_k=rerank_k,
                        )
                else:
                    reranked = await rerank_chunks(
                        query=query_text,
                        candidates=rerank_pool,
                        top_k=rerank_k,
                    )

            # Context assembly capped at max_context_tokens. Conversation memory
            # is always included first so the AI remembers what is going on.
            context_str, used_chunk_ids = build_context(
                reranked, max_tokens=context_budget
            )
            if history:
                context_str = f"{history}\n\n{context_str}".strip()

            # Happy-path: no usable context — never let the LLM hallucinate.
            if not context_str.strip():
                answer = (
                    "I couldn't find anything relevant in the knowledge base to answer "
                    "that. Could you rephrase your question?"
                )
                tokens_in = tokens_out = 0
            else:
                # Synthesis LLM Generation. If the answering LLM fails for ANY
                # reason (quota/rate-limit, bad key, model 404, timeout, network),
                # surface a real error instead of a context-snippet fallback — a
                # half-answer pulled from an unrelated chunk is worse than a clear
                # "try again" error. Webhooks inherit this automatically.
                try:
                    gen_res = await generate_answer(
                        query=query_text,
                        context=context_str,
                        max_tokens=app.max_output_tokens or 800,
                        app_name=app.name,
                        timeout=generation_timeout,
                        system_prompt=_with_memory_instruction(
                            app.system_prompt or None, history
                        ),
                        llm_config=llm_config,
                    )
                except Exception as exc:
                    logger.warning(
                        "LLM generation failed for app %s (%s); returning an error instead of a fallback",
                        app.id,
                        exc,
                    )
                    raise _llm_error_response(exc) from exc

                answer = gen_res["answer"]
                tokens_in = gen_res["tokens_in"]
                tokens_out = gen_res["tokens_out"]
                gen_error = gen_res.get("error")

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

    # Surface only the most relevant source chunks — low-score FAQ/policy
    # neighbors (price rules, comparison helpers, etc.) add noise and bury the
    # chunk that actually supports the answer.
    MAX_SOURCES = 3
    shown_sources = sorted(sources, key=lambda s: s.score, reverse=True)[:MAX_SOURCES]

    usage_info = UsageInfo(
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=elapsed_ms,
        chunks_used=len(shown_sources),
    )

    response_obj = QueryResponse(
        answer=answer,
        sources=shown_sources,
        usage=usage_info,
        cached=False,
        tool_calls=tool_calls_log,
        error=gen_error,
    )

    # 4. Cache result in Redis — only when the caller explicitly opted in to
    #    caching this question (chat "cache questions" on) AND the app has
    #    caching enabled. Personalized answers are written to the session-scoped
    #    cache only; shared entries are always history-free. Also never cache a
    #    refusal, a fallback, or a "cannot be determined" reply: those aren't
    #    worth serving to everyone for days, and a corrected answer must not be
    #    masked by a cached low-quality one.
    ttl = max(settings.DEFAULT_CACHE_TTL, settings.AUTO_CACHE_TTL_SECONDS)
    low_quality = (
        ("couldn't find anything" in answer.lower())
        or ("cannot be determined" in answer.lower())
        or ("isn't available" in answer.lower())
        or answer.startswith("Here's the most relevant information I found")
        or not answer.strip()
    )
    if not low_quality and cache_writable:
        payload = response_obj.model_dump(mode="json")
        if session_scope:
            await set_cached_response(
                redis,
                str(app.id),
                query_text,
                payload,
                ttl=min(ttl, settings.SESSION_CACHE_TTL_SECONDS),
                session_id=request.session_id,
            )
        else:
            await set_cached_response(redis, str(app.id), query_text, payload, ttl=ttl)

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
    db.add(Message(app_id=app.id, role="user", content=query_text, sources=[], session_id=request.session_id, meta={"mode": effective_mode}))
    db.add(Message(app_id=app.id, role="bot", content=answer, sources=_sources_json(sources), session_id=request.session_id, meta={"tokens_in": tokens_in, "tokens_out": tokens_out}))
    await db.commit()

    # Feed the real token cost into the account's lifetime quota counter.
    await record_usage(redis, app, owner, tokens_in, tokens_out)

    return response_obj


@router.post("/{app_id}", response_model=QueryResponse)
async def run_query(
    request: QueryRequest,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Execute end-to-end RAG query pipeline (route entry point).

    Runs the unchanged RAG implementation (:func:`_run_query_impl`) and then
    applies ONE additive, fail-open step: when the app's Data Saving toggle is
    ON, a follow-up question (or saved-confirmation) may be appended to the
    answer text. Toggle OFF or any error ⇒ the RAG result passes through
    byte-identical. Webhooks call this same entry point, so they inherit the
    behavior with no changes on their side.
    """
    result = await _run_query_impl(request, app, db, redis)
    try:
        suffix = await leadcapture.maybe_append_lead_followup(
            db, app, request.session_id, request.query
        )
        if suffix:
            if isinstance(result, dict):
                result["answer"] = (result.get("answer") or "") + suffix
            else:
                result.answer = (result.answer or "") + suffix
    except Exception as exc:  # noqa: BLE001 — lead capture must never break answers
        logger.warning("Lead capture suffix failed open: %s", exc)
    return result
