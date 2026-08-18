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
from app.models import App, GlobalSetting, Message, UsageLog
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

    Precedence: per-app override (app.llm_*) -> global "same API for all apps"
    setting (global_settings singleton) -> environment defaults (None here, so
    the generation service falls back to its own defaults).

    ``llm_connection`` makes cloud/local mutually exclusive:
    - "cloud" → the API key is used and base_url is left empty so the
      generation service falls back to the default provider URL.
    - "local"  → the base_url is used and api_key is left empty.

    Returns a dict with keys base_url / api_key / model (only populated keys),
    or None when no DB-level override exists.
    """
    def _pick(row) -> Optional[dict]:
        conn = getattr(row, "llm_connection", None)
        if conn == "local":
            if not getattr(row, "llm_base_url", None):
                return None
            return {"base_url": row.llm_base_url, "model": row.llm_model}
        if conn == "cloud":
            if not getattr(row, "llm_api_key", None):
                return None
            return {"api_key": row.llm_api_key, "model": row.llm_model}
        # Legacy rows without llm_connection: infer from what is populated.
        base_url = getattr(row, "llm_base_url", None)
        api_key = getattr(row, "llm_api_key", None)
        if base_url and api_key:
            return {"base_url": base_url, "api_key": api_key, "model": row.llm_model}
        if base_url and _looks_like_llm_endpoint(base_url):
            return {"base_url": base_url, "model": row.llm_model}
        if api_key:
            return {"api_key": api_key, "model": row.llm_model}
        return None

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

_LOOKUP_HINT_RE = re.compile(r"(price|cost|how much|worth|costs|pricing)\b", re.IGNORECASE)

_CURRENCY_AMT_RE = re.compile(
    r"\$\s*([\d][\d,]*(?:\.\d+)?)"
    r"|\b([\d][\d,]*(?:\.\d+)?)\s*\$"
    r"|\b([\d][\d,]*(?:\.\d+)?)\s*(?:usd|dollars?|bucks|inr|rs\.?|euros?|pounds?)\b",
    re.IGNORECASE,
)
_BUDGET_INTENT_RE = re.compile(
    r"\b(?:budget|under|below|less than|at most|max(?:imum)?|up to|within|ceiling|"
    r"cap|limit|afford(?:able)?|spend(?:ing)?|cheap(?:er|est)?|closest|close to|"
    r"only|around|about|range|for under)\b",
    re.IGNORECASE,
)
# "for 3000", "at $800", "around 3000 bucks" — a currency amount attached to a
# spending/option context reads as budget intent even without a budget keyword.
_FOR_AMOUNT_RE = re.compile(
    r"\b(?:for|at)\s+(?:around|about)?\s*\$?\s*[\d][\d,]*(?:\.\d+)?\s*(?:dollars?|bucks|usd|\$)?\b",
    re.IGNORECASE,
)
_BUDGET_WORD_NUM_RE = re.compile(
    r"\b(?:budget|under|below|less than|at most|max|maximum|up to|within|"
    r"ceiling|limit|cap|afford(?:able)?|spend(?:ing)?|cheap(?:er|est)?|"
    r"closest|only|around|about)\b[^.\n]{0,20}?([\d][\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_LINE_MONEY_RE = re.compile(
    r"\$\s*([\d][\d,]*(?:\.\d+)?)|\b([\d][\d,]*(?:\.\d+)?)\s*\$", re.IGNORECASE
)
_STOCK_TRUE_RE = re.compile(r"\b(?:true|yes|y|in stock)\b", re.IGNORECASE)


def _stock_flag_for_line(line: str) -> str:
    """Determine stock status from the stock column value of a catalog row.

    Uses the final pipe-delimited cell when it is a recognizable stock value so
    bare digits inside prices (e.g. the 1 in '1,450$') can never be misread as
    a TRUE flag. Falls back to whole-line word detection.
    """
    cols = [c.strip().lower() for c in line.split("|") if c.strip()]
    if cols:
        last = cols[-1]
        if last in ("true", "yes", "y", "1", "in stock", "available"):
            return "in stock"
        if last in ("false", "no", "n", "0", "out of stock", "sold out", "unavailable"):
            return "out of stock"
    return "in stock" if _STOCK_TRUE_RE.search(line) else "out of stock"

_STOCK_INTENT_RE = re.compile(
    r"\b(in stock|available|availability|in store|stock|sold out|inventory|"
    r"can i buy|can i purchase|can i get|do you sell|you sell|buy .* right now|"
    r"is it in|is this in|is .* available|still available)\b", re.IGNORECASE
)
_CHEAPEST_INTENT_RE = re.compile(
    r"\b(?:cheapest|most affordable|affordable|least expensive|lowest[- ]?priced|"
    r"lowest[- ]?price|less expensive|cheap|best value|cheaper|budget|"
    r"economic|economical|low price|costs? the least|costs? least|cost the least|"
    r"least)\b",
    re.IGNORECASE,
)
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
_QUERY_STOPWORDS = {
    "what", "is", "the", "of", "and", "a", "an", "for", "are", "how", "much",
    "price", "cost", "costs", "worth", "my", "do", "does", "you", "your", "can",
    "get", "item", "i", "me", "tell", "about", "which", "who", "when", "where",
    "why", "it", "its", "in", "on", "at", "to", "be", "with", "has", "have",
    "this", "that", "stock", "available", "currently", "we", "sell", "selling",
    "carry", "have", "need", "want", "like", "good", "best", "under", "budget",
    "closest", "cheap", "cheapest", "sir", "please", "hi", "hey", "hello",
}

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

# Identity/"who are you" — answered deterministically so the LLM can never
# leak or invent a persona (Bug-D fix). Deliberately narrow: only genuine
# self-identity questions ("who are you", "what are you", "who made you") — a
# product question like "what's the cheapest phone you got?" MUST NOT match.
_PERSONA_RE = re.compile(
    r"^(?:(?:hi|hey|hello|yo|howdy|sup)[,.!]?\s+)?"
    r"(who|what)\s+(?:is|are|was)\s+\b(?:you|u|this)\b\s*[?.!]?\s*$|"
    r"^(?:(?:hey|hi|hello|yo|sup)[,.!]?\s+)?"
    r"who\s+(?:made|created|built|designed|developed)\s+\b(?:you|u)\b|"
    r"^(?:(?:hey|hi|hello|yo|sup)[,.!]?\s+)?"
    r"(?:tell me\s+)?(?:about\s+)?yourself\s*[?.!]?\s*$|"
    r"^your\s+(?:name|maker|creator|developer)\b[?.!]?\s*(?:please|plz|pls)?[?.!]?\s*$|"
    r"^(?:(?:hey|hi|hello|yo|sup)[,.!]?\s+)?"
    r"(?:are|is)\s+you\s+(?:real|human|a\s?bot|a\s?robot|a\s?person|an\s?ai)[?.!]?\s*$|"
    r"^what\s+do\s+you\s+do[?.!]?\s*$",
    re.IGNORECASE,
)
_PERSONA_RESPONSE = (
    "I'm a virtual product assistant. I can look up prices, availability, specs, "
    "and policies for you — no real person needed and no personal account link."
)
# Any query talking about actual products is never a persona question.
_PERSONA_PRODUCT_GUARD = re.compile(
    r"\b(price|cost|cheap|cheapest|afford|phone|iphone|ipad|macbook|pixel|"
    r"galaxy|and|galaxy|offer|sell|stock|available|buy|got\b|price|sale|refund|return)\b",
    re.IGNORECASE,
)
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
    stock_idx = next((i for i, h in enumerate(header) if "stock" in h or "availab" in h), None)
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
        WHERE c.app_id = :app_id AND d.enabled = true AND ({where_clause})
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
            WHERE c.app_id = :app_id AND d.enabled = true AND c.content ~* :fam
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
    # otherwise a generic token like "the 10" would spuriously match. Lenient on
    # purpose: this only confirms the family is present, it doesn't filter the pool.
    if not any(
        n.startswith(family)
        or re.search(rf"(?<![a-z]){re.escape(family)}(?![a-z])", n)
        for p in products
        for n in [p["name"].strip().lower()]
    ):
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


def _to_amount(s: str) -> Optional[float]:
    """Parse a raw amount string ('4,070', '6000') into a float; None on failure."""
    if not s:
        return None
    try:
        return float(s.replace(",", "").strip())
    except ValueError:
        return None


def _detect_budget(query: str) -> Optional[float]:
    """Extract a numeric budget/price-ceiling from a query.

    Prefers a currency-flagged amount ($6000 / 6000$ / 6000 dollars), then falls
    back to a budget-keyword + number pattern ("budget of 6000", "under 1000").
    A number that is part of a product name ("iphone 13", "pixel 7") is never
    treated as a budget, so a comparison like "which is cheaper, iphone 13 or
    15?" can't be misread as a $13 budget.
    """
    m = _CURRENCY_AMT_RE.search(query)
    budget_kw = _BUDGET_INTENT_RE.search(query) or _FOR_AMOUNT_RE.search(query)
    if m and budget_kw:
        amt = next((g for g in m.groups() if g), None)
        v = _to_amount(amt)
        if v is not None and v >= 5 and not _budget_is_model_number(query, v):
            return v
    m = _BUDGET_WORD_NUM_RE.search(query)
    if m:
        v = _to_amount(m.group(1))
        if v is not None and v >= 5:
            if _model_word_precedes(query, m.start(1)):
                return None
            return v
    return None


_KNOWN_FAMILIES = (
    "iphone", "ipad", "ipod", "macbook", "imac", "pixel", "galaxy", "oneplus",
    "redmi", "nokia", "motorola", "xiaomi", "samsung", "huawei", "oppo", "vivo",
    "mi", "pro", "air", "mini", "max", "ultra", "se", "plus",
)


def _budget_is_model_number(query: str, amount: float) -> bool:
    """True if the currency-flagged amount is really a product model number."""
    for tk in _extract_lookup_tokens(query):
        if str(int(amount)) in tk:
            first = re.sub(r"[^a-z]", "", tk[:12].lower())
            if first and any(fam in first for fam in _KNOWN_FAMILIES):
                return True
    return False


def _model_word_precedes(query: str, num_index: int) -> bool:
    """True if a product model word sits immediately before an amount index."""
    head = query[:num_index]
    last = re.sub(r"[^a-z]", "", head[-12:].lower())
    return any(fam in last for fam in _KNOWN_FAMILIES)


def _product_fields(line: str) -> Optional[dict]:
    """Parse a single pipe-delimited catalog row into structured fields.

    Column-position agnostic: locates the money token anywhere in the line, then
    rebuilds the product name from the alphabetic/model tokens that precede it.
    Returns dict(name, price, price_str, stock) or None if no price present.
    """
    money = _LINE_MONEY_RE.search(line)
    if not money:
        return None
    amt = _to_amount(money.group(1) or money.group(2))
    if amt is None:
        return None

    pre = re.sub(r"[|]+", " ", line[: money.start()])
    name = None
    model_matches = list(re.finditer(r"([A-Za-z][A-Za-z0-9\- ]*?)\s+(\d{1,4})\b", pre, re.I))
    if model_matches:
        m = model_matches[-1]
        name = f"{m.group(1).strip()} {m.group(2)}".strip()
    else:
        alphas = re.findall(r"[A-Za-z][A-Za-z0-9\-_ ]{0,24}", pre)
        name = " ".join(a.strip() for a in alphas[:3]) or None
    if not name:
        return None

    stock = _stock_flag_for_line(line)
    return {"name": name, "price": amt, "price_str": money.group(0).strip(), "stock": stock}


def _fmt_amt(v: float) -> str:
    """Format a float amount as an integer-style dollar string when integral."""
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,}"


def _fmt_money(raw: str) -> str:
    """Normalize a raw price cell ('50.18', '2,400$') to a '$'-prefixed string."""
    amt = _to_amount(re.sub(r"[^\d.,]", "", raw))
    if amt is None:
        return raw.strip()
    if float(amt).is_integer():
        return f"${int(amt):,}"
    return f"${amt:,.2f}"


def _parse_catalog_chunk(content: str) -> List[dict]:
    """Parse a pipe-delimited catalog chunk into product row dicts.

    Header-aware when the chunk begins with a column header — handles both the
    'Price (USD)' format (bare decimals) and the '$'-style format. Falls back
    to column-agnostic per-line parsing when no header is detected.
    Returns list of dicts: {name, price(float), price_str, stock}.
    """
    lines = [l for l in content.splitlines() if l.strip()]
    if not lines:
        return []

    products: List[dict] = []

    # Header-aware pass: locate a header line carrying a price/name column.
    header_line = None
    for l in lines[:4]:
        if "|" in l and any(k in l.lower() for k in ("name", "price", "product")):
            header_line = l
            break
    if header_line:
        header = [h.strip().lower() for h in header_line.split("|")]
        name_idx = next(
            (i for i, h in enumerate(header) if "name" in h and "product id" not in h),
            None,
        )
        price_idx = next((i for i, h in enumerate(header) if "price" in h or "cost" in h), None)
        stock_idx = next(
            (i for i, h in enumerate(header) if "stock" in h or "availab" in h),
            None,
        )
        if name_idx is not None and price_idx is not None:
            start = lines.index(header_line) + 1
            for l in lines[start:]:
                if "|" not in l:
                    continue
                cols = [c.strip() for c in l.split("|")]
                if len(cols) <= max(name_idx, price_idx):
                    continue
                name = cols[name_idx]
                if not name or not name[0].isalpha():
                    continue
                amt = _to_amount(re.sub(r"[^\d.,]", "", cols[price_idx]))
                if amt is None:
                    continue
                stock_val = (
                    cols[stock_idx].lower()
                    if stock_idx is not None and len(cols) > stock_idx
                    else ""
                )
                stock = (
                    "in stock"
                    if (
                        "in_stock" in stock_val
                        or "available" in stock_val
                        or stock_val in ("true", "yes", "y", "1")
                    )
                    else "out of stock"
                )
                products.append(
                    {
                        "name": name,
                        "price": amt,
                        "price_str": _fmt_money(cols[price_idx]),
                        "stock": stock,
                    }
                )
            if products:
                return products

    # Fallback: column-agnostic per-line ($-style format, e.g. Gymnasiums).
    for l in lines:
        rec = _product_fields(l)
        if rec:
            products.append(rec)
    return products


def _detect_family(query: str, products: List[dict]) -> Optional[str]:
    """Return the product family named in the query if it exists in the catalog.

    Matching tiers, most specific first:
      0) multi-word type phrases (e.g. 'gaming mouse', 'usb-c hub',
         'mechanical keyboard') built from the middle of product names —
         'cheapest gaming mouse' must resolve to Gaming Mouse models only,
         never the whole gaming category;
      1) brand/first-word (e.g. 'iphone');
      2) single product-type word anywhere in the name (e.g. 'keyboard').
    """
    fam_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    phrase_counts: dict[tuple, int] = {}
    for p in products:
        name = p["name"].strip().lower()
        if not name:
            continue
        words = name.split()
        w = words[0]
        fam_counts[w] = fam_counts.get(w, 0) + 1
        # Multi-word type phrase: everything after the brand, minus trailing
        # model tokens (e.g. 'novatech wireless earbuds a21' -> 'wireless earbuds').
        tail = [t for t in words[1:] if not re.fullmatch(r"[a-z]?\d{1,4}", t)]
        for i in range(len(tail)):
            for j in range(i + 2, len(tail) + 1):
                phrase = tuple(tail[i:j])
                phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1
        # Product-type words appear anywhere in the name (skip model/brand tokens).
        for tok in words:
            if re.fullmatch(r"[a-z]{4,}", tok) and tok not in _QUERY_STOPWORDS:
                type_counts[tok] = type_counts.get(tok, 0) + 1
    if not fam_counts:
        return None
    qwords = set(re.findall(r"[a-z]{2,}", query.lower()))
    # Plural-tolerant: 'laptops'/'keyboards' in the query should resolve to the
    # singular family tokens 'laptop'/'keyboard' found in product names.
    def norm(word: str) -> str:
        if word.endswith("s") and (word[:-1] in fam_counts or word[:-1] in type_counts):
            return word[:-1]
        return word

    qwords = {norm(w) for w in qwords}
    # 0) Multi-word type phrase match — most specific, so 'gaming mouse' beats
    #    'gaming' and 'mouse' alone, and 'usb-c hub' resolves correctly.
    for phrase, _cnt in sorted(phrase_counts.items(), key=lambda kv: (-len(kv[0]), -kv[1])):
        phrase_tokens = {t for w in phrase for t in re.findall(r"[a-z]{2,}", w)}
        if phrase_tokens and phrase_tokens <= qwords:
            return " ".join(phrase)
    # 1) Brand/first-word match.
    for fam, _cnt in sorted(fam_counts.items(), key=lambda kv: -kv[1]):
        if fam in qwords:
            return fam
    # 2) Product-type word match (e.g. 'keyboard' inside 'NovaTech Keyboard K21').
    for fam, _cnt in sorted(type_counts.items(), key=lambda kv: -kv[1]):
        if fam in qwords:
            return fam
    return None


def _name_in_family(name: str, fam: str) -> bool:
    """True if a product name belongs to the given family.

    Handles both brand-prefix families ('iphone' -> 'Iphone 14') and type-word
    families. For a multi-word phrase family ('gaming mouse', 'usb-c hub') a
    whole-phrase match is used. For a single type word ('mouse') the word must
    be the TERMINAL type word of the product name, so 'mouse' matches
    'Apex Gaming Mouse F86' but not 'NovaTech RGB Mouse Pad A71' (a pad, not a
    mouse).
    """
    n = name.strip().lower()
    if n.startswith(fam):
        return True
    if " " in fam:
        # A multi-word phrase family ('gaming mouse', 'usb-c hub') must match a
        # product whose name ends with that phrase (plus only model tokens), so
        # 'NovaGear Gaming Mouse Pad P02' is a pad, never a 'gaming mouse'.
        for m in re.finditer(rf"(?<![a-z]){re.escape(fam)}(?![a-z])", n):
            tail = n[m.end():].strip()
            if not tail or all(re.fullmatch(r"[a-z]?\d{1,4}", t) for t in tail.split()):
                return True
        return False
    # Single type-word family: fam must be the last non-model word in the name.
    words = [w for w in n.split() if not re.fullmatch(r"[a-z]?\d{1,4}", w)]
    return bool(words) and words[-1] == fam


_ORDER_ID_RE = re.compile(r"\b(ORD[-_ ]?\d{3,6})\b", re.IGNORECASE)
_ORDER_TRACKING_RE = re.compile(
    r"\b(track(?:ing)?|status of my order|where is my order|check (?:on )?my order|"
    r"my order|the order|this order|order status|track my package|package status|"
    r"order tracking|check my order|look (?:up|into) my order|find my order|"
    r"what happened to my order|delivery status|shipment status)\b",
    re.IGNORECASE,
)


def _extract_order_name(query: str, order_rows: List[dict]) -> Optional[str]:
    """Return a customer name from the query if it matches a known order row.

    Prefers an exact full-name match (e.g. 'Usman Hussain') over a partial
    first/last-name match so a query mentioning one specific person doesn't get
    conflated with every other row sharing that first name.
    """
    q = query.lower()
    for row in order_rows:
        name = (row.get("name") or "").strip()
        if name and name.lower() in q:
            return name
    # Fallback: a distinctive single token shared with only a few rows.
    best = None
    best_len = 0
    for row in order_rows:
        name = (row.get("name") or "").strip()
        for part in name.split():
            if len(part) >= 4 and part.lower() in q and len(part) > best_len:
                best, best_len = name, len(part)
    return best


async def _try_order_lookup(
    db: AsyncSession,
    app_id: UUID,
    query: str,
) -> Optional[Tuple[str, List[SourceChunk], List[str]]]:
    """Deterministic order-tracking fast-path.

    Answers 'track my order / where is ORD-000432 / my name is X' from the
    order table rows directly — zero LLM tokens, exact status values. Fires
    only when an explicit order intent and a lookup key (order ID, name, or
    phone) are present.
    """
    if not (_ORDER_TRACKING_RE.search(query) or _ORDER_ID_RE.search(query)):
        return None

    sql = text("""
        SELECT c.id AS chunk_id, c.content, c.document_id, d.source_uri
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id
          AND d.enabled = true
          AND (c.content LIKE '%ORD-%' OR c.content LIKE '%Order ID%' OR c.content LIKE '%order id%')
        LIMIT 400
    """)
    res = await db.execute(sql, {"app_id": str(app_id)})
    rows = res.mappings().all()

    order_rows: List[dict] = []
    chunk_meta: dict[str, dict] = {}
    for row in rows:
        cid = str(row["chunk_id"])
        chunk_meta[cid] = dict(row)
        lines = row["content"].splitlines()
        if not lines:
            continue
        header = [h.strip().lower() for h in lines[0].split("|")]
        id_idx = next((i for i, h in enumerate(header) if "order" in h and "id" in h), None)
        name_idx = next((i for i, h in enumerate(header) if "name" in h), None)
        num_idx = next((i for i, h in enumerate(header) if "number" in h or "phone" in h), None)
        status_idx = next((i for i, h in enumerate(header) if "status" in h), None)
        if id_idx is None or status_idx is None:
            continue
        for line in lines[1:]:
            if "ORD-" not in line and "ORD " not in line:
                continue
            cols = [c.strip() for c in line.split("|")]
            if len(cols) <= max(id_idx, status_idx):
                continue
            order_rows.append(
                {
                    "order_id": cols[id_idx],
                    "name": cols[name_idx] if name_idx is not None and len(cols) > name_idx else "",
                    "number": cols[num_idx] if num_idx is not None and len(cols) > num_idx else "",
                    "status": cols[status_idx],
                    "chunk_id": cid,
                }
            )

    if not order_rows:
        return None

    # 1) Explicit Order ID in the query.
    m = _ORDER_ID_RE.search(query)
    if m:
        oid = re.sub(r"[\s\-_]+", "-", m.group(1).upper())
        for row in order_rows:
            if row["order_id"].replace(" ", "").upper() == oid.replace(" ", ""):
                reply = (
                    f"Your order {row['order_id']} is currently {row['status']}. "
                    f"I've pulled the latest status for you."
                )
                return reply, _src_for_catalog_row(row, chunk_meta), [str(row["chunk_id"])]
        # Order ID not found — say so plainly.
        return (
            f"I couldn't find an order with ID {m.group(1)} in our system. "
            f"Please double-check the number and try again.",
            [],
            [],
        )

    # 2) Customer name present in the query.
    name = _extract_order_name(query, order_rows)
    if name:
        matches = [r for r in order_rows if r["name"].strip().lower() == name.lower()]
        if not matches:
            matches = [r for r in order_rows if name.lower() in r["name"].lower()]
        if matches:
            if len(matches) == 1:
                row = matches[0]
                reply = (
                    f"Your order {row['order_id']} is currently {row['status']}. "
                    f"I've pulled the latest status for you."
                )
            else:
                statuses = "; ".join(
                    f"{r['order_id']} ({r['status']})" for r in matches
                )
                reply = (
                    f"I found {len(matches)} orders under {name}: {statuses}. "
                    f"Which one would you like the details for?"
                )
            used = list(dict.fromkeys(str(r["chunk_id"]) for r in matches))
            return reply, [_src_for_catalog_row(r, chunk_meta)[0] for r in matches], used

    # 3) Phone number present in the query.
    num = re.search(r"\b(\+?\d[\d\s\-]{7,}\d)\b", query)
    if num:
        digits = re.sub(r"\D", "", num.group(1))
        matches = [r for r in order_rows if re.sub(r"\D", "", r.get("number", "")) == digits]
        if matches:
            row = matches[0]
            reply = (
                f"Your order {row['order_id']} is currently {row['status']}. "
                f"I've pulled the latest status for you."
            )
            return reply, _src_for_catalog_row(row, chunk_meta), [str(row["chunk_id"])]

    # A tracking intent with no usable key is only answered with "please provide
    # your Order ID" when the user genuinely asked to track — questions that are
    # really about policy/meaning ("my order is pending", "when will it arrive?",
    # "where is my package?") have FAQ entries and must NOT be hijacked by the
    # fast-path. Defer those to the RAG/LLM path.
    _MEANING_OR_POLICY_WORDS = (
        "pending", "mean", "means", "meaning", "what does", "what should",
        "should i", "arrive", "arrival", "delay", "delayed", "late",
        "package", "cancel", "cancellation", "refund", "return", "change my",
        "pickup", "pick up", "in store", "store", "policy", "warranty",
        "address", "when will", "how long", "fee", "tax", "payment",
        "refunded", "delivered",
    )
    if any(w in query.lower() for w in _MEANING_OR_POLICY_WORDS):
        return None

    # Order intent but no usable key — ask for the identifier.
    return (
        "I can help you track your order. Could you share your Order ID? "
        "If you don't have it handy, your full name and phone number work too.",
        [],
        [],
    )


async def _try_budget_match(
    db: AsyncSession,
    app_id: UUID,
    query: str,
) -> Optional[Tuple[str, List[SourceChunk], List[str]]]:
    """Answer 'closest/cheapest item within a $X budget' deterministically.

    Pulls the full catalog, parses numeric prices from every row, filters to
    items priced at or under the budget, and selects the highest (closest to the
    budget ceiling) as the answer. Zero LLM tokens — exact, data-only.
    """
    budget = _detect_budget(query)
    if budget is None:
        return None

    sql = text("""
        SELECT c.id AS chunk_id, c.content, c.document_id, d.source_uri
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id
          AND d.enabled = true
          AND (c.content LIKE '%$%' OR c.content LIKE '%Price%' OR c.content LIKE '%price%')
          AND c.content LIKE '%|%'
        LIMIT 800
    """)
    res = await db.execute(sql, {"app_id": str(app_id)})
    rows = res.mappings().all()

    products: List[dict] = []
    chunk_meta: dict[str, dict] = {}
    used_chunk_ids: List[str] = []
    for row in rows:
        cid = str(row["chunk_id"])
        chunk_meta[cid] = dict(row)
        for rec in _parse_catalog_chunk(row["content"]):
            rec["chunk_id"] = cid
            products.append(rec)
            if cid not in used_chunk_ids:
                used_chunk_ids.append(cid)

    if not products:
        return None

    family = _detect_family(query, products)
    if family:
        family_products = [p for p in products if _name_in_family(p["name"], family)]
        if not family_products:
            return None
        products = family_products

    budget_disp = _fmt_amt(budget)
    affordable = [p for p in products if p["price"] <= budget]
    if not affordable:
        cheapest = sorted(products, key=lambda p: p["price"])[:5]
        reply = (
            f"We don't have any item within your ${budget_disp} budget — "
            f"the least expensive item we carry is {cheapest[0]['name']} for "
            f"{cheapest[0]['price_str']} ({cheapest[0]['stock']})."
        )
    else:
        affordable.sort(key=lambda p: p["price"], reverse=True)
        best = affordable[0]
        parts = [
            f"The closest item within your ${budget_disp} budget is the "
            f"{best['name']} at {best['price_str']}, currently {best['stock']}."
        ]
        if len(affordable) > 1:
            others = "; ".join(
                f"{o['name']} — {o['price_str']} ({o['stock']})" for o in affordable[1:4]
            )
            parts.append(f"Other options under budget: {others}.")
        reply = " ".join(parts)

    source_chunks = []
    seen: set[str] = set()
    for p in (affordable[:3] if affordable else products[:3]):
        cid = p.get("chunk_id")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        meta = chunk_meta.get(cid)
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


async def _load_catalog(
    db: AsyncSession, app_id: UUID
) -> Tuple[List[dict], dict, List[str]]:
    """Fetch all parseable catalog rows + chunk metadata for an app.

    Returns (products, chunk_meta_by_id, used_chunk_ids).
    """
    sql = text("""
        SELECT c.id AS chunk_id, c.content, c.document_id, d.source_uri
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id
          AND d.enabled = true
          AND (c.content LIKE '%$%' OR c.content LIKE '%Price%' OR c.content LIKE '%price%')
          AND c.content LIKE '%|%'
        LIMIT 800
    """)
    res = await db.execute(sql, {"app_id": str(app_id)})

    products: List[dict] = []
    chunk_meta: dict[str, dict] = {}
    used_chunk_ids: List[str] = []
    for row in res.mappings().all():
        cid = str(row["chunk_id"])
        chunk_meta[cid] = dict(row)
        for rec in _parse_catalog_chunk(row["content"]):
            rec["chunk_id"] = cid
            products.append(rec)
            if cid not in used_chunk_ids:
                used_chunk_ids.append(cid)
    return products, chunk_meta, used_chunk_ids


def _find_best_row(query: str, products: List[dict]) -> Optional[dict]:
    """Return the catalog row whose name best overlaps the query words."""
    words = [
        w for w in re.findall(r"[a-z][a-z0-9]*", query.lower())
        if len(w) >= 3 and w not in _QUERY_STOPWORDS and not w.isdigit()
    ]
    qnums = {m for m in re.findall(r"\d{1,4}", query.lower())}
    best = None
    best_score = 0
    for p in products:
        pname = p["name"].lower()
        score = sum(1 for w in words if w in pname)
        # Digits only help confirm a match; never drive the decision alone,
        # otherwise "Pixel 7" would be misread as "Iphone 7".
        if score > 0:
            score += 2 * sum(1 for n in qnums if n in pname)
        if score > best_score:
            best_score, best = score, p
    return best if best_score > 0 else None


def _src_for_catalog_row(row: dict, chunk_meta: dict) -> (List[SourceChunk], List[str]):
    """Build source chunk list from a catalog row + its chunk metadata."""
    cid = row.get("chunk_id")
    source_chunks: List[SourceChunk] = []
    seen: set[str] = set()
    if cid and cid not in seen:
        seen.add(cid)
        meta = chunk_meta.get(cid)
        if meta:
            source_chunks.append(
                SourceChunk(
                    chunk_id=meta["chunk_id"],
                    content=meta["content"],
                    score=1.0,
                    document_source=meta["source_uri"],
                )
            )
    return source_chunks


_COMPARE_RE = re.compile(
    r"\b(?:which|who)\b.*\b(?:cheaper|cheapest|more expensive|most expensive|"
    r"better|better value|best value)\b|"
    r"\b(?:compare|comparison|between)\b.*\b(?:and|vs\.?|versus)\b|"
    r"\b(?:or|and)\b.*\b(?:cheaper|more expensive|better|best value|"
    r"less expensive)\b",
    re.IGNORECASE,
)


async def _try_compare_products(
    db: AsyncSession,
    app_id: UUID,
    query: str,
) -> Optional[Tuple[str, List[SourceChunk], List[str]]]:
    """Deterministically compare two catalog products asked for by name.

    Fires only when a comparison is requested ("which is cheaper", "compare X and
    Y") and exactly two product names can be pinned from the query. Answers with
    both prices and stock, then names the cheaper one. Zero LLM tokens.
    """
    if not _COMPARE_RE.search(query):
        return None

    products, chunk_meta, used_chunk_ids = await _load_catalog(db, app_id)
    if not products:
        return None

    tokens = _extract_lookup_tokens(query)
    raw = []
    for t in tokens:
        stripped = _strip_variants(t)
        b = (stripped or t)
        b = re.sub(r"[\-\.]+$", "", b).strip()
        if re.search(r"\d", b):
            raw.append(b)
    if len(raw) != 2:
        return None

    # A bare connector artifact ("and 15", "or 10") inherits the other name's
    # family so it resolves to a real catalog product.
    names = []
    for b in raw:
        head = re.sub(r"[^a-z]", "", b[:10].lower())
        if head in ("and", "or", "versus", "vs"):
            sibling = next((n for n in raw if n != b), None)
            if not sibling:
                return None
            fam = re.sub(r"[\d\s\-_]+$", "", sibling)
            names.append(f"{fam} {b.split()[-1]}")
        else:
            names.append(b)
    if len(set(names)) != 2:
        return None

    pool = {p["name"].strip().lower(): p for p in products}
    hits = {}
    for n in names:
        for k, p in pool.items():
            if n in k or k in n:
                hits[n] = p
                break
    if len(hits) != 2:
        return None

    p1, p2 = list(hits.values())
    cheaper, dearer = (p1, p2) if p1["price"] <= p2["price"] else (p2, p1)
    reply = (
        f"Comparing the two, the {cheaper['name']} is the cheaper option: "
        f"{cheaper['name']} ({cheaper['price_str']}, {cheaper['stock']}) vs "
        f"{dearer['name']} ({dearer['price_str']}, {dearer['stock']})."
    )

    source_chunks = []
    seen: set[str] = set()
    for p in (p1, p2):
        cid = p.get("chunk_id")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        meta = chunk_meta.get(cid)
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


async def _try_catalog_match(
    db: AsyncSession,
    app_id: UUID,
    query: str,
) -> Optional[Tuple[str, List[SourceChunk], List[str]]]:
    """Deterministic catalog fast-path for stock / price / cheapest questions.

    Answers from the parsed table rows directly (no LLM, no tokens), eliminating
    the rate-limit latency and hallucination risk on common catalog questions.
    """
    stock_intent = _STOCK_INTENT_RE.search(query) or _HAVE_QUERY_RE.search(query)
    price_intent = _LOOKUP_HINT_RE.search(query)
    cheap_intent = _CHEAPEST_INTENT_RE.search(query)
    if not (stock_intent or cheap_intent or price_intent):
        return None

    products, chunk_meta, used_chunk_ids = await _load_catalog(db, app_id)
    if not products:
        return None

    # Cheapest (global or per-family), overrides price/stock wording.
    if cheap_intent:
        fam = _detect_family(query, products)
        pool = [p for p in products if _name_in_family(p["name"], fam)] if fam else products
        if not pool:
            return None

        # Availability-constrained picks ("cheapest in stock / cheapest available"):
        # never answer with an out-of-stock model when the user asks for one they
        # can actually buy — stock words in the query flip the pool to in-stock only.
        availability_asked = _STOCK_INTENT_RE.search(query) or any(
            w in query.lower() for w in ("available", "left", "buy now", "to buy", "today", "sold out", "in stock")
        )
        if availability_asked:
            in_stock = [p for p in pool if p["stock"] == "in stock"]
            if in_stock:
                pool = in_stock
            else:
                # Out of everything? Say so honestly instead of touting an OOS best.
                cheapest = sorted(pool, key=lambda p: p["price"])
                reply = (
                    f"Right now every {fam or 'model'} we carry is out of stock, I'm afraid. "
                    f"The least expensive would be the {cheapest[0]['name']} at {cheapest[0]['price_str']} "
                    f"when it's back."
                )
                return reply, _src_for_catalog_row(cheapest[0], chunk_meta), used_chunk_ids

        che = min(pool, key=lambda p: p["price"])
        affordable = sorted(
            (p for p in pool if p["stock"] == "in stock"),
            key=lambda p: p["price"],
        )
        parts = [
            f"The most affordable {fam or 'item'} available right now is the {che['name']} at "
            f"{che['price_str']}, and it's currently {che['stock']}."
        ]
        if che["stock"] == "out of stock":
            # Never leave the customer with a dead-end: if the cheapest isn't
            # available, steer them to the cheapest thing they can actually buy.
            if affordable_stock := [p for p in pool if p["stock"] == "in stock"]:
                nxt = min(affordable_stock, key=lambda p: p["price"])
                parts.append(
                    f"Since that one's out of stock, the cheapest we could ship you today is the "
                    f"{nxt['name']} at {nxt['price_str']}."
                )
        reply = " ".join(parts)
        return reply, _src_for_catalog_row(che, chunk_meta), used_chunk_ids

    # Stock / availability.
    if stock_intent:
        row = _find_best_row(query, products)
        if row:
            if row["stock"] == "in stock":
                reply = (
                    f"Yes — the {row['name']} is currently {row['stock']}. "
                    f"It costs {row['price_str']}."
                )
            else:
                reply = (
                    f"No — the {row['name']} is currently {row['stock']}. "
                    f"It costs {row['price_str']}."
                )
            return reply, _src_for_catalog_row(row, chunk_meta), used_chunk_ids

    # Price lookup
    if price_intent:
        row = _find_best_row(query, products)
        if row:
            reply = (
                f"The price of the {row['name']} is {row['price_str']}, "
                f"and it is currently {row['stock']}."
            )
            return reply, _src_for_catalog_row(row, chunk_meta), used_chunk_ids

    return None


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


def _fallback_answer(query: str, reranked: List[ChunkScore]) -> str:
    """Context-based fallback when the LLM is temporarily unavailable (e.g. rate-limited)."""
    if not reranked:
        return (
            "I wasn't able to find an answer in the knowledge base right now. "
            "Please try again in a moment."
        )
    top = reranked[0]
    content = top.content.strip()
    # Strip markdown/citation noise so the fallback reads like the normal
    # plain-text answers instead of raw retrieval output.
    content = re.sub(r"^[#>*\-]\s*", "", content, flags=re.MULTILINE)
    content = re.sub(r"\[\s*\d+(?:\s*[,\-]\s*\d+)*\s*\]", "", content)
    content = re.sub(r"\s{2,}", " ", content).strip()
    if "product_name" in content and "|" in content:
        snippet = " ".join(content.splitlines()[:7])
    else:
        snippet = content[:400]
    return (
        f"Here's what I found on that:\n\n{snippet}\n\n"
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

    # High-stakes policy questions (refund/return/exchange/warranty/policy) must
    # always go through the FAQ + LLM path — never through the deterministic
    # budget/catalog/stock fast-paths, which only understand product numbers.
    policy_intent = _REFUND_INTENT_RE.search(query_text)

    # Deterministic fast-path toggle: when off (default), answers are generated
    # entirely by the LLM — no hardcoded persona/greeting/order/catalog/cache
    # messages. A per-request use_deterministic overrides the app setting.
    use_deterministic = (
        request.use_deterministic
        if request.use_deterministic is not None
        else bool(app.deterministic_enabled)
    )

    # Effective LLM connection for this app (per-app override > global settings).
    llm_config = await _resolve_llm_config(db, app)

    # Local/self-hosted LLM servers (LLaMA, Ollama) are typically slower than
    # cloud APIs, so give them a longer generation budget. Cloud providers get
    # a healthy budget too: a real answer (full context + up to 800 output
    # tokens) routinely takes 5-15s, while the modal's connection test only
    # sends a 5-token "OK" probe — so a green test is NOT proof that a full
    # generation fits inside a few seconds. The internal 3-attempt retry with
    # backoff must also fit in this budget. Use 60s for cloud, 90s for local.
    generation_timeout = 60.0
    if llm_config:
        try:
            host = (llm_config.get("base_url") or "").lower()
            if host.startswith("http://") or "localhost" in host or "127.0.0.1" in host or "0.0.0.0" in host:
                generation_timeout = 90.0
        except Exception:  # noqa: BLE001
            pass

    # 0. Persona / "who are you" fast-path (deterministic, no LLM persona leak).
    if use_deterministic and _PERSONA_RE.search(query_text) and not _PERSONA_PRODUCT_GUARD.search(query_text):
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
        db.add(Message(app_id=app.id, role="bot", content=_PERSONA_RESPONSE, sources=[], meta={}))
        await db.commit()
        return QueryResponse(
            answer=_PERSONA_RESPONSE,
            sources=[],
            usage=UsageInfo(
                tokens_in=0, tokens_out=0, latency_ms=elapsed_ms, chunks_used=0
            ),
            cached=False,
            tool_calls=None,
        )

    # 0. Greeting / small-talk fast-path (pure conversational input, no RAG/LLM)
    greeting = _try_greeting(query_text) if use_deterministic else None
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

    # 0. Order-tracking fast-path: 'track my order', 'where is ORD-000432',
    # 'my name is X, what happened to my order?' — answered deterministically
    # from the order table rows (no LLM, exact statuses).
    order_ans = (
        await _try_order_lookup(db, app.id, query_text) if use_deterministic else None
    )
    if order_ans:
        reply, source_chunks, used_chunk_ids = order_ans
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

    # 1. Check Redis Cache — only if the app has caching enabled AND the request
    # explicitly asked to reuse cached answers (chat "use cached" on). No cache
    # read happens by default — fresh answers are always generated unless the
    # caller opts in with use_cache: true.
    if app.cache_enabled and request.use_cache is True:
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

    # 1.4 Budget/constraint fast-path: deterministic catalog math (closest/cheapest under $X).
    budget_ans = (
        await _try_budget_match(db, app.id, query_text)
        if use_deterministic and not policy_intent
        else None
    )
    if budget_ans:
        reply, source_chunks, used_chunk_ids = budget_ans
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

    # 1.4.5 Catalog comparison fast-path: compare two named products (0 tokens).
    compare_ans = (
        await _try_compare_products(db, app.id, query_text)
        if use_deterministic and not policy_intent
        else None
    )
    if compare_ans:
        reply, source_chunks, used_chunk_ids = compare_ans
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

    # 1.5 Catalog fast-path: deterministic stock / price / cheapest answers from table rows.
    catalog_ans = (
        await _try_catalog_match(db, app.id, query_text)
        if use_deterministic and not policy_intent
        else None
    )
    if catalog_ans:
        reply, source_chunks, used_chunk_ids = catalog_ans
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

    # 1.6 Closest-match fast-path: exact entity absent but nearest catalog model exists.
    closest = (
        await _try_closest_match(db, app.id, query_text)
        if use_deterministic and not policy_intent
        else None
    )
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
    gen_error = None

    if effective_mode == "agentic":
        # 3a. Agentic RAG Pipeline
        agent_res = await agentic_query(
            db=db,
            redis=redis,
            app=app,
            query=query_text,
            query_embedding=query_embedding,
            llm_config=llm_config,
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

        # Direct structured lookup fast-path for catalog/price queries.
        direct_answer = (
            _try_structured_lookup(query_text, candidates)
            if use_deterministic and not policy_intent
            else None
        )
        if direct_answer:
            used_chunk_ids = [str(c.chunk_id) for c in candidates[:rerank_k]]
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
                for c in candidates[:rerank_k]
                if str(c.chunk_id) in used_id_set
            ]
        else:
            # Reranking (local cross-encoder by default; LLM fallback) — skipped when an exact match was found (authoritative)
            if exact_match:
                reranked = candidates[:rerank_k]
            else:
                if get_settings().RERANK_USE_LOCAL:
                    try:
                        reranked = await rerank_chunks_local(
                            query=query_text,
                            candidates=candidates,
                            top_k=rerank_k,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Local rerank failed (%s); using LLM rerank", exc)
                        reranked = await rerank_chunks(
                            query=query_text,
                            candidates=candidates,
                            top_k=rerank_k,
                        )
                else:
                    reranked = await rerank_chunks(
                        query=query_text,
                        candidates=candidates,
                        top_k=rerank_k,
                    )

            # Context assembly capped at max_context_tokens
            context_str, used_chunk_ids = build_context(
                reranked, max_tokens=context_budget
            )

            # Happy-path: no usable context — never let the LLM hallucinate.
            if not context_str.strip():
                answer = (
                    "I couldn't find anything relevant in the knowledge base to answer "
                    "that. Could you rephrase your question?"
                )
                tokens_in = tokens_out = 0
            else:
                # Synthesis LLM Generation (graceful fallback on transient LLM failure)
                try:
                    gen_res = await generate_answer(
                        query=query_text,
                        context=context_str,
                        max_tokens=app.max_output_tokens or 800,
                        app_name=app.name,
                        timeout=generation_timeout,
                        system_prompt=app.system_prompt or None,
                        llm_config=llm_config,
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
                        "error": _friendly_llm_error(exc),
                    }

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
    #    caching enabled. Also never cache a refusal, a fallback, or an
    #    "cannot be determined" reply: those aren't worth serving to everyone
    #    for an hour, and a corrected answer must not be masked by a cached
    #    low-quality one.
    ttl = settings.DEFAULT_CACHE_TTL
    low_quality = (
        ("couldn't find anything" in answer.lower())
        or ("cannot be determined" in answer.lower())
        or ("isn't available" in answer.lower())
        or answer.startswith("Here's the most relevant information I found")
        or not answer.strip()
    )
    if not low_quality and app.cache_enabled and request.store_cache is True:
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
