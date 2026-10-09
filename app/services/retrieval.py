"""Hybrid search service combining BM25 (tsvector) + pgvector Cosine search with Reciprocal Rank Fusion and Regex boosting."""

import re
from typing import Any, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas import ChunkScore

_LOOKUP_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-_ ]{1,40}?\d[\d\-\.]*", re.IGNORECASE)
_QUOTED_RE = re.compile(r'"([^"]+)"')
_ENTITY_TAIL_RE = re.compile(r"([A-Za-z][A-Za-z0-9\-_]*\s*\d[\d\-\.]*)\s*$")
_WORD_RE = re.compile(r"[a-z0-9]+")

# Query filler + table-header words that must never act as product-family
# signals (they match every catalog row and would drown the force-include).
_FAMILY_STOPWORDS = frozenset(
    "what which who whom whose when where why how is are was were been being "
    "the a an of to for in on at with from by you your yours me my our ours "
    "have has had hasnt have has do does did done can could will would should "
    "much many cost costs price prices pricing cheap cheapest cheaper budget "
    "offer offers offering show shows list lists give gives get gets need needs "
    "want wants like know tell tells about there their they them then than "
    "this that those these and and/or or but not no yes all any some more most "
    "one two three here store shop shops buy buys sell sells sale stock stocks "
    "available availability product products category categories usd price id "
    "ids name names status item items thing things unit units order orders".split()
)

# Irregular plurals the naive singularizer cannot reach (mice -> mouses ✗).
_IRREGULAR_PLURALS = {"mice": "mouse", "feet": "foot", "teeth": "tooth"}


def _trigram_set(s: str) -> set:
    padded = f"  {s} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _trigram_sim(a: str, b: str) -> float:
    """pg_trgm-style similarity in pure Python (2*|A∩B| / (|A|+|B|))."""
    if not a or not b:
        return 0.0
    ta, tb = _trigram_set(a), _trigram_set(b)
    denom = len(ta) + len(tb)
    return (2.0 * len(ta & tb) / denom) if denom else 0.0


def _singular_variants(token: str) -> List[str]:
    """Naive singular forms so plurals/typo-plurals hit singular catalog text."""
    out = []
    if token in _IRREGULAR_PLURALS:
        out.append(_IRREGULAR_PLURALS[token])
    if token.endswith("ies") and len(token) > 5:
        out.append(token[:-3] + "y")
    if token.endswith("ses") and len(token) > 5:
        out.append(token[:-2])
    elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
        out.append(token[:-1])
    return [v for v in out if v and v != token]


def _extract_lookup_tokens(query: str) -> List[str]:
    """Extract exact-match entity tokens from a query for direct substring lookup.

    Returns normalized lowercase tokens: quoted phrases ("PT10-PROMO") and
    trailing alphanumeric+number entities (e.g. "iphone 6", "iphone 999" from
    "how much does iphone 999 cost"). Full-phrase matches are discarded.
    """
    tokens: List[str] = []
    for match in _QUOTED_RE.findall(query):
        t = re.sub(r"\s+", " ", match).strip().lower()
        if t:
            tokens.append(t)
    for match in _LOOKUP_TOKEN_RE.findall(query):
        t = re.sub(r"\s+", " ", match).strip().lower()
        tail = _ENTITY_TAIL_RE.search(t)
        if tail:
            entity = tail.group(1).strip().lower()
            if entity and entity not in tokens:
                tokens.append(entity)
    return tokens


def _token_to_word_regex(token: str) -> str:
    """Convert an entity token into a word-boundary regex pattern for exact matching."""
    escaped = re.escape(token)
    return rf"(^|[^0-9A-Za-z]){escaped}($|[^0-9A-Za-z])"


def _extract_family_tokens(query: str) -> List[str]:
    """Candidate product-family words from a query (typo-tolerant lookup input).

    Lowercase alphanumerics, length >= 4, minus filler/table-header stopwords.
    """
    seen: List[str] = []
    for w in _WORD_RE.findall(query.lower()):
        if len(w) < 4 or w in _FAMILY_STOPWORDS or w in seen:
            continue
        seen.append(w)
    return seen


async def _family_term_rows(
    db: AsyncSession, app_id: UUID, terms: List[str], limit: int = 10
) -> List[dict]:
    """Chunks whose content contains any of the terms (case-insensitive substring)."""
    if not terms:
        return []
    where_clause = " OR ".join(["c.content ILIKE :f%d" % i for i in range(len(terms))])
    params: dict[str, Any] = {"app_id": str(app_id), "limit": limit}
    for i, t in enumerate(terms):
        params["f%d" % i] = f"%{t}%"
    sql = text(f"""
        SELECT
            c.id AS chunk_id,
            c.content,
            c.document_id,
            d.source_uri,
            c.parent_chunk_id,
            (SELECT p.content FROM chunks p WHERE p.id = c.parent_chunk_id) AS parent_content,
            c.token_count
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id AND d.enabled = true AND ({where_clause})
        LIMIT :limit
    """)
    res = await db.execute(sql, params)
    return [dict(row) for row in res.mappings().all()]


async def _app_vocab_words(db: AsyncSession, app_id: UUID, limit: int = 5000) -> List[str]:
    """Distinct lowercase words (len>=4) across this app's enabled chunks."""
    sql = text("""
        SELECT w AS word FROM (
            SELECT DISTINCT regexp_split_to_table(lower(c.content), '[^a-z0-9]+') AS w
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.app_id = :app_id AND d.enabled = true
        ) v WHERE length(w) >= 4
        LIMIT :limit
    """)
    res = await db.execute(sql, {"app_id": str(app_id), "limit": limit})
    return [row[0] for row in res.all()]


async def _family_fuzzy_lookup(
    db: AsyncSession, app_id: UUID, tokens: List[str], limit: int = 10
) -> tuple[List[dict], dict]:
    """Force-include chunks for product-family words, tolerating typos/plurals.

    Tier 1 (exact): token or a singular variant appears verbatim in chunks.
    Tier 2 (fuzzy): otherwise correct the token against this app's own
    vocabulary with trigram similarity >= 0.5 ("ouse" -> "mouse") and include
    chunks containing the correction. Returns (rows, {token: used_term}).
    """
    if not tokens:
        return [], {}
    used: dict[str, str] = {}
    exact_terms: List[str] = []
    missed: List[str] = []

    # Tier 1: verbatim token plus every singular variant that hits, so
    # plurals pull both forms ("laptops" -> "laptop" product rows AND any
    # "laptops" FAQ text). Tokens with no hit at all go to fuzzy correction.
    for tok in tokens:
        hit_any = False
        for cand in [tok, *_singular_variants(tok)]:
            if cand in exact_terms:
                hit_any = True
                continue
            if await _family_term_rows(db, app_id, [cand], limit=1):
                used.setdefault(tok, cand)
                exact_terms.append(cand)
                hit_any = True
        if not hit_any:
            missed.append(tok)

    # Tier 2: trigram-correct the misses against the app's vocabulary.
    if missed:
        vocab = await _app_vocab_words(db, app_id)
        vsets = [(w, _trigram_set(w)) for w in vocab]
        for tok in missed:
            best_word, best_sim = "", 0.0
            for cand in [tok, *_singular_variants(tok)]:
                cset = _trigram_set(cand)
                denom_base = len(cset)
                for word, wset in vsets:
                    if word == cand:
                        best_word, best_sim = word, 1.0
                        break
                    denom = denom_base + len(wset)
                    sim = (2.0 * len(cset & wset) / denom) if denom else 0.0
                    if sim > best_sim:
                        best_word, best_sim = word, sim
                if best_sim >= 1.0:
                    break
            if best_sim >= 0.5 and best_word:
                used[tok] = best_word
                exact_terms.append(best_word)

    if not exact_terms:
        return [], {}
    # De-dupe terms, keep query order.
    terms = list(dict.fromkeys(exact_terms))
    rows = await _family_term_rows(db, app_id, terms, limit=limit)
    return rows, used


async def _exact_match_lookup(
    db: AsyncSession, app_id: UUID, tokens: List[str], limit: int = 10
) -> List[dict]:
    """Find chunks containing any exact entity token via word-boundary regex search."""
    if not tokens:
        return []
    patterns = [_token_to_word_regex(t) for t in tokens]
    where_clause = " OR ".join(["c.content ~* :p%d" % i for i in range(len(patterns))])
    params: dict[str, Any] = {"app_id": str(app_id), "limit": limit}
    for i, p in enumerate(patterns):
        params["p%d" % i] = p

    sql = text(f"""
        SELECT
            c.id AS chunk_id,
            c.content,
            c.document_id,
            d.source_uri,
            c.parent_chunk_id,
            (SELECT p.content FROM chunks p WHERE p.id = c.parent_chunk_id) AS parent_content,
            c.token_count
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id AND d.enabled = true AND ({where_clause})
        LIMIT :limit
    """)
    res = await db.execute(sql, params)
    return [dict(row) for row in res.mappings().all()]


async def hybrid_search(
    db: AsyncSession,
    app_id: UUID,
    query: str,
    query_embedding: List[float],
    top_k: int = 15,
    regex_patterns: Optional[List[dict]] = None,
    exact_match_lookup: bool = True,
) -> Tuple[List[ChunkScore], bool]:
    """Execute parallel BM25 and vector search, fuse with RRF, apply regex pattern boosting, and force-include exact entity matches.

    Pass ``exact_match_lookup=False`` to disable the entity force-include step
    (used for policy/FAQ questions, where a product number like '13' or '800'
    would otherwise force unrelated catalog rows into the context).
    """

    app_id_str = str(app_id)
    embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

    # 1. BM25 Search Query (using ts_rank_cd and plainto_tsquery)
    bm25_sql = text("""
        SELECT 
            c.id AS chunk_id,
            c.content,
            c.document_id,
            d.source_uri,
            c.parent_chunk_id,
            (SELECT p.content FROM chunks p WHERE p.id = c.parent_chunk_id) AS parent_content,
            c.token_count,
            ts_rank_cd(c.tsv, plainto_tsquery('english', :query)) AS bm25_score
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id
          AND d.enabled = true
          AND c.tsv @@ plainto_tsquery('english', :query)
        ORDER BY bm25_score DESC
        LIMIT :limit
    """)

    # 2. Vector Cosine Distance Search Query (using pgvector <=> operator)
    vector_sql = text("""
        SELECT 
            c.id AS chunk_id,
            c.content,
            c.document_id,
            d.source_uri,
            c.parent_chunk_id,
            (SELECT p.content FROM chunks p WHERE p.id = c.parent_chunk_id) AS parent_content,
            c.token_count,
            (c.embedding <=> CAST(:embedding AS vector)) AS distance
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.app_id = :app_id
          AND d.enabled = true
          AND c.embedding IS NOT NULL
        ORDER BY c.embedding <=> CAST(:embedding AS vector) ASC
        LIMIT :limit
    """)

    limit = max(top_k * 2, 30)

    # Execute searches in parallel (await sequentially in async loop)
    bm25_res = await db.execute(bm25_sql, {"app_id": app_id, "query": query, "limit": limit})
    vector_res = await db.execute(vector_sql, {"app_id": app_id, "embedding": embedding_str, "limit": limit})

    bm25_rows = bm25_res.mappings().all()
    vector_rows = vector_res.mappings().all()

    # Reciprocal Rank Fusion (RRF)
    k = 60
    rrf_scores: dict[str, float] = {}
    chunk_map: dict[str, dict[str, Any]] = {}

    for rank, row in enumerate(bm25_rows):
        cid = str(row["chunk_id"])
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))
        if cid not in chunk_map:
            chunk_map[cid] = dict(row)

    for rank, row in enumerate(vector_rows):
        cid = str(row["chunk_id"])
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))
        if cid not in chunk_map:
            chunk_map[cid] = dict(row)

    # Regex boost classification
    pattern_objs = []
    if regex_patterns:
        for p in regex_patterns:
            if isinstance(p, dict):
                pat = p.get("pattern")
                boost = p.get("boost", 1.5)
            else:
                pat = getattr(p, "pattern", None)
                boost = getattr(p, "boost", 1.5)
            if pat:
                try:
                    pattern_objs.append((re.compile(pat, re.IGNORECASE), boost))
                except re.error:
                    pass

    # Score calculation & regex boosting
    candidates = []
    for cid, base_rrf in rrf_scores.items():
        data = chunk_map[cid]
        content = data["content"]
        boost_factor = 1.0
        force_include = False

        for compiled_re, b_val in pattern_objs:
            if compiled_re.search(query) or compiled_re.search(content):
                boost_factor *= b_val
                force_include = True

        final_score = base_rrf * boost_factor
        candidates.append(
            {
                "chunk_score": ChunkScore(
                    chunk_id=data["chunk_id"],
                    content=data["content"],
                    score=final_score,
                    token_count=data["token_count"],
                    document_id=data["document_id"],
                    source_uri=data["source_uri"],
                    parent_chunk_id=data["parent_chunk_id"],
                    parent_content=data["parent_content"],
                ),
                "force_include": force_include,
                "score": final_score,
            }
        )

    # Exact-match entity lookup: force-include direct substring hits.
    exact_match_found = False
    lookup_tokens = _extract_lookup_tokens(query)
    if exact_match_lookup and lookup_tokens:
        exact_rows = await _exact_match_lookup(db, app_id, lookup_tokens, limit=top_k)
        existing = {str(c["chunk_score"].chunk_id) for c in candidates}
        for row in exact_rows:
            cid = str(row["chunk_id"])
            if cid in existing:
                continue
            exact_match_found = True
            candidates.append(
                {
                    "chunk_score": ChunkScore(
                        chunk_id=row["chunk_id"],
                        content=row["content"],
                        score=float(rrf_scores.get(cid, 1.0)) * 1000.0,
                        token_count=row["token_count"],
                        document_id=row["document_id"],
                        source_uri=row["source_uri"],
                        parent_chunk_id=row["parent_chunk_id"],
                        parent_content=row["parent_content"],
                    ),
                    "force_include": True,
                    "score": float(rrf_scores.get(cid, 1.0)) * 1000.0,
                }
            )
        for c in candidates:
            if c["chunk_score"].chunk_id in {row["chunk_id"] for row in exact_rows}:
                exact_match_found = True

    # Product-family rescue: catalog questions ("cheapest mouse") fail BM25
    # entirely (AND semantics over words like cheapest/offer that never appear
    # in product rows) and typos ("ouse") fail vector search. Force-include
    # chunks containing the family word — typo-corrected against this app's
    # own vocabulary — so the reranker/LLM actually sees the right rows.
    # Gated by the same flag as entity lookup (off for policy/FAQ questions).
    if exact_match_lookup:
        family_rows, _family_used = await _family_fuzzy_lookup(
            db, app_id, _extract_family_tokens(query), limit=top_k
        )
        existing_ids = {str(c["chunk_score"].chunk_id) for c in candidates}
        for row in family_rows:
            cid = str(row["chunk_id"])
            if cid in existing_ids:
                continue
            existing_ids.add(cid)
            exact_match_found = True
            candidates.append(
                {
                    "chunk_score": ChunkScore(
                        chunk_id=row["chunk_id"],
                        content=row["content"],
                        score=float(rrf_scores.get(cid, 1.0)) * 1000.0,
                        token_count=row["token_count"],
                        document_id=row["document_id"],
                        source_uri=row["source_uri"],
                        parent_chunk_id=row["parent_chunk_id"],
                        parent_content=row["parent_content"],
                    ),
                    "force_include": True,
                    "score": float(rrf_scores.get(cid, 1.0)) * 1000.0,
                }
            )

    # Sort: force-included first, then by score descending
    candidates.sort(key=lambda x: (1 if x["force_include"] else 0, x["score"]), reverse=True)

    return [c["chunk_score"] for c in candidates[:top_k]], exact_match_found
