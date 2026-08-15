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
            p.content AS parent_content,
            c.token_count
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        LEFT JOIN chunks p ON c.parent_chunk_id = p.id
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
            p.content AS parent_content,
            c.token_count,
            ts_rank_cd(c.tsv, plainto_tsquery('english', :query)) AS bm25_score
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        LEFT JOIN chunks p ON c.parent_chunk_id = p.id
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
            p.content AS parent_content,
            c.token_count,
            (c.embedding <=> CAST(:embedding AS vector)) AS distance
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        LEFT JOIN chunks p ON c.parent_chunk_id = p.id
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

    # Sort: force-included first, then by score descending
    candidates.sort(key=lambda x: (1 if x["force_include"] else 0, x["score"]), reverse=True)

    return [c["chunk_score"] for c in candidates[:top_k]], exact_match_found
