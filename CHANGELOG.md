# Changelog

## v0.2.0 — Human-like reasoning (2026-08-04)

### New
- **Instant greeting/small-talk fast-path**: `hi`, `hello`, `thanks`, `bye`, etc. are answered directly (0 tokens, ~40 ms) without triggering embedding, retrieval, or the LLM (previously a greeting took ~55 s through the full RAG pipeline).
- **Closest-match product recommendations**: when the exact product/variant is not in the catalog, the assistant now explains it and recommends the nearest models with stock status and price — e.g. "do you have iphone 14 pro" → "We don't carry 'iphone 14 pro' … the closest we have is iphone 14 — out of stock (4,790$). For an in-stock option, iphone 13 — in stock (4,430$)." (0 tokens, ~20 ms).
- **Variant entity extraction**: handles `pro`, `pro max`, `mini`, `plus`, `ultra`, `air`, `se`, `xtreme`, `lite` and memory suffixes (`256gb`), reducing them to the base model for catalog matching. Handles out-of-range models (e.g. `iphone 2000` → closest carried `iphone 1004`).
- **Graceful LLM fallback**: if the LLM is unavailable/rate-limited, the API returns a context-based answer instead of a 500.
- **Humanized generation prompt**: the assistant phrases answers conversationally (e.g. "We don't have X, but we do have Y in/out of stock") instead of terse factual output.

### Changed
- `app/routers/query.py`: added greeting fast-path, closest-match fast-path (`_try_closest_match`), variant stripping (`_strip_variants`, `_asked_entity_from_query`), context fallback (`_fallback_answer`).
- `app/services/generation.py`: updated system prompt for natural, recommendation-style phrasing.

### Fixed
- Guard against malformed catalog chunks (collapsed table headers) producing garbage product rows.
- Base-model token normalization for entities with trailing separators (e.g. `PT10-PROMO`).

### Performance
- Greeting: 55 s → ~40 ms (0 tokens).
- Closest-match: full RAG/LLM → ~20 ms (0 tokens).
- Price/structured lookups already 0-token fast-path (unchanged, ~1 s).

## v0.1.0 — Initial deployment
- Multi-tenant RAG API (FastAPI) with BM25 + pgvector hybrid search, RRF fusion, regex boosting, LLM reranking, agentic mode, Redis caching.
- Local embeddings via fastembed (`BAAI/bge-small-en-v1.5`), OpenRouter LLM for synthesis/reranking.
- Table-aware chunking, exact-match entity lookup with word-boundary regex.
- Deployed under systemd `rag-api` on Oracle ARM (Ubuntu 24.04), port 8000.
