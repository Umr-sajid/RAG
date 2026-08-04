Build a centralized, multi-tenant RAG + Agentic RAG microservice to run 
self-hosted on an Oracle ARM server with STRICT constraints: 2 vCPU, 15GB RAM 
total, shared with an existing production website that must not be affected 
(reserve 5-6GB and CPU headroom for it; the RAG service must run in Docker 
with hard memory limits, max 3-4GB).

ARCHITECTURE:
- FastAPI gateway service, Dockerized, with mem_limit and cpu constraints set 
  in docker-compose.yml from the start
- PostgreSQL + pgvector extension, separate schema/instance from any existing 
  prod DB, with work_mem and shared_buffers explicitly capped
- Redis for query caching, maxmemory capped ~300-500MB
- Multi-tenant via app_id: each app (e.g., health, gym) has its own namespace, 
  API key, and a config row (apps table) controlling: mode (simple/agentic), 
  chunk_size, top_k, max_context_tokens, max_output_tokens, max_agent_tool_calls, 
  regex_boost_patterns (jsonb list)
- LLM calls and embeddings via external API (specify provider), NOT local 
  models — the hardware can't support local inference alongside the prod site
- No local cross-encoder reranker (too CPU-heavy for 2 cores); instead 
  implement reranking via a single batched cheap-LLM-call that scores top 15 
  candidates and returns top 4-6

INGESTION PIPELINE (/ingest endpoint):
- Accept app_id, source_uri/text, metadata
- Hash content; skip re-embedding if hash unchanged for that app_id (dedup)
- Structure-aware chunking (split by headers/paragraphs first, then enforce 
  ~300-500 token chunks with ~15% overlap)
- Store parent-child chunk relationship (small chunk for retrieval precision, 
  parent section for context expansion when needed)
- Embed via API, store in pgvector with tsvector column also populated for BM25
- Idempotent: safe to re-run without duplicating data

RETRIEVAL PIPELINE (/query endpoint):
1. Check Redis cache by hash(app_id+query); return cached answer if hit
2. Classify query for exact-match triggers (numbers+units, quoted phrases, 
   codes) using per-app regex_boost_patterns from config
3. Run BM25 (Postgres ts_rank_cd) and vector (pgvector cosine) search in 
   parallel, both filtered by app_id first
4. Fuse results via Reciprocal Rank Fusion; boost/force-include any regex 
   exact matches
5. Take top ~15 fused candidates, rerank via single batched LLM scoring call, 
   keep top 4-6
6. Build final context capped at ~2.5K tokens from reranked chunks only 
   (expand to parent chunk only if needed for coherence)
7. If app config mode=agentic: allow LLM to issue up to N additional targeted 
   sub-queries (hard cap from config, e.g., max 2) before final synthesis — 
   log each tool call
8. Generate final answer with max_tokens capped per app config 
   (default ~700-800)
9. Cache result in Redis (TTL configurable), log full usage 
   (tokens in/out, latency, chunks used, cache hit/miss) to a usage_logs table

MULTI-TENANCY:
- /apps CRUD to manage per-app config and API keys
- All endpoints require app_id + API key header
- Isolated namespaces so gym app data never leaks into health app retrieval

MONITORING:
- usage_logs table: app_id, query, tokens_in, tokens_out, latency_ms, 
  cache_hit, retrieved_chunk_ids, mode
- Simple /apps/{id}/stats endpoint returning daily aggregates

DELIVERABLES, IN ORDER:
1. docker-compose.yml with memory/cpu limits set for every service
2. Postgres schema (DDL) with pgvector + tsvector columns, apps/documents/
   chunks/query_cache/usage_logs tables
3. Ingestion service code with dedup + chunking
4. Retrieval service code with hybrid search + RRF + regex boost
5. Reranking via batched LLM call
6. Generation endpoint with token budgets enforced
7. Agentic orchestration with hard call/token limits
8. A test eval script that runs a set of Q&A pairs against the pipeline and 
   reports retrieval precision, so quality can be measured, not guessed

Build incrementally, starting with docker-compose + schema, then ingestion, 
then simple RAG end-to-end before adding hybrid search, reranking, caching, 
or agentic mode. At each stage, confirm memory usage stays within the 3-4GB 
container limit before proceeding to the next.
