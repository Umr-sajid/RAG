# RAG — Session Summary & Prod Promotion (2026-11-07)

> Start-here file if the session is removed. Everything below is true as of **2026-11-07 ~09:45 UTC** (prod on `f763dab`). Update this file, then delete it from chat history — this is the single source of truth.

---

## 1. Environments (do not mix)

| | **Prod** | **Test** |
|---|---|---|
| Directory | `/home/ubuntu/RAG` | `/home/ubuntu/RAG-test` |
| Branch | `main` @ `f763dab` (2026-11-07) | `test` @ `f763dab` (same commit) |
| Port | **8000** | **8001** |
| systemd | `rag-api.service` (CPUQuota 80%, 3G) | `rag-api-test.service` (CPUQuota 50%, 2G) |
| DB | `rag_db` | `rag_db_test` |
| Redis DB | `0` | `1` |
| Python | `/home/ubuntu/RAG/venv` (shared by both) | same venv |
| App | **Ecommerce** — ID `91b4e863-e95c-4c0f-b4ff-71227b217715` (same ID both envs) | same |
| Corpus | `orders_700.txt` (117 chunks) + `products_1000.txt` (167 chunks) = 284 | identical |
| Console login | prod users: `customer@cobalt.com`, `tauha`, `test`, `Lone@2655` | `testadmin` / `TestAdmin123!` |
| .env | `/home/ubuntu/RAG/.env` → DB `rag_db`, Redis `/0` | `/home/ubuntu/RAG-test/.env` → DB `rag_db_test`, Redis `/1` |

- Postgres creds live in `.env` (`rag_user`, `changeme`). Sudo password is `umar` (prompt only — never commit).
- Oracle fake-usage services **`oracle-keepalive.service` + `oracle-keepalive-mem.service`** keep RAM >20% / CPU >25% so the free instance is not reclaimed. **Do not stop them** (exhibition Monday 2026-11-09). They are the reason CPU feels "faked" — untouched during this promotion.
- Test and prod share only the venv; DBs/Redis DB numbers are separate. Prod backup before this promotion: `/tmp/opencode/prod-promote-20261107/` + `/root/RAG-prod-backup-20261107T093550Z.tgz` + `/root/rag_db_pre_promote.dump`; code stash `stash@{0} "prod-dirty-backup-20261107T093550Z"` in `/home/ubuntu/RAG`.

## 2. Old features (already in prod before this promotion)

Prod `main` was at `6edebeb` with an uncommitted working tree (the 2026-10-09 snapshot that became test baseline `61fe0d1`). Those working-tree changes are **now committed** via the fast-forward (they became `61fe0d1` + feature commits). Committed prod history now ends at `f763dab`.

- Multi-tenant RAG API: apps, chunking, local embedding (`BAAI/bge-small-en-v1.5`, 384-dim, quantized ONNX via fastembed), retrieval + rerank + generation.
- Per-app defaults for cache/memory (`cache_store_default`, `cache_use_default`, `history_pairs_default`), console chat memory (last N Q&A), webhook support (`/webhook`, verify token, curl examples).
- Per-user conversation isolation by `session_id` (no cross-user memory leak, v1.5.2).
- Users/auth (`users`, `owner_id`), LLM presets, limits service, file upload (25MB cap, resumable 2MB chunks), OCR fallback (<40 chars/page), progress jobs.
- Retrieval improvements: regex boosts, deterministic segment splitter, Order-ID/general-ID routing, AI greetings, custom cache Q&A, fast-answer toggle, honest “cannot be determined” for missing facts.
- UI: console (`index.html`, `login.html`), `usage.html` removed.

## 3. New features (promoted 2026-11-07, commit range `61fe0d1..f763dab`)

Three feature groups, **11 commits** + baseline:

### A. Data Saving / lead capture — HIDDEN
- Commits: `423eab4`, `ab2ec11`, `ab303c8`, `8bf7b0a`, `babfeae`, `aced1d2`, `a4e69d4`, `06b9b54`, `a8af595`.
- What it does: bot can collect visitor data (name/phone/email/order_id…) per app and write rows to the company’s **Google Sheets** via a pasted **service-account key** (kept in DB, only `client_email` displayed), multiple sheet connections add/delete/activate, per-sheet column mapping, TEST row, webhook + App API paths, local `leads` audit + CSV export. Requires `google-auth>=2.0` (added to `requirements.txt`).
- **State on prod right now: hidden and disabled.** `LEAD_OUTPUT_ENABLED = false` (`app/static/index.html` ~L2625), `btnLead` is `display:none`, loader calls skipped; `apps.lead_capture_enabled = false`; `lead_fields`/`leads`/`sheet_connections` tables exist but have 0 rows. **To show:** flip `LEAD_OUTPUT_ENABLED` to `true` + enable toggle in console. Form path was removed (Sheets direct only).
- Schema auto-migrants in `app/main.py` lifespan (`lead_capture tables + apps lead columns ready` on startup) — idempotent `CREATE TABLE IF NOT EXISTS` / `ADD COLUMN IF NOT EXISTS`, no manual SQL needed.

### B. Conversation-aware cache v2 (privacy fix) — LIVE on prod
- Commit: `f763dab`. Tests: `tests/test_caching.py` (12) + `tests/test_leadcapture.py` (22) = **34/34 pass**.
- Problem fixed: personal answers (“my name is Umar”) leaked across users via a shared cache.
- Rule: plain, history-free questions → **shared** cache; anything personal or follow-up → **per-session** cache. Detection = `_PERSONAL_QUERY_RE` on question (`my name/email/phone…`, `name is`, `call me`, `what is my`, `remember me`, `you know me`, `NNNNNN`, email, 9+ digits) **plus** `_has_conversation_history` (`SELECT … LIMIT 1`, fail-safe True).
- Keys: `rag:cache:v2:{app}:g:{digest}` (shared) and `rag:cache:v2:{app}:s:{sha256(session_id)[:16]}:{digest}` (session). Disabled set `rag:cache:v2:disabled:{app}`. TTLs: session 24h (`SESSION_CACHE_TTL_SECONDS`), shared 7d, custom 90d. `set_cached_response` never clears disabled markers; `update_cached_response` preserves scope+custom flag. Cache manager lists **shared only**; custom Q&A stays shared and overrides in-session.
- Prod Redis DB 0 currently empty (0 keys) → first queries will be misses, then correct scoping applies. Old v1 keys (none present) are ignored.

### C. No retrieval/query change
- Chunking, embedding model, retrieval, rerank, generation untouched. That is intentional — accuracy was good and must stay good.

### D. Embedding (BYOK) — TEST ONLY (built 2026-11-07, NOT on prod)
- New **Embedding** top-bar button next to `API` opens a business-simple modal ("How your documents are searched"): **Default (Free, included)** = local BGE-small (no change), **Use my AI key** = reuse the app's AI connection with an embedding model (model list filtered to embedding models, "show only search models" on), **Use a separate search key** = saved named connections (add/edit/delete/set-default, `has_api_key` + last4 only, blank-keeps).
- Only 384-dim models are allowed: a server probe runs before every save (`Test & Save`); mismatches are blocked with a plain message, never silently truncated. Switching mode/model sets `embedding_reindex_needed` and shows a one-click **Re-index now** banner (background job, ProgressStore; vectors only, chunks/documents untouched).
- Code: `app/services/embedding.py` (`resolve_embedding_config`, `list/test_embedding_connection`), `app/routers/embedding_presets.py`, `embedding_presets` table + `apps.embedding_*` columns (idempotent migrations), `index.html` modal, `tests/test_embedding_byok.py` (13). Verified on test :8001: 47/47 tests, live Gemini `gemini-embedding-001` (384) created a preset, re-embedded 284/284 chunks, answers stayed correct, then restored to local + re-embedded. **Prod is untouched until you say so** — promotion = same fast-forward as §2 (migrations run on restart, defaults stay `local`). Test console: http://130.210.48.194:8001/ui (login `testadmin`).

## 4. What was NOT changed (postponed fixes)

These were investigated, **not implemented**, documented for later:
- **Upload/chunking slow for large TXT:** chunking is ms for 6KB, ~1s for 2.2MB table; the real cost is embedding (~14 chunks/s on 2 ARM cores, ~3.5/s under the 50%/80% cgroup caps) + per-chunk `db.flush()` + HNSW/tsvector per row. 25MB table ≈ 76k chunks (6 rows/chunk) → embedding alone is tens of minutes. Planned safe fixes (not done): raise test CPUQuota, warm model at startup, `encode_batch` table chunking (verified byte-identical), batched inserts, 8MB upload chunks, stage/ETA UI.
- **GTX 1060-class GPU (estimate, not tested):** embedding ~200–400 chunks/s → 6KB/37KB instant, 30MB table ~5–10 min embedding (still not 10–15s); Oracle ARM box cannot host it (needs x86/remote box, same model = same vectors, no re-index).
- **Informal/slang retrieval gaps** (see §6): neighbor-chunk misses for “who ordered…”, Roman-Urdu queries weaker. Pre-existing, retrieval-path only.

## 5. How to verify / run tests

```bash
# tests (test env — prod tests also pass, same tree)
/home/ubuntu/RAG/venv/bin/python -m pytest tests/test_caching.py tests/test_leadcapture.py -q
# health
curl http://127.0.0.1:8000/health; curl http://127.0.0.1:8001/health
# services
systemctl status rag-api.service rag-api-test.service oracle-keepalive.service oracle-keepalive-mem.service
# prod docs/chunks
# (asyncpg) SELECT count(*) FROM documents/chunks on rag_db → 2 / 284
```

Cache-isolation helper (adapt `BASE`/`appid` for prod): `/tmp/verify_cache_scope.py` (test). Style checks: `/tmp/promo_style_tests.py` (test) and 100-question eval: `/tmp/eval100_prod.py` + `/tmp/eval100_results.json` (prod). Eval categories: normal 25 / slang 25 / informal 25 / tricky (typos+no-dash) 25; 25 distinct IDs (13 orders + 12 products) ×4 styles; `use_cache=false`, no session.

## 6. Evaluation results (prod, 2026-11-07)

100 questions on **Ecommerce** (`/query`, `use_cache=false`, no session): 25 distinct facts (13 orders + 12 products) × 4 styles — **normal** (formal), **slang** (Roman Urdu), **informal** (casual English), **tricky** (typos / no-dash / `ord N` shorthand). Raw answers: `/tmp/eval100_results.json` + `/tmp/eval100_prod2.log` (copies in `eval-2026-11-07/` in the repo).

**Measured total: 79/100.** Corrected for checker artifacts: **79/100** (see notes).

| Style | Answer-correct | File routing (Orders vs Products) | Notes |
|---|---|---|---|
| Normal 25 | **24/25** | 25/25 | Only ORD-000300 owner missed (neighbor chunk). |
| Slang 25 | **20/25 measured, 22/25 true** | 25/25 | 2 "failures" are checker misses: bot answered correctly in Roman Urdu ("stock me hai") but checker required English "in stock". |
| Informal 25 | **16/25** | 25/25 | All 9 misses are genuine "cannot be determined" — "who ordered ORD-…" returns the *neighbor* 6-row chunk. Price misses same cause. |
| Tricky 25 | **19/25 measured, 17/25 true** | 25/25 | 2 "passes" are false positives: checker matched "available" inside "cannot be determined **from the available data**". `ord N` shorthand (no ORD- prefix) mostly fails. |

Pattern: **file routing 100/100, row-level accuracy ~79%**. Failures are retrieval-granularity (6 rows/chunk, English embeddings for Urdu/typo queries), not generation or cache. Fix later = chunk/embedding work in §4 (not done — exhibition freeze).

- Normal: — /25 · Slang: — /25 · Informal: — /25 · Tricky: — /25 · **Total: — /100**
- Failure pattern (expected): correct file, wrong chunk (6-row groups) or “cannot be determined” for informal/slang; price and formal are near-perfect.

## 7. Rollback (if anything breaks)

1. Stop prod: `sudo systemctl stop rag-api.service`
2. Restore code: `cd /home/ubuntu/RAG && git checkout main && git reset --hard 6edebeb` (pre-promotion HEAD).
3. Restore DB (only if migrations caused harm — they are additive, so normally skip): `sudo -u postgres pg_restore … /root/rag_db_pre_promote.dump` or via `PGPASSWORD=… pg_restore -h 127.0.0.1 -U rag_user -d rag_db`.
4. `sudo systemctl start rag-api.service` → health check.

## 8. Key files

`app/config.py` (TTLs, `UPLOAD_MAX_MB=25`), `app/main.py` (lifespan migrations, `/api/upload-limits`), `app/models.py` (`Chunk` 384-dim, lead tables), `app/routers/query.py` (`_PERSONAL_QUERY_RE`, scoped cache), `app/services/caching.py`, `app/services/chunking.py`, `app/services/embedding.py`, `app/services/indexing.py`, `app/static/index.html` (`LEAD_OUTPUT_ENABLED`), `tests/test_*.py`, `schema.sql` (reference; not run manually).

## 9. Exhibition notes (Mon 2026-11-09)

- Both services healthy. Lead button hidden so visitors don’t see unfinished capture. Cache privacy fix is live (no cross-user leak).
- Known demo caveats: large TXT uploads are slow (embedding-bound, background job shows progress); informal/slang sometimes need a rephrase (formal works best). Demo with formal questions + a small TXT for speed.
- Do not change CPU quotas or stop keepalive services before the exhibition.
