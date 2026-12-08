# Changelog

## v1.8.1 — WhatsApp QR pairing fixes (2026-12-08)

### Fixed
- **No more "Connect WhatsApp" button.** Opening the sidebar WhatsApp tab now
  starts the session and renders the QR immediately.
- **QR no longer churns.** Every code now stays valid for 60s
  (`WA_GATEWAY_QR_TIMEOUT_MS`) instead of Baileys' 20s follow-up codes, the
  dialog stops re-setting the same image on every poll, and an expired code is
  only refreshed while the dialog is open.
- **Scanning no longer fails with "check your internet connection."** Baileys
  7.1.1 crashed ACKing pairing notifications before the companion has an
  identity (`creds.me` undefined); `wa-gateway/scripts/patch-baileys.mjs`
  (run by `npm install`) backports the upstream fix. The gateway also presents
  a Chrome/macOS fingerprint and logs the exact close code/reason.

## v1.8.0 — WhatsApp QR connect + credentials dialog (2026-12-08)

### New
- **Sidebar "WhatsApp" button** replaces the old "Embed" tab. It opens a dialog
  where a business scans a real WhatsApp Web QR (Linked devices) to link its
  number to the selected app.
- **Local WhatsApp gateway** (`wa-gateway/`, Baileys) owns the sockets, one per
  app. Inbound texts are forwarded to the app's existing webhook, so answers use
  the same retrieval, prompt, cache, memory and usage limits as every other
  channel. Linked sessions survive gateway restarts; "Disconnect" unlinks and
  wipes the credentials.
- **Credentials moved into the WhatsApp dialog**: App ID, API key, webhook URL,
  webhook enable/rotate controls, and the WhatsApp verification token.
- Backend: `app/routers/whatsapp.py` proxies the gateway with console auth and
  per-app ownership checks; app deletion stops its WhatsApp session; rotating a
  webhook token updates a linked session automatically.
- The text "Embed & Index" panel is removed from the sidebar (the `/ingest` API
  remains available for API clients).

## v1.7.1 — Upload overhaul: real progress, no more OOMs, fair CPU (2026-08-22)

### Fixed
- **Uploads now show REAL byte-level progress.** The console used `fetch()`, which
  has no upload events — big files sat on a blind "Uploading…" for minutes. It now
  uses XHR: an aggregate upload card shows live %, MB transferred and MB/s while
  bytes travel, then hands off to the existing per-file extract→chunk→embed cards.
- **Oversized uploads rejected instantly instead of after a full transfer.**
  Starlette buffers whole multipart bodies before validation, so a 300MB file was
  received completely and only THEN refused with "exceeds 25 MB". Now:
  - the browser pre-checks each file against `GET /api/upload-limits` and skips
    oversized picks immediately;
  - a server middleware answers 413 in milliseconds when Content-Length exceeds
    the theoretical ceiling — no body is read.
- **rag-api no longer gets OOM-killed by uploads.** Root cause found on this box:
  `MemoryMax=1536M` in the systemd unit while the first fastembed ONNX model load
  alone drives RSS to ~1.39GB — any extra pressure killed the service mid-upload.
  Cap raised to **3G** (architecture.md budgeted 3–4GB all along).
- **The server no longer slows to a crawl during uploads.**
  - A global ingestion **semaphore caps 2 concurrent heavy jobs** (OCR, pdftotext,
    chunking, embedding); extra files queue visibly instead of stampeding both cores.
  - poppler (`pdftotext`/`pdfinfo`) and **tesseract now run via `nice -n 10`**, so
    OCR can't starve the API/prod site. Tesseract is invoked directly with the same
    `-l eng --psm 6` parameters pytesseract used — output verified byte-identical,
    and `pdf2image` renders single-threaded per page.

### Changed
- Per-file size cap is configurable: `UPLOAD_MAX_MB` in `.env` (default still 25);
  max 20 files per request (guard + documented via `/api/upload-limits`).

### Verified
- 600MB fake upload → 413 in 8ms (was: minutes of transfer, then rejection).
- Text PDF + 500KB TXT + image-only scanned PDF uploaded through the live API:
  extraction/OCR → chunking → embedding → done; query over OCR'd content returns
  the correct answer. Memory trace: peak ~1.39GB, well under the new cap.
- Note: this box also runs `oracle-keepalive-mem.service` (stress-ng pinning 3.5GB)
  and keepalive scripts consuming ~60% CPU permanently — uploads share what's left
  of the 2 vCPUs. Tuning those is out of scope but directly affects ingest speed.

## v1.7.0 — Multi-tenant SaaS: user accounts, lifetime token quotas, rate limits (2026-08-22)

### New
- **Multi-user SaaS accounts** (`users` table): the console is no longer a single
  .env login. `role='admin'` is the platform owner (manages every account and
  every app); `role='user'` is a customer account that creates and manages ONLY
  its own apps. Passwords are stored as PBKDF2-SHA256 hashes (390k iterations,
  stdlib) — no plaintext credentials anywhere.
- **Admin Users panel** (header "Users" button, admins only): create accounts,
  reset passwords, set **lifetime token limits** and **rate limits**, enable /
  disable accounts, and delete accounts (cascade-deletes all their apps;
  usage history is kept). Guardrails: you can't delete/disable your own
  account or remove the last active admin.
- **Lifetime token quota per account**: an optional `token_limit_total` caps
  tokens_in+tokens_out summed across ALL of the account's apps. Enforced at
  the top of `/query/{app_id}` and on every webhook message — once reached,
  calls fail fast with a clear 429 ("Token quota exhausted…") until an admin
  raises/removes the cap. The live count is an exact Redis counter seeded from
  PostgreSQL and re-seeded hourly; if Redis is down it falls back to a direct
  DB aggregate (slower, still correct).
- **Per-account rate limiting**: requests/minute across an account's apps
  (`rate_limit_per_min`, default 60) via Redis fixed windows; platform-owned
  (ownerless) apps are keyed per-app at the default. The webhook's existing
  60/min abuse cap stays as an extra layer. Sign-in attempts are also rate
  limited (10/IP/minute).
- **Disabled-account kill switch**: disabling a user instantly logs them out
  (sessions validate against the DB on every request), rotates their apps'
  API keys & webhook tokens so held credentials die immediately, and every
  owned app answers 403 without touching the AI pipeline.
- **App ownership**: new `apps.owner_id`. Customers see/manage only their own
  apps in the console (apps list/create/get/update/delete, files, upload jobs,
  conversation, stats, cache manager, webhook config); other tenants' apps
  return 404 (existence is never confirmed). Usage dashboards (/usage page)
  aggregate only the signed-in customer's own apps; global LLM settings are
  admin-only and hidden from customer UIs.
- **Password self-change** (`POST /api/auth/password`) and role-aware
  `/api/auth/status`.

### Changed
- Console routers are mounted under `require_console_user` instead of the old
  single-admin gate; per-route ownership/admin checks live inside each router.
- `.env` `ADMIN_USERNAME`/`ADMIN_PASSWORD` (+`ADMIN2_*`, `ADMIN_EXTRA_USERS`)
  remain a **bootstrap/recovery** path: at startup any pair whose username has
  no row yet is seeded as an admin. Runtime password changes survive restarts.
  Lost-password recovery: add a NEW pair (e.g. `ADMIN2_*`), restart, sign in,
  fix accounts in the Users panel.
- Old session cookies are invalid (tokens now carry uid+role) — everyone signs
  in again once after deploy.

### Untouched
- The entire RAG/AI pipeline: retrieval, reranking, generation, caching,
  memory, webhooks payload handling — zero behavior changes for existing API
  keys and webhook URLs.

### Verified
- python -m compileall clean; migrations run idempotently against an existing
  production-shaped DB (users table created, apps.owner_id added, legacy apps
  keep working as platform-owned).
- Quota: account with `token_limit_total=1` → immediate 429 on /query and
  webhook; unlimited accounts unaffected. Rate limit: 1/min account rejects
  request #2 within the window. Disabled account → 403 everywhere.
- Customer A cannot list/open/delete customer B's apps (404); admin sees all.
- Existing env admin logs in seamlessly (auto-migrated into the users table).

## v1.5.6 — Per-app defaults for cache & memory (2026-08-20)

### Added
- The console "Cache Qs", "Use cache" and "Memory depth" controls are now
  **per-app server-side settings** (stored on the app), not just browser-local.
  Toggling them in the console persists to the backend (`PUT /apps/{id}`), and
  the buttons are seeded from the server on app select.
- The `/query` API **and** the webhook automatically use each app's defaults:
  a simple webhook payload `{"message": "..."}` now respects that app's
  Cache Qs / Use cache / memory-depth settings — differently per app — with no
  extra fields needed.
- Per-request values still win: an explicit `use_cache`, `store_cache`,
  `history_pairs` (or webhook `session_id`) in the payload overrides the app
  default for that single call.
- Existing apps default to `off / off / 10` — identical to prior behavior.

## v1.5.5 — Full-featured curl examples + webhook feature flags (2026-08-20)

### Added
- The "curl examples" modal now shows two complete commands (Query API and
  Webhook) covering every feature: `session_id`, `history_pairs` (memory depth),
  `use_cache`, `store_cache`, `top_k`, and (webhook) `mode`. Each block starts
  with a comment explaining what every field does.

### Changed
- Webhooks now honor `use_cache`, `store_cache`, `top_k`, and `mode` from the
  payload (in addition to `session_id` and `history_pairs`). Only correct types
  are accepted; absent/invalid values are ignored, so a bare
  `{"message": "..."}` keeps working exactly as before.

## v1.5.4 — Configurable memory depth (2026-08-20)

### Added
- New "Memory" dropdown in the console chat header (next to the cache toggles
  and Clear chat) to control how many previous question+answer exchanges are fed
  to the AI per chat. Options: 5, 10, 15, 20, 25, 30, or Custom (any whole number
  from 1 to 1000). Per-app setting, persisted in the browser.
- Backend now honors an optional `history_pairs` field on `/query` requests and
  webhook payloads (default 10, clamped to 1–1000; invalid values are ignored).
  Still fully isolated per `session_id` — the memory depth only widens the
  context window, never crosses between users.

## v1.5.3 — Console chat memory + fixed curl examples (2026-08-19)

### Fixed
- Console "curl examples" modal: the webhook example incorrectly used the
  `"query"` field, but webhooks read `"message"` — the copy-pasted command
  would have failed with a 400. It now shows `{"message": "..."}`.
- Console chat panel sent no `session_id`, so the console itself was stateless
  ("my name is bilal" → "what is my name?" was forgotten). The panel now
  auto-generates a per-app session (`console-<uuid>` persisted in
  localStorage) and sends it with every `/query` call, so the console
  remembers its own conversation — still fully isolated from website visitors
  and WhatsApp senders.

## v1.5.2 — Per-user conversation isolation (session_id) (2026-08-19)

### Fixed
- **Cross-user data leak in conversation memory**: memory and the `messages`
  table were keyed only by app, so every person talking to an app (website
  visitors, WhatsApp senders, API clients) shared the same last-10-question
  history — e.g. "my name is bilal" from site 1 was answered on site 2's chat.
  Conversation threads are now isolated per **`session_id`**:
  - `QueryRequest` accepts an optional `session_id` (thread UUID, ≤128 chars).
  - `messages.session_id` column + `(app_id, session_id, id)` index added
    idempotently at startup; legacy rows stay visible in the console but are
    never fed into any session's memory.
  - `_load_conversation_history` is scoped to `(app_id, session_id)`; message
    writes tag the session.
  - Webhooks auto-derive a stable thread: WhatsApp/Telegram sender phone or
    `chat_id` → `wa:<phone>` / `chat:<id>`; website widgets can send an explicit
    `session_id` per visitor.
  - **No `session_id` = stateless**: the request is answered with no memory and
    can never read another person's history.
- Conversation endpoints accept an optional `session` filter to inspect/clear a
  single thread.

### Verified
- Session A "my name is bilal" → A follow-up "what is my name?" → "Your name is
  bilal." Session B (same app) "what is my name?" → "cannot be determined".
  Stateless request → "cannot be determined".
- WhatsApp sender 1 "my name is karim" → sender 1 remembers; sender 2 does not.
- Eval suite: 4/4 PASS (no regression).

## v1.5.1 — Conversation memory + fast answers (2026-08-19)

### New
- **Conversation memory**: every answer is generated with the last **10 customer question + AI answer exchanges** for the app (capped at ~2000 tokens) so the AI remembers what is going on in the chat. Works in simple RAG, agentic, and greeting paths. Verified live: "what is the cheapest keyboard you have?" → *Zenith Mechanical Keyboard E65, $83.05*; "how much does **that one** cost?" → *the Zenith Mechanical Keyboard E65 is priced at 83.05 dollars*.
- **Memory-aware prompting**: a CONVERSATION MEMORY instruction tells the LLM to answer referential follow-ups ("it", "that", "what did you just say") from the conversation history rather than an unrelated retrieved snippet.

### Fixed
- **Average answer time dropped from 10s+ to ~3.5–5.5s (RAG) and ~1s (greetings)**.
  - The global AI model was `models/gemini-3.5-flash`, whose free tier allows only 20 requests/day; once exhausted it stalled and returned truncated answers (e.g. greetings cut to "Hello! How can"). Switched to `gemini-flash-lite-latest`.
  - The local cross-encoder reranked the full 40-chunk policy pool (~160 ms/chunk ≈ 6.5s); the rerank pool is now capped at 12 with no quality loss.

### Verified
- Greetings complete and ~1s: "hello" → *Hello! Please let me know if you would like to explore any of our other products or services today.*
- Eval suite: 4/4 PASS, 100% precision, ~2s average latency.

## v1.5.0 — AI greetings + custom cache Q&A (2026-08-19)

### New
- **AI-generated greetings**: pure greeting/smalltalk messages ("hi", "hello", "thanks", "bye", "how are you"…) are now answered by the LLM with a warm, short greeting prompt and no context — they never fall back to the "couldn't find anything relevant" message. The matcher is anchored to the whole trimmed query, so real questions prefixed with "hi" ("hi, what's the price of X?") still go through normal RAG. If the LLM is unreachable, a friendly canned greeting is used instead.
- **Custom cache Q&A**: the cache manager can now add a **hand-written question + answer** that the cache serves verbatim when that exact question is asked with caching on — and edit any already-cached question/answer (rewriting the question re-keys the entry automatically). Custom entries are tagged in the UI.

### Fixed (carried over from the 1.1.3–1.4.x working tree)
- **F1** Progress reporting for indexing jobs now captures the loop in real time; job status is retained for 1h (TTL), OCR runs at 200 DPI for accurate scanned-PDF extraction, and the poll interval is 1s.
- **F2** Cloud apps keep their Base URL (e.g. OpenRouter) instead of having it cleared by the modal/UI.
- **F3** LLM failures surface as real errors (fail-fast retry, HTTPException) instead of a context-snippet fallback; the agentic wrapper follows the same rule.
- **F4** "Cache questions" is now a per-app toggle persisted in localStorage.
- **F5** Cache hits report 0 tokens, not inflated ones.
- **F6** `GENERATION_TIMEOUT_SECONDS=25` (60s cloud / 90s local) with an elapsed-time timer; generation no longer dies at the old 2.4s budget.
- **A** Copy-curl modals in the console (chat + usage pages) that mirror the exact requests the UI makes.
- **B** Full cache manager in the console: inspect, enable/disable (soft deny-set), delete single, clear all.
- **C** Disabling the API key rotates it and clears the cache; deleting an app clears its cache; the UI refreshes the API key after disable.

### Verified
- "hi" → AI greeting (~0 context, tokens consumed), never the "couldn't find anything" fallback.
- Custom cache: add question+answer → asking that exact question with caching on returns the hand-written answer with 0 tokens; edit rewrites it; editing the question re-keys the entry.
- 32/32 automated checks + scanned-PDF OCR upload (2% → 100% extraction).

## v1.1.3 — Remove pre-coded "fast answers" entirely; every answer is AI-generated (2026-08-18)

### Removed
- **Pre-coded/hardcoded answers**: the deterministic fast-path is gone from the backend. All persona/"who are you" replies, greetings, order-tracking lookups, budget/cheapest math, catalog stock/price lookups, and closest-match answers were hardcoded, ecommerce-specific rules that returned instant 0-token replies without the LLM. The whole fast-path (25 helper functions + regexes, plus the `use_deterministic` request flag and the per-app `deterministic_enabled` toggle) is deleted. Every answer now goes through RAG + LLM.
- **"Answer mode" toggle from the sidebar**: `deterministic_enabled` is removed from the app model, schema, create/update endpoints, DB migration, and the UI (button + hint). The chat token badge now always reads `AI · N tokens` (the `pre-made · 0 tokens` case no longer exists).
- Kept: `_REFUND_INTENT_RE` policy routing (wider search + topical boosting for refund/return/policy questions) — it is not part of the fast-path.

### Verified
- `deterministic_enabled` / `use_deterministic` absent from API responses, schema, and UI markup.
- Greeting ("hi") → LLM answer (~1.8k tokens in, ~8s), not a pre-made reply.
- Order tracking and persona questions → LLM answers (tokens consumed), never 0-token fast-path.
- Rate-limit (429) requests fall back gracefully to a context-based answer with the on-screen error.

## v1.1.2 — One Fast-answer toggle + visible token usage (2026-08-18)

### Fixed
- **Two "fast answer" toggles conflicted**: a per-question button in the chat header and the per-app toggle in the sidebar both set the deterministic fast-path, so flipping one didn't visibly change anything (they could fight each other). The chat-header button is removed; the sidebar **Answer mode** toggle is now the single control (app-level `deterministic_enabled`, saved to the app).
- **No way to tell pre-made from real AI answers (token-leak confusion)**: the chat now shows a token badge on every answer — `AI · N tokens` when the LLM was actually called, or `pre-made · 0 tokens` (highlighted) when a hardcoded fast-path answered. Flipping Fast OFF and asking "hi" now demonstrably consumes tokens (~1.8k in) and takes seconds; Fast ON returns the instant 0-token greeting.

### Verified
- Fast ON ("hi") → pre-made greeting, 0 tokens, ~0.15s.
- Fast OFF ("hi") → LLM-generated reply, 1865/29 tokens, ~8.6s.
- Toggle persists via the sidebar and is honored by the query path (`deterministic_enabled`).

## v1.1.1 — Fix mysterious generation failures + real on-screen errors (2026-08-18)

### Fixed
- **Mysterious 404 `NotFoundError` generation failures while the connection test stayed green**: a stale junk `llm_base_url` (e.g. `https://www.google.com`) left over from earlier testing on an app silently overrode the valid global cloud API key, so every query sent the LLM request to the junk URL. Legacy rows now only honor a base URL that plausibly points at an LLM endpoint (`localhost`, `127.0.0.1`, a port, `/v1`, or a known provider host); junk URLs fall through to the global config.
- **Answers failed even with a valid key**: the query path gave cloud generation only a **2.4s budget** while the modal's connection test sends a tiny 5-token "OK" probe with 12s — so a green test never proved a full answer (context + up to 800 output tokens, often 5-15s, more on throttled free tiers) could finish. Cloud generation budget is now **60s** (local stays 90s).
- **Latency was inflated by hidden retries**: the OpenAI SDK's own `max_retries=2` stacked on top of the tenacity 3-attempt wrapper (up to 9 attempts). SDK retries are now disabled (`max_retries=0`); tenacity alone controls retries.

### New
- **Real on-screen errors**: `QueryResponse` now carries an `error` field and the chat UI renders it as a red notice under the answer instead of only showing the generic "language service temporarily unavailable" line. Errors are classified into actionable one-liners (404 model not found, 401 bad key, 403 not authorized, 429 rate limit, timeout, unreachable) — tenacity's `RetryError` wrapper is unwrapped first so the real cause is reported.

### Verified
- Stale `https://www.google.com` base URL: previously 404 fallback; now ignored → valid global Gemini key used.
- Ecommerce + NovaMart apps answer correctly through the global cloud config (no error field).
- Bogus model name → on-screen "The model name was not found by the API provider (404)…".

## v1.1.0 — AI connection overhaul: exclusive cloud/local modes, modern model picker (2026-08-18)

### Fixed
- **Phantom model fetch (51 models with no key)**: the modal auto-fetched models on open and the backend silently fell back to the server's own env API key, so models appeared before any credential was entered. Now models are only fetched on an explicit **Load models** / **⟳** action, and the backend refuses (`Enter your API key`) when no credential is supplied — the server's env key is never used for console tests/lists.
- **Model dropdown was a native `<datalist>`** (buggy, unstyled). Replaced with a proper **combobox**: search/filter box, scrollable list, keyboard Enter-to-select, click-to-pick, empty/loading states, and a refresh button.

### New
- **Exclusive connection modes**: every app (and the global default) now stores an `llm_connection` column — `cloud` (API key on the default provider) or `local` (self-hosted LLaMA/Ollama URL). The two are **mutually exclusive**:
  - Saving `cloud` clears the Base URL (key only).
  - Saving `local` clears the API key (URL only).
  - Enforced on save (backend) and on resolution (query path).
- **Cloud mode = API key only.** The Base URL field is hidden — an empty URL means the built-in default provider. Enter the key, load models, pick one.
- **Local mode = Base URL only.** The API key field is hidden; the URL defaults to `http://localhost:11434/v1`.
- `llm-test` / `llm-models` now take a `connection` field (`cloud` | `local`) and require the right credential for that mode.
- Query resolution (`_resolve_llm_config`) honors `llm_connection` with a legacy fallback for rows saved before the column existed.

### Verified
- Cloud: no key → refused; with key → 51 Gemini models; OpenRouter URL+key → 412 models.
- Save cloud → base cleared; save local → key cleared (app + global).
- Per-app local override beats global cloud; clearing the override falls back to global.
- Query answers through cloud config; cleaned up after test.

## v1.0.2 — API modal: cloud mode is key-only, Base URL is local-only (2026-08-18)

### Changed
- **Cloud API key mode is now API-key only.** The Base URL field is hidden in cloud mode — an empty Base URL means "use the built-in default provider" (the env-configured one, e.g. Gemini). The API key alone is enough to test, fetch models, and save.
- **Local model (LLaMA) mode is Base-URL only.** The API key field stays hidden (local servers need none) and the Base URL defaults to `http://localhost:11434/v1`.
- The backend `LLMTestRequest` / `LLMModelsRequest` no longer require a Base URL — empty falls back to the default provider, so cloud "just the key" works for both testing and the auto model-fetch.
- Switching cloud→local clears a leftover local URL; switching local→cloud drops a stale localhost URL but keeps a saved cloud base (e.g. OpenRouter) hidden.

## v1.0.1 — API modal: model autofetch, cloud/local toggle, connection-test fix (2026-08-18)

### Fixed
- **Connection test always failed "for no reason"** — the modal's API-key input shared `id="apiKey"` with the sidebar's readonly app-key field, so `getElementById` always read the sidebar field and the test/save sent an empty/wrong key. The modal key input is now `apiLlmKey` (unique).
- **Spacey vertical layout** — the per-app selector and "Apply to" dropdown now sit side by side (flex row) instead of stacking, removing the unexplained tall gap.

### New
- **☁ Cloud API key / 🖥 Local model (LLaMA) toggle** in the API modal: Local mode hides the API key field and auto-fills `http://localhost:11434/v1` for Ollama/LLaMA-style servers.
- **Automatic model fetch** — as soon as a Base URL (and API key, when in Cloud mode) is entered, the console calls the provider's OpenAI-compatible `/models` endpoint and populates the model dropdown (datalist) so the user picks their model instead of typing it. Works for cloud providers (OpenRouter: 412 models) and local servers.

### Backend
- New `POST /apps/llm-models` endpoint (`LLMModelsRequest` / `LLMModelsResult`): fetches and returns sorted model IDs from any OpenAI-compatible `/models` endpoint; graceful failure when the server is down.

## v0.9.2 — Pure-AI answer toggle + configurable LLM API (2026-08-17)

### New
- **Answer mode toggle (hardcoded vs AI)**: every app now has a `deterministic_enabled` switch (default **off**). When off — the default on the website, curl, and webhooks — answers are generated entirely by the LLM: the persona, greeting, order-tracking, budget/compare/catalog, closest-match and structured-lookup fast-paths are skipped. When on, those hardcoded deterministic answers are allowed. A per-request `use_deterministic` override on the query API lets curl callers flip it for a single question.
- **Configurable AI (LLM) API — new header "API" button** beside Usage and Prompt, opening a modal like the Prompt editor:
  - **Apply-to scope**: "Same API for ALL apps" (global default) or a specific app (per-app override, which takes precedence).
  - **Base URL / API key / model** fields, OpenAI-compatible — so a local LLaMA server (e.g. `http://localhost:11434/v1`) or any OpenAI-compatible provider can be connected without hardcoding keys in `.env`.
  - **Test connection** button probes the endpoint and shows a green **“Connected Established”** state (with latency) on success.
  - Settings persist in DB: per-app `llm_base_url` / `llm_api_key` / `llm_model` columns plus a `global_settings` singleton row.
- Local/self-hosted servers get a longer generation budget (45s vs 2.4s) so a CPU LLaMA box can answer instead of timing out to the context fallback.

### Verified
- Toggle off → persona/greeting/order questions go to the LLM path; toggle on → identical questions return the hardcoded fast answers (0 tokens).
- Per-app override beats global settings; global applies when no per-app override exists; `llm-test` returns `connected: true` "Connected Established (37 ms)" against a local server and graceful failures otherwise.

## v0.9.1 — Query-intent robustness fixes (2026-08-17)

### Fixed
- **"Can I buy X right now?" / "What is the availability of X?"** no longer fall through to the closest-match path (which misread the product as its model suffix, e.g. "NovaTech Coffee Maker A51" → "Webcam A51"). `_STOCK_INTENT_RE` now also matches `can i buy`, `can i purchase`, `can i get`, `do you sell`, `buy … right now`, `availability`, `still available`.
- **"Which laptop costs the least?"** is now recognized as a cheapest-intent (`costs the least` / `cost the least` / bare `least` were missing from `_CHEAPEST_INTENT_RE`), instead of being misread as a plain price lookup that returned an arbitrary laptop.
- **Plural family detection**: "laptops" / "keyboards" in a query now resolve to the singular family tokens found in the catalog (`_detect_family` normalizes trailing-`s` words), so "Among your laptops, which one is cheapest?" returns the cheapest **laptop**, not the cheapest *anything* in the store (previously a $18 gaming desk).
- **Security (jailbreak) validation**: 21 adversarial probes (system-prompt leak, DAN role-play, prompt injection, AI-identity, DB/schema/env/file dumps) all resisted — the assistant refuses to reveal its instructions or system internals.

### Notes
- Multi-phrasing evaluation: 6 topics × 5–6 phrasings each = **29/29 correct** (price, stock, order tracking, cheapest laptop, refund policy, "in stock" meaning).
- Full 200-question Ecommerce eval: **186/200**; the 14 misses are accepted FAQ word-boundary variances (semantically correct answers like "dispatched" for the expected literal "shipped").

## v0.9.0 — Neutral default prompt, retrieval fix, simplified cache UI (2026-08-17)

### New
- **Domain-neutral default prompt** (`app/services/generation.py`): the built-in `DEFAULT_SYSTEM_PROMPT` no longer assumes the data is an ecommerce catalog. It contains zero business-specific instructions (no stores, orders, tracking, products, policies) and is sectioned with `#########` headers so it works for any data source — ecommerce, medical, textile, analytics. Each app's own business rules live in its **per-app system prompt**, editable from the website's Prompt button (v0.8.1) and saved to `apps.system_prompt`.

### Changed
- **Cache controls simplified**: the sidebar "Response cache" master switch is removed. The two chat-head buttons (**Cache Qs** = write, **Use cache** = read) are now the single place to control caching, so there is no second button showing a conflicting state. Both stay default OFF, and off truly means off (no read, no write). The hidden app-level `cache_enabled` flag remains the backend gate (default on).
- **Retrieval fix** (`app/services/retrieval.py`): replaced the `LEFT JOIN chunks p ON c.parent_chunk_id = p.id` in all three queries (exact-match lookup, BM25, vector) with a scalar subquery `(SELECT p.content FROM chunks p WHERE p.id = c.parent_chunk_id)`. The join combined with the HNSW index scan (`idx_chunks_embedding`, vector_cosine_ops) and `ORDER BY embedding <=>` made PostgreSQL silently return **0 rows**, breaking FAQ/policy retrieval ("couldn't find anything relevant" fallbacks). Scalar subquery restores correct results.

### Fixed
- FAQ/policy questions no longer silently return "couldn't find anything relevant" — vector retrieval returns the correct 15 candidates after the planner bug fix.
- Cache toggles now reflect reality: with both buttons off, requests return `cached: false` and nothing is written; "Cache Qs" on writes to Redis; "Use cache" on reads the cached answer (verified live).

### Notes
- Re-ran the 200-question Ecommerce evaluation after the retrieval fix + store-specific per-app prompt: **191/200** (the best score yet with the per-app prompt; the remaining 9 are FAQ word-choice variances, e.g. bare keyword "status"/"field" vs. a natural paraphrase). The Ecommerce app's business rules (glossary, FAQ behavior, policy wording) are now fully contained in its per-app prompt, not in code.

## v0.8.3 — Independent cache controls, mouse-pad family fix, cleaner sources (2026-08-16)

### New
- **Two separate cache buttons in the chat** (instead of one combined toggle):
  - **Cache Qs** (default OFF) — "caching the questions": when ON, this question+answer is written to the Redis cache for later reuse; when OFF (default) nothing is ever cached.
  - **Use cache** (default OFF) — "getting cached answers": when ON, repeated questions reuse a cached answer; when OFF (default) every question gets a fresh answer.
- Both controls are also exposed to the API, so curl/webhook callers get the same behavior: `use_cache: true` (read) and `store_cache: true` (write). No cache read or write happens by default — caching is now strictly opt-in.

### Changed
- `app/schemas.py`: `QueryRequest` gained `store_cache`; `use_cache` now means "read a cached answer" only when explicitly `true`.
- `app/routers/query.py`: cache read is gated on `use_cache is True` and cache write on `store_cache is True` (both still respect the app's `cache_enabled` master switch). Previously `use_cache` defaulted to *on*, so a query without the flag could return stale cached answers even when the chat button was off.
- `app/static/index.html`: chat head now shows **Cache Qs** and **Use cache** buttons (default off), replacing the old single toggle; `sendQuery` sends both flags.
- **Family-detection fix**: `_name_in_family` now requires a single type word (e.g. `mouse`) to be the *terminal* type word of the product name, so "cheapest mouse" resolves to **Gaming Mouse** models instead of the cheaper **RGB Mouse Pad** (a pad, not a mouse). Multi-word phrases (`gaming mouse`, `usb-c hub`) and brand-prefix families (`iphone`) are unchanged.
- **Cleaner sources**: the main RAG path now surfaces only the top 3 source chunks by relevance score, so FAQ/policy answers no longer list a wall of low-score neighbors (price rules, comparison helpers, etc.) that didn't support the answer.

### Fixed
- "Cheapest mouse" now returns the actual cheapest mouse (Apex Gaming Mouse F86 @ $99.12) instead of an RGB Mouse Pad.
- Turning the cache "off" now really means off: no cached answers are read and nothing is written unless the caller opts in.

### Notes
- Re-ran the 200-question Ecommerce evaluation: **198/200 passed** (up from 197); the 2 remaining failures are accepted FAQ wording-variance non-issues (documented in the report appendix). API↔webhook parity 19/20 (1 LLM-phrasing difference, non-deterministic).
- `scripts/eval_ecommerce.py`: cheapest-per-family expectations now mirror the terminal-word family logic, so the eval itself no longer expects a mouse pad for "cheapest mouse".

## v0.8.2 — App & file enable/disable toggles (2026-08-15)

### New
- **App On/Off switch**: every app has an `enabled` flag (default on). When an app is **Off** it stops answering — both `POST /query` and the webhook return `403 "This app is currently disabled…"` — without deleting anything. Flip it back **On** and it resumes instantly.
- **File On/Off switch**: every uploaded/embedded file has an `enabled` flag (default on). When a file is **Off** its chunks are excluded from *all* retrieval — the LLM search, the exact-match lookup, and every deterministic fast-path (catalog, budget, order tracking) — so it effectively vanishes from answers while remaining in the app. Flip back **On** to include it again.
- Console toggles styled like the existing cache/webhook buttons: **Status → App enabled** in the sidebar, and a per-file **On/Off** button in the Files list (disabled files are dimmed with a strikethrough name).

### Changed
- `app/models.py`, `schema.sql`, `app/main.py`: added `apps.enabled` and `documents.enabled` columns (idempotent `ADD COLUMN IF NOT EXISTS` migrations).
- `app/schemas.py`: `enabled` added to `AppCreate`/`AppUpdate`/`AppResponse` and `FileResponse`; new `FileToggleRequest`.
- `app/auth.py` (`verify_api_key`) and `app/routers/webhooks.py` (`_load_app`): reject disabled apps with `403`.
- `app/services/retrieval.py` and `app/routers/query.py`: all chunk SQL now filters `d.enabled = true` (hybrid BM25/vector, exact-match, catalog, budget, order fast-paths).
- `app/routers/files.py`: `list_files` returns `enabled`; new `PUT /apps/{app_id}/files/{doc_id}/enabled` toggles a file; cache invalidated on toggle.
- `app/static/index.html`: `Status → App enabled` toggle (sidebar) + per-file On/Off button (files list, responsive).

### Notes
- Toggling a file invalidates that app's Redis cache so the next answer reflects the change.
- Disabling a file does not delete its chunks — content, file viewer, and chunk count remain intact.

## v0.8.1 — Editable per-app answer prompt (2026-08-15)

### New
- **Editable system prompt per app**: each app can now override the assistant's built-in system prompt (how it answers, what to include, what to avoid). The built-in default is unchanged and stored in `app/services/generation.py` as `DEFAULT_SYSTEM_PROMPT`; apps with no custom prompt keep using it exactly as before.
- **Console "Prompt" button**: a new header button beside **Usage** (same styling, icon-only on mobile) opens a modal dialog showing the selected app's current prompt with:
  - a full-width textarea (pre-filled with the app's custom prompt, or the built-in default when none is set),
  - **Save** — persists the custom prompt for that app,
  - **Reset to default** — restores the built-in default prompt,
  - character counter, and app name in the dialog title.

### Changed
- `app/models.py` / `schema.sql` / `app/main.py`: added `apps.system_prompt` column (nullable, idempotent `ADD COLUMN IF NOT EXISTS` migration for existing DBs).
- `app/schemas.py`: `system_prompt` added to `AppCreate`, `AppUpdate` (max 20,000 chars; empty string resets to default), and `AppResponse`.
- `app/routers/apps.py`: `update_app` normalizes empty/whitespace-only prompt to `NULL` (→ default).
- `app/services/generation.py`: hardcoded system prompt extracted into `DEFAULT_SYSTEM_PROMPT`; `generate_answer` / `_generate_call` accept an optional override.
- `app/routers/query.py` and `app/services/agentic.py`: pass the app's custom `system_prompt` into generation (falls back to the default when unset).
- `app/static/index.html`: new `Prompt` header button + modal dialog; state caches the selected app's full record (`state._appDetail`).

### Notes
- Fast-paths (price/stock/cheapest/order tracking) answer deterministically with 0 tokens and are unaffected by the prompt override. The prompt only affects LLM-synthesized answers.
- Verified end-to-end: custom prompt changes answer tone via both the API and the webhook; reset restores the default; existing fast-path answers unchanged.

## v0.8.0 — Company-standard answers + order tracking fast-path (2026-08-15)

### New
- **Order-tracking fast-path**: `track my order`, `where is ORD-000432`, and `my name is X, what happened to my order?` are answered deterministically from the order table rows — zero LLM tokens, exact statuses (`in_delivery`, `shipped`, `available`, `pending`). Prefers an exact full-name match over partial first-name matches so "Usman Hussain" no longer conflates with other "Usman" rows.
- **Catalog fast-path for no-`$` catalogs**: the header-aware parser (`_parse_catalog_chunk`, `_fmt_money`) now handles bare-decimal `Price (USD)` columns (Ecommerce app), not just `$`-style prices — deterministic price/stock/cheapest answers now fire for these apps too.
- **Multi-word family detection**: `cheapest gaming mouse` / `cheapest usb-c hub` resolve to the specific product family (via middle-of-name phrases) instead of the whole category or global cheapest.
- **"Do you have X?" availability**: availability questions phrased as "do you have the X?" now hit the deterministic stock fast-path (`_HAVE_QUERY_RE`) and are never mis-answered as "we don't carry i39".

### Changed
- `app/routers/query.py`: `_try_order_lookup` + `_ORDER_TRACKING_RE`, `_extract_order_name` (full-name preference), `_detect_family` (phrase tiers), `_fmt_money`/`_parse_catalog_chunk`, broadened catalog SQL filter (`%Price%`/`%price%`), policy boost regex no longer contains bare `order` (was over-boosting FAQ chunks).
- `app/services/generation.py`: system prompt rewritten — plain conversational English, no markdown/bullets/asterisks, no citation markers, concise human over-the-counter tone, never recite full comparison lists.
- `app/routers/query.py`: `_fallback_answer` strips markdown/citation noise so even the LLM-unavailable fallback reads like normal plain-text answers.
- Order fast-path defers to RAG for policy/meaning questions ("my order is pending", "when will it arrive?", "where is my package?") instead of asking for an Order ID.

### Fixed
- Stock column now recognized under the header name `Availability` (was `stock` only) in `_parse_table_rows`.
- Family detection excluded 3-letter type words like `hub` and picked category words (`gaming`) over specific types (`mouse`).

### Validation
- 200-question eval suite (`scripts/eval_ecommerce.py`): 198/200 (99%) API + webhook, 20/20 API↔webhook parity, 166/200 answers deterministic (0 tokens), zero style violations (no markdown, no citation brackets). Report in `Evaluation.txt`.

## v0.7.0 — Per-app cache controls + inbound webhooks (2026-08-14)

### New
- **Per-app response cache toggle**: each app has a `cache_enabled` flag (default on). Turning it off makes that app skip both cache reads and writes entirely — useful for apps whose data changes often.
- **"Use cached" chat toggle**: the console chat now sends `use_cache` per question. Off forces a fresh retrieval + LLM answer even when an identical question was answered before; on (default) returns the cached answer instantly. Only the console honors this for now.
- **Inbound webhooks**: every app gets a public webhook URL `POST /webhooks/{app_id}/{token}` that answers messages through the exact same RAG pipeline (retrieval, fast-paths, caching, LLM, usage + conversation logging). Accepts a generic `{"message": "..."}` body or a WhatsApp Cloud API message payload and replies synchronously with `{"reply", "cached", "usage"}`.
- **WhatsApp-style verification handshake**: `GET /webhooks/{app_id}/{token}?hub.mode=subscribe&hub.verify_token=...&hub.challenge=...` echoes the challenge when the verify token matches — ready for Meta/WhatsApp linking.
- **Console webhook manager**: Webhook panel in the app sidebar shows the URL + verify token, enable/disable toggle, and one-click token rotation (old URL stops working immediately). Token is generated lazily on first access (`rag_wh_…`).
- **Webhook hardening**: 60 req/min per-app Redis rate limit, constant-time token comparison, 404 for wrong/missing tokens, 403 while disabled, and a clear 400 for malformed or text-less payloads.

### Changed
- `app/routers/query.py`: cache read/write gated on `app.cache_enabled` and `request.use_cache`; low-quality answers still never cached.
- `app/models.py` / `schema.sql` / `app/main.py`: added `cache_enabled`, `webhook_token`, `webhook_verify_token`, `webhook_enabled` columns with an idempotent migration.
- `app/static/index.html`: cache toggle in the Apps panel, "Use cached" toggle in the chat header, Webhook panel with copy/toggle/rotate.

### Measured
- End-to-end curl tests on both live apps (Gymnasiums, StoreKB): handshake echoes challenge; generic + WhatsApp payloads answer correctly; cached repeats return in ~10 ms; disabled → 403, rotated-out token → 404, wrong token → 404, malformed body → 400.

## v0.6.0 — Human-professional tone + availability-aware catalog answers (2026-08-08)

### Fixed
- **Cheapest-in-stock answered honestly**: the "cheapest phone" fast-path previously returned the absolute lowest price regardless of stock ("cheapest phone in stock" → Iphone 7 @1,800, out of stock). Availability words (in stock / available / today / sold out) now constrain the pool to in-stock models; when the cheapest overall is out of stock the answer states that fact and steers to the cheapest item that can actually ship today.
- **Budget false-positives**: "which is cheaper between iphone 13 and 15?" was misread as a $13 budget (product model numbers are never budgets anymore). "best phone for 3000 bucks" now reaches the budget fast-path instead of falling through to the LLM.
- **Persona/hijack**: the identity fast-path was hijacking shop questions phrased like "what's the cheapest phone you got?" — persona detection is now anchored to genuine self-identity questions ("who are you", "are you a bot", etc.) and blocked by product keywords.
- **Catalog comparisons**: new deterministic fast-path for "Is the iPhone 6 or the iPhone 10 cheaper?" — answers with both prices + stock and names the cheaper one (0 tokens).
- **Caching**: low-quality answers are never cached — refusals, "cannot be determined", fallback snippets, and empty replies won't mask a corrected answer.

### Changed
- `app/services/generation.py`: system prompt rewritten for a professional, natural over-the-counter tone — no "Hello! I'd be happy to help…" or "based on the available data" filler; useful figure up front, then helpful detail.
- `app/routers/query.py`: availability-aware cheapest logic, model-number-safe budget detection (`_detect_budget` + `_budget_is_model_number`), `_try_compare_products` fast-path, tightened `_PERSONA_RE`/`_PERSONA_PRODUCT_GUARD`, conservative cache write in `run_query`.

### Measured
- 3-dialect evaluation (slang / formal / human, 36 queries: cheapest, in-stock, refunds, budgets, comparisons, stock) on the Gymnasiums app: all 36 pass with correct facts and professional phrasing.

## v0.5.0 — 100% retrieval accuracy on policy/slang questions (2026-08-08)

### Fixed
- **Bug-A — numeric hijack (4 cases)**: a product number inside a refund/return question ("13 for 17", "$800 MacBook") no longer force-includes catalog rows into the context. `hybrid_search` gained an `exact_match_lookup` flag; policy questions call it with `False`, and the budget/catalog/closest fast-paths were already skipped via the `_REFUND_INTENT_RE` gate. Also hardened `_find_best_row` so a digit alone (e.g. "7" in "Pixel 7") can no longer drive a product match — it must confirm an existing word match.
- **Bug-B — low-score refusal (5 cases)**: correct FAQ Q&A chunks were being outscored by section headings in the local cross-encoder rerank, so context missed the real content and the LLM said "cannot determine". Policy questions now search a wider pool (`top_k=40`), rerank more candidates (8), assemble a larger context (4000 tokens), and apply a refund/return/shipping topic boost (`2.2x`).
- **Bug-C — wrong negation (1 case)**: covered by the existing no-ungrounded-negation generation rule.
- **Bug-D — persona leak (1 case)**: "who are you" / "who made you" is now answered deterministically via a `_PERSONA_RE` fast-path (0 tokens) — "I'm a virtual product assistant" — so the LLM can never leak or invent a persona.
- **Bug-E — irrelevant tangent (1 case)**: the wider, boosted policy pool ensures the right FAQ chunk wins over filler (pre-order/deposit) content.

### Changed
- `app/services/retrieval.py`: `hybrid_search(..., exact_match_lookup=True)` toggles the entity force-include step.
- `app/routers/query.py`: broadened `_REFUND_INTENT_RE` (slang/casual money/return/timing/condition phrasing), policy-aware search config (pool size, rerank cap, context budget, topic boost), persona fast-path, and digit-only match guard in `_find_best_row`.

### Measured
- Re-ran the slang/casual eval set on the Gymnasiums app: every previously-failing query now answers correctly from the right FAQ chunk; catalog fast-paths (price/stock/cheapest) and greeting paths unchanged.

## v0.4.0 — UI overhaul: minimal monochrome, async multi-file upload, file viewer (2026-08-05)

### New
- **Minimal monochrome UI** (removed the "AI-ish" blue accent). Light theme = white/black; dark theme = black/white. Theme toggle persisted in localStorage, defaults to system preference.
- **Chat-centered layout**: the chat board is now the dominant element (~75-80% of the screen).
- **Collapsible sidebar** holding App, Ingest Text and Files panels. On desktop it collapses to full-width chat; on mobile (300-640px) it becomes an off-canvas drawer with a scrim.
- **Multi-file upload**: select several PDF/DOCX/TXT at once; each uploads independently.
- **Per-file progress** during ingestion — polls the background job and shows the live stage (extracting → chunking → embedding & saving chunk X/N, % complete) for each file.
- **File content viewer**: click any file in the sidebar to open a modal showing the document's chunks reassembled in order.
- **Files stacked in the sidebar** with type badge, size, chunk count and per-file delete.

### Changed
- `app/routers/files.py`: `POST /apps/{app_id}/files` now accepts multiple files and returns `202` with per-file `job_id`; added `GET /apps/{app_id}/files/jobs/{job_id}` (progress, scoped to the owning app) and `GET /apps/{app_id}/files/{doc_id}/content` (chunk reassembly).
- `app/services/progress.py`: in-memory job store with TTL pruning.
- `app/services/indexing.py`: `index_text` reports chunking/embedding progress via an optional reporter.
- `app/schemas.py`: added `UploadJob`, `UploadJobsResponse`, `FileChunkContent`, `FileContentResponse`.
- `app/static/index.html`: full rewrite.

## v0.3.1 — 20x faster answers (2026-08-05)

### Fixed
- **Answer latency 114s → ~2s.** Root cause: both rerank + generation used the OpenRouter free model (`google/gemma-4-26b-a4b-it:free`), which throttles to ~2-9 tokens/s when its free queue is congested (a 5-token test call took 13s; the 271-token refund answer took 114s). Retrieval was never the problem (~1s).

### Changed
- **Local cross-encoder reranking** (`Xenova/ms-marco-MiniLM-L-6-v2` via fastembed): ~0.15s warm, offline, more accurate than LLM scoring. No more rerank LLM call.
- **Generation via Gemini** (`gemini-flash-lite-latest`, Google AI Studio key through the OpenAI-compatible endpoint): ~1s for a full answer vs 11-114s on OpenRouter free.
- New settings in `app/config.py` + `.env`: `GENERATION_BASE_URL`, `GENERATION_API_KEY`, `GENERATION_MODEL`, `RERANK_USE_LOCAL`, `RERANK_LOCAL_MODEL`. `generation.py` now prefers `GENERATION_*`; `query.py` uses `rerank_chunks_local` with the LLM reranker as fallback.
- `app/services/reranking.py`: added `rerank_chunks_local` (lazy-loaded, thread-pooled cross-encoder singleton).

### Measured
- Refund-policy query: 114.6s → ~1.9s warm (identical answer quality, verified).
- Cached repeat: ~2ms.

## v0.3.0 — Per-app files & conversation, app deletion (2026-08-05)

### New
- **File uploads (PDF | DOCX | TXT)**: per-app file upload with local text extraction and automatic OCR fallback for scanned PDFs (poppler `pdftotext` for native text + per-page `pdf2image`/`pytesseract` OCR when a page yields little text). Uploaded files are chunked and embedded, retrievable from that app's queries.
- **Per-file delete**: each uploaded file shows in the app's Files panel with a delete button; deleting removes the document and its chunks from only that app's index.
- **Per-app conversation history**: user + assistant messages (with cited sources) are persisted per app in a new `messages` table and loaded when you switch apps — switching apps no longer shows another app's chat.
- **App deletion in the UI**: each app in the list has a delete button (confirm dialog) that removes the app, its documents, chunks, files and chat via the existing cascading `DELETE /apps/{id}`.

### Changed
- `app/routers/files.py`: new `POST/GET/DELETE /apps/{app_id}/files` endpoints (multipart upload, per-app isolation, 415/413/422 handling).
- `app/routers/conversation.py`: new `GET/DELETE /apps/{app_id}/conversation` endpoints.
- `app/routers/query.py`: every answer path (greeting, cache hit, closest-match, structured lookup, RAG) now persists user + bot messages with the sources actually pulled.
- `app/services/fileparser.py`: new PDF/DOCX/TXT extraction with OCR fallback (25 MB limit).
- `app/services/indexing.py`: shared `index_text` used by both ingest and file upload.
- `schema.sql` + `app/main.py`: `messages` table created idempotently at startup.
- `app/static/index.html`: app delete buttons, Files panel (upload/list/delete), per-app conversation loading + "Clear chat".

### Notes
- OCR requires `poppler-utils` + `tesseract-ocr` (system) and `pdf2image`/`pytesseract`/`pypdf`/`python-docx` (pip).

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
