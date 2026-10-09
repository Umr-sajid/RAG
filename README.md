# RAG — Centralized Multi-Tenant Retrieval-Augmented Generation Microservice

A production-ready, multi-tenant RAG gateway: ingest your own documents once and answer
questions from *your* data through a simple HTTP API — with per-app API keys, semantic
search over pgvector, hybrid reranking, caching, deterministic fast-paths, and a full
web console for managing apps, files, and token usage.

```
┌────────────┐   X-API-Key    ┌─────────────────────────────────────────────┐
│  Your app  │ ──────────────▶│  RAG Microservice Gateway (FastAPI)         │
└────────────┘                │  ┌──────────┐ ┌──────────┐ ┌──────────────┐ │
                /query/…      │  │ Retrieval│ │ Reranking│ │ Generation / │ │
                              │  │ pgvector │ │ (local)  │ │ Budget cache  │ │
                              │  └──────────┘ └──────────┘ └──────────────┘ │
┌───────────────────────┐     │  Console login protects all management APIs │
│ Web Console ( /ui,     │ ───▶│  Postgres · Redis · pgvector               │
│  Usage ( /usage )     │     └─────────────────────────────────────────────┘
└───────────────────────┘
```

---

## Features

- **Multi-tenant by design** — each *App* gets its own UUID, API key, settings, files,
  chunks, and chat history. Apps are fully isolated.
- **Multi-user SaaS accounts** — the platform owner (admin) creates customer
  accounts from the console's **Users** panel. Customers sign in and manage only
  their own apps. Per-account **lifetime token quotas** (the API fails with a
  clear error once an account crosses its cap) and per-account **rate limits**
  are enforced on `/query` and webhooks; disabling an account kills its access
  instantly. See the [changelog](CHANGELOG.md) v1.7.0.
- **Ingest your own data** — upload PDF, DOCX, TXT files (or raw text) → parsed, chunked,
  and embedded automatically with progress tracking.
- **Semantic retrieval** — pgvector similarity search over your chunks, with a local
  cross-encoder **reranker** for precision and **RAG fusion**.
- **Fast, deterministic answers** — budget/catalog fast-paths answer greetings and
  product-recommendation queries in ~40 ms with **zero tokens**; everything else is
  answered via a fast Gemini model and local reranking (~20× faster end-to-end).
- **Caching** — per-query caching with configurable TTL so repeated questions are served
  from cache instantly, saving tokens.
- **Graceful degradation** — if the LLM is rate-limited/down, it returns a context-based
  answer instead of a 500.
- **Optional agentic mode** — an extended reasoning loop that can call tools and combine
  evidence before answering.
- **Admin web console** — login-protected UI to create/manage apps, upload & view files,
  chat against your data, and monitor everything.
- **Token-usage dashboard** (Usage modal in the console) — per-app and overall token spend, cache rate,
  latency, and a per-message token breakdown, with filtering by app and granularity.
- **Modular, tested architecture** — clean separation of concerns (see
  [`architecture.md`](architecture.md)) with async I/O throughout.

---

## Tech stack

| Layer | Choice |
|-------|--------|
| API framework | [FastAPI](https://fastapi.tiangolo.com/) (async) |
| ORM / DB | SQLAlchemy 2 (async) + PostgreSQL with **pgvector** |
| Vector search | pgvector (HNSW) |
| Cache | Redis |
| Embeddings | `fastembed` local ONNX (no quota) or OpenAI-compatible remote |
| Reranking | local `ms-marco-MiniLM` cross-encoder (ONNX) |
| Generation | OpenAI-compatible endpoint (Gemini / OpenRouter / OpenAI) |
| Server | Uvicorn |

---

## Getting started

### Prerequisites

- Python **3.10+**
- Docker + Docker Compose (recommended) **or** a local PostgreSQL (with pgvector)
- PostgreSQL instance with the **pgvector** extension (the Docker image ships with it)
- Redis
- An OpenAI-compatible API key for generation (Gemini's OpenAI-compatible endpoint or
  OpenRouter both work)

### 1. Configure environment

Copy the example env file and fill in your credentials:

```bash
cp .env.example .env
```

Minimum required settings (see [Configuration](#configuration) for all options):

```env
# Generation (answer) endpoint — OpenAI-compatible
GENERATION_API_KEY=your_generation_key
GENERATION_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
GENERATION_MODEL=gemini-flash-lite-latest

# Embeddings  — "local" uses bundled ONNX models (no key needed)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-v1.5
EMBEDDING_DIMENSION=384

# Console login — REQUIRED, used to protect the web UI + management APIs
ADMIN_USERNAME=you@example.com
ADMIN_PASSWORD=change-me
AUTH_SECRET=generate-a-long-random-secret

# Database / Redis (bulk often fine for docker-compose)
DATABASE_URL=postgresql+asyncpg://rag_user:changeme@postgres:5432/rag_db
REDIS_URL=redis://redis:6379/0
```

### 2. Option A — Run with Docker (recommended)

```bash
cp .env.example .env      # edit keys + admin login first
docker compose up --build
```

This starts `api`, `postgres` (with pgvector + `schema.sql` auto-loaded), and `redis`.
The API is then live at `http://localhost:8000`, and the schema is created automatically
on first boot.

### 2. Option B — Run locally (development)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# create the database schema (once)
psql "$DATABASE_URL_DRIVER" -f schema.sql

uvicorn app.main:app --reload
```

Interactive API docs: `http://localhost:8000/docs` (if `openapi_url` is enabled), and the
web console at `http://localhost:8000/ui`.

---

## Configuration

All settings are read from environment variables (or a `.env` file — see
[`app/config.py`](app/config.py)). The most important ones:

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://…` | Async PostgreSQL connection (pgvector required) |
| `REDIS_URL` | `redis://redis:6379/0` | Redis connection |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `LLM_MODEL` | — | Optional general OpenAI-compatible model |
| `GENERATION_API_KEY` / `GENERATION_BASE_URL` / `GENERATION_MODEL` | Gemini | Fast answer-generation endpoint |
| `EMBEDDING_PROVIDER` | `local` | `local` (fastembed, no quota) or `openai` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `bge-small` / 384 | Embedding model and vector size |
| `RERANK_USE_LOCAL` | `true` | Use local cross-encoder reranker |
| `DEFAULT_CACHE_TTL` | `3600` | Query cache TTL (seconds) |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | — | Console login credentials (protect all management APIs) |
| `AUTH_SECRET` | — | Secret used to sign the login session |

> **Security note:** The `ADMIN_*` credentials gate *every* console/management endpoint,
> not just the UI. Keep them strong and secret, and generate a high-entropy `AUTH_SECRET`.

---

## Web Console

- **Login** → `http://localhost:8000/login` (uses `ADMIN_USERNAME` / `ADMIN_PASSWORD`).
- **Console / manager** → `http://localhost:8000/ui`:
  - **Apps** — create, rename, delete apps; each gets a unique API key.
  - **Embed & manage** — upload PDF/DOCX/TXT, monitor ingestion progress, view sources.
  - **Chat** — ask questions against the selected app's data with a source breakdown.
  - **Files** — browse, view, and delete an app's documents.
- **Usage dashboard** → Usage button in the console header (instant modal, no page load):
  - Overview cards (requests, input/output/total tokens, cache rate, latency,
    zero-token requests), a token-usage chart over time, spend-per-app, and a
    per-message token breakdown. Filter by app and time granularity.

---

## API reference

### Authentication

Two auth models are used:

1. **Tenant (client) access** — the header **`X-API-Key: <app_api_key>`**. Get a key from
   the console (per app). Used for everything under `/ingest`, `/query`, `/apps/{id}/…`.
2. **Admin (console) access** — the console login session (HMAC-signed cookie). Used for
   app management and `/dashboard/*` endpoints. These are *gated* by the admin login.

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/login` | public | Console admin login |
| `POST` | `/api/auth/logout` | console | End console session |
| `GET` | `/api/auth/status` | console | Check session status |
| `POST` | `/apps` | console | Create an app (returns its API key) |
| `GET` | `/apps` | console | List all apps |
| `GET` / `PUT` / `DELETE` | `/apps/:id` | console | Get / update / delete an app |
| `POST` | `/ingest/:appId` | `X-API-Key` | Ingest raw text or a source URI |
| `POST` | `/apps/:appId/files` | `X-API-Key` | Upload files (multipart, async job) |
| `GET` | `/apps/:appId/files` | `X-API-Key` | List an app's files |
| `GET` | `/apps/:appId/files/jobs/:job` | `X-API-Key` | Poll ingestion job progress |
| `GET` | `/apps/:appId/files/:docId/content` | `X-API-Key` | View a document's content |
| `DELETE` | `/apps/:appId/files/:docId` | `X-API-Key` | Delete a file + chunks |
| `POST` | `/query/:appId` | `X-API-Key` | **Ask a question** against the app's data |
| `GET` | `/apps/:appId/conversation` | `X-API-Key` | Get conversation history |
| `DELETE` | `/apps/:appId/conversation` | `X-API-Key` | Clear conversation |
| `GET` | `/apps/:appId/stats` | `X-API-Key` | App statistics |
| `GET` | `/dashboard/overview` | console | Token usage totals |
| `GET` | `/dashboard/apps` | console | Per-app token spend |
| `GET` | `/dashboard/series` | console | Token usage over time (`granularity`) |
| `GET` | `/dashboard/messages` | console | Per-message token breakdown |
| `GET` | `/health` | public | Service health check |

### Example: create an app, ingest, and query

```bash
BASE=http://localhost:8000

# 1) Log in as console admin to get a session token
TOKEN=$(curl -s -X POST "$BASE/api/auth/login" -H 'Content-Type: application/json' \
        -d '{"username":"admin@example.com","password":"secret"}' | jq -r .token)

# 2) Create an app -> returns its id + API key
APP=$(curl -s -X POST "$BASE/apps" -H "X-Console-Token: $TOKEN" \
        -H 'Content-Type: application/json' -d '{"name":"gym"}')
APP_ID=$(echo "$APP" | jq -r .id)
API_KEY=$(echo "$APP" | jq -r .api_key)

# 3) Ingest some text
curl -s -X POST "$BASE/ingest/$APP_ID" -H "X-API-Key: $API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"text":"Our gym is open 6am to 11pm and offers a 14-day money-back guarantee."}'

# 4) Ask a question
curl -s -X POST "$BASE/query/$APP_ID" -H "X-API-Key: $API_KEY" \
     -H 'Content-Type: application/json' -d '{"query":"What is the refund policy?"}'
```

> Replace `localhost` and credentials as appropriate. Console endpoints use the
> `X-Console-Token` header (the value returned from `/api/auth/login`).

---

## Project structure

```
app/
  main.py                 # FastAPI app: routes, static pages, startup/shutdown
  config.py               # Settings via env / .env
  database.py             # Postgres (async) + Redis connection pools
  models.py               # SQLAlchemy models (apps, documents, chunks, vectors)
  schemas.py              # Pydantic request/response schemas
  security.py             # Admin session / tenant API-key checks
  routers/                # API route files (apps, ingest, query, files,
                          #   conversation, stats, dashboard, auth)
  services/               # chunking, embedding, indexing, retrieval, reranking,
                          #   generation, caching, agentic, file parsers
  static/                 # Frontend: login.html, index.html, usage.html
schema.sql                # Database schema (also auto-applied via docker)
architecture.md           # Detailed architecture notes
CHANGELOG.md              # Feature history / release notes
tests/                    # Test suite
Dockerfile
docker-compose.yml
```

---

## Testing

```python
# from the repo root, after installing requirements
pytest
```

(Requires a running PostgreSQL/Redis — see the test scaffolding in [`tests/`](tests/).)

---

## Releases & changelog

Releases are tagged and published on GitHub. For a full per-release feature history,
see [`CHANGELOG.md`](CHANGELOG.md) and the [Releases](https://github.com/Umr-sajid/RAG/releases)
page. The project follows a lightweight `vX.Y.Z` scheme, tagging a release for every
milestone.