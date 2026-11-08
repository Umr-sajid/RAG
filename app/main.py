"""Main FastAPI Application Entrypoint."""

from contextlib import asynccontextmanager
import logging
import re
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from sqlalchemy import select, text

from app.config import get_settings
from app.database import async_session_factory, close_redis, engine, get_redis
from app.models import User
from app.routers import apps, auth, cache, conversation, dashboard, embedding_presets, files, ingest, leadcapture, llm_presets, query, stats, user_llm_settings, users, webhooks
from app.routers.files import MAX_FILES_PER_UPLOAD
from app.security import (
    ensure_env_admin_synced,
    env_admin_pairs,
    require_console_user,
    verify_password,
)
from app.services.fileparser import MAX_FILE_BYTES

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag_service")

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown lifespan events."""
    logger.info("Initializing RAG Microservice Gateway...")
    try:
        # Verify DB connection
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("PostgreSQL Database connection pool initialized successfully.")
    except Exception as e:
        logger.warning("PostgreSQL connection check failed during startup: %s", e)

    try:
        # Ensure per-app conversation table exists (idempotent; safe for existing DBs)
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS messages (
                    id         BIGSERIAL PRIMARY KEY,
                    app_id     UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
                    role       VARCHAR(10) NOT NULL,
                    content    TEXT NOT NULL,
                    sources    JSONB DEFAULT '[]'::jsonb,
                    meta       JSONB DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "ALTER TABLE messages ADD COLUMN IF NOT EXISTS session_id VARCHAR(128)"
            ))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_messages_app_created ON messages(app_id, id)"
            ))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(app_id, session_id, id)"
            ))
        logger.info("messages table ready.")
    except Exception as e:
        logger.warning("Could not ensure messages table: %s", e)

    try:
        # Ensure cache_enabled column on apps (idempotent for existing DBs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS cache_enabled BOOLEAN DEFAULT true"
            ))
        logger.info("apps.cache_enabled column ready.")
    except Exception as e:
        logger.warning("Could not ensure apps.cache_enabled column: %s", e)

    try:
        # Trigram index for family/typo substring lookups (idempotent).
        async with engine.begin() as conn:
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_chunks_content_trgm ON chunks USING GIN (content gin_trgm_ops)"
            ))
        logger.info("chunks content trigram index ready.")
    except Exception as e:
        logger.warning("Could not ensure chunks trigram index: %s", e)

    try:
        # Ensure per-app default chat behavior columns (idempotent for existing
        # DBs): Cache Qs (store), Use cache (read), memory depth (history pairs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS cache_store_default BOOLEAN DEFAULT false"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS cache_use_default BOOLEAN DEFAULT false"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS history_pairs_default INTEGER DEFAULT 10"
            ))
        logger.info("apps per-app default chat behavior columns ready.")
    except Exception as e:
        logger.warning("Could not ensure apps default chat behavior columns: %s", e)

    try:
        # Ensure per-app webhook columns (idempotent for existing DBs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS webhook_token VARCHAR(255)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS webhook_verify_token VARCHAR(255)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS webhook_enabled BOOLEAN DEFAULT false"
            ))
        logger.info("apps webhook columns ready.")
    except Exception as e:
        logger.warning("Could not ensure apps webhook columns: %s", e)

    try:
        # Ensure per-app custom system prompt column (idempotent for existing DBs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS system_prompt TEXT"
            ))
        logger.info("apps.system_prompt column ready.")
    except Exception as e:
        logger.warning("Could not ensure apps.system_prompt column: %s", e)

    try:
        # Ensure per-app LLM connection override columns (idempotent for existing DBs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS llm_base_url VARCHAR(500)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS llm_api_key VARCHAR(255)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS llm_model VARCHAR(200)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS llm_connection VARCHAR(10)"
            ))
        logger.info("apps llm override columns ready.")
    except Exception as e:
        logger.warning("Could not ensure apps llm override columns: %s", e)

    try:
        # Ensure global settings table + singleton row ("same API for all apps").
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS global_settings (
                    id          BOOLEAN PRIMARY KEY DEFAULT true,
                    llm_base_url VARCHAR(500),
                    llm_api_key VARCHAR(255),
                    llm_model   VARCHAR(200),
                    llm_connection VARCHAR(10),
                    updated_at  TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "INSERT INTO global_settings (id) VALUES (true) ON CONFLICT (id) DO NOTHING"
            ))
            await conn.execute(text(
                "ALTER TABLE global_settings ADD COLUMN IF NOT EXISTS llm_connection VARCHAR(10)"
            ))
        logger.info("global_settings table ready.")
    except Exception as e:
        logger.warning("Could not ensure global_settings table: %s", e)

    try:
        # Saved LLM API presets + per-app preset assignment (idempotent).
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS llm_presets (
                    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    name         VARCHAR(100) NOT NULL,
                    llm_connection VARCHAR(10) NOT NULL,
                    llm_base_url VARCHAR(500),
                    llm_api_key  VARCHAR(255),
                    llm_model    VARCHAR(200),
                    owner_id     UUID REFERENCES users(id) ON DELETE CASCADE,
                    created_at   TIMESTAMPTZ DEFAULT now(),
                    updated_at   TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS llm_preset_id UUID REFERENCES llm_presets(id) ON DELETE SET NULL"
            ))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_apps_preset_id ON apps(llm_preset_id)"
            ))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_presets_owner_id ON llm_presets(owner_id)"
            ))
        logger.info("llm_presets table + apps.llm_preset_id ready.")
    except Exception as e:
        logger.warning("Could not ensure llm presets schema: %s", e)

    try:
        # Per-user default AI connection ("Same AI for ALL MY apps") + the
        # multi-tenant BYOK rule: every user brings their own key.
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS user_llm_settings (
                    user_id     UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                    llm_base_url VARCHAR(500),
                    llm_api_key VARCHAR(255),
                    llm_model   VARCHAR(200),
                    llm_connection VARCHAR(10),
                    updated_at  TIMESTAMPTZ DEFAULT now()
                )
            """))
        logger.info("user_llm_settings table ready.")
    except Exception as e:
        logger.warning("Could not ensure user_llm_settings table: %s", e)

    try:
        # Ensure per-app enabled toggle (idempotent for existing DBs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS enabled BOOLEAN DEFAULT true"
            ))
        logger.info("apps.enabled column ready.")
    except Exception as e:
        logger.warning("Could not ensure apps.enabled column: %s", e)

    try:
        # Ensure per-file enabled toggle (idempotent for existing DBs).
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE documents ADD COLUMN IF NOT EXISTS enabled BOOLEAN DEFAULT true"
            ))
        logger.info("documents.enabled column ready.")
    except Exception as e:
        logger.warning("Could not ensure documents.enabled column: %s", e)

    try:
        # SaaS multi-user accounts: users table + app ownership (idempotent).
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS users (
                    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    username           VARCHAR(64) UNIQUE NOT NULL,
                    password_hash      VARCHAR(255) NOT NULL,
                    role               VARCHAR(10) NOT NULL DEFAULT 'user',
                    enabled            BOOLEAN DEFAULT true,
                    token_limit_total  BIGINT,
                    rate_limit_per_min INTEGER,
                    created_at         TIMESTAMPTZ DEFAULT now(),
                    updated_at         TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS owner_id UUID REFERENCES users(id) ON DELETE CASCADE"
            ))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_apps_owner_id ON apps(owner_id)"
            ))
        logger.info("users table + apps.owner_id ready.")
    except Exception as e:
        logger.warning("Could not ensure users/ownership schema: %s", e)

    try:
        # Data Saving / lead capture: per-app toggle + URLs, field specs and
        # collected leads (idempotent for existing DBs). Additive only — no
        # existing table or column is altered.
        async with engine.begin() as conn:
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS lead_capture_enabled BOOLEAN DEFAULT false"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS lead_sheet_url VARCHAR(1000)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS lead_form_url VARCHAR(1000)"
            ))
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS lead_fields (
                    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    app_id         UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
                    name           VARCHAR(100) NOT NULL,
                    field_type     VARCHAR(30) DEFAULT 'text' NOT NULL,
                    required       BOOLEAN DEFAULT true,
                    position       INT DEFAULT 0,
                    form_entry_id  VARCHAR(50),
                    created_at     TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS leads (
                    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    app_id           UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
                    session_id       VARCHAR(128),
                    status           VARCHAR(20) DEFAULT 'partial',
                    data             JSONB DEFAULT '{}'::jsonb,
                    sheet_row_synced BOOLEAN DEFAULT false,
                    created_at       TIMESTAMPTZ DEFAULT now(),
                    updated_at       TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_lead_fields_app_position ON lead_fields(app_id, position)"
            ))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_leads_app_session ON leads(app_id, session_id)"
            ))
            await conn.execute(text(
                "ALTER TABLE leads ADD COLUMN IF NOT EXISTS pending_slot VARCHAR(100)"
            ))
            await conn.execute(text(
                "ALTER TABLE leads ADD COLUMN IF NOT EXISTS submit_count INT DEFAULT 0"
            ))
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS sheet_connections (
                    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    app_id           UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
                    label            VARCHAR(100) DEFAULT 'Sheet' NOT NULL,
                    spreadsheet_id   VARCHAR(100) NOT NULL,
                    spreadsheet_url  VARCHAR(1000),
                    spreadsheet_title VARCHAR(255),
                    tab_name         VARCHAR(255),
                    created_at       TIMESTAMPTZ DEFAULT now(),
                    updated_at       TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_sheet_conns_app ON sheet_connections(app_id)"
            ))
            await conn.execute(text(
                "ALTER TABLE lead_fields ADD COLUMN IF NOT EXISTS sheet_connection_id UUID REFERENCES sheet_connections(id) ON DELETE CASCADE"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS google_sa_key TEXT"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS lead_connection_id UUID REFERENCES sheet_connections(id) ON DELETE SET NULL"
            ))
        logger.info("lead capture tables + apps lead columns ready.")
    except Exception as e:
        logger.warning("Could not ensure lead capture schema: %s", e)

    try:
        # Embedding (BYOK) presets + per-app embedding mode columns
        # (idempotent for existing DBs). Additive only.
        async with engine.begin() as conn:
            await conn.execute(text("""
                CREATE TABLE IF NOT EXISTS embedding_presets (
                    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    name           VARCHAR(100) NOT NULL,
                    base_url       VARCHAR(500),
                    api_key        VARCHAR(255),
                    model          VARCHAR(200),
                    dimension      INT,
                    batch_size     INT DEFAULT 32,
                    pace_seconds   DOUBLE PRECISION DEFAULT 1.5,
                    owner_id       UUID REFERENCES users(id) ON DELETE CASCADE,
                    created_at     TIMESTAMPTZ DEFAULT now(),
                    updated_at     TIMESTAMPTZ DEFAULT now()
                )
            """))
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_embedding_presets_owner ON embedding_presets(owner_id)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_mode VARCHAR(20) DEFAULT 'local'"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_preset_id UUID REFERENCES embedding_presets(id) ON DELETE SET NULL"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(200)"
            ))
            await conn.execute(text(
                "ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_reindex_needed BOOLEAN DEFAULT false"
            ))
        logger.info("embedding presets + apps embedding columns ready.")
    except Exception as e:
        logger.warning("Could not ensure embedding schema: %s", e)

    try:
        # Seed admin account(s) from .env — ONLY when the username does not
        # exist yet, so passwords changed from the console survive restarts.
        # Recovery: add a NEW pair via ADMIN2_USERNAME/ADMIN2_PASSWORD in .env,
        # restart, sign in as that admin and fix accounts in the Users panel.
        s = get_settings()
        pairs = env_admin_pairs()
        if pairs:
            async with async_session_factory() as db:
                for username, password in pairs:
                    exists = (
                        await db.execute(
                            select(User).where(User.username == username)
                        )
                    ).scalar_one_or_none()
                    if exists:
                        continue
                    seeded = ensure_env_admin_synced(username, password)
                    db.add(seeded)
                    logger.info(
                        "Seeded admin account '%s' from .env (role=admin).", username
                    )
                await db.commit()
        else:
            # No .env pair configured — warn loudly if the DB has no active
            # admin either, so the console can never appear locked out silently.
            async with async_session_factory() as db:
                has_admin = (
                    await db.execute(
                        select(User.id).where(User.role == "admin", User.enabled.is_(True)).limit(1)
                    )
                ).scalar_one_or_none()
                if not has_admin:
                    logger.warning(
                        "No admin account exists and no ADMIN_* credentials are "
                        "configured in .env — set ADMIN_USERNAME/ADMIN_PASSWORD "
                        "and restart to create one."
                    )
    except Exception as e:
        logger.warning("Could not seed bootstrap admin: %s", e)

    try:
        redis = await get_redis()
        await redis.ping()
        logger.info("Redis connection pool initialized successfully.")
    except Exception as e:
        logger.warning("Redis connection check failed during startup: %s", e)

    yield

    logger.info("Shutting down RAG Microservice Gateway...")
    await close_redis()
    await engine.dispose()
    logger.info("Connections gracefully closed.")


app = FastAPI(
    title="Centralized Multi-Tenant RAG Microservice",
    description="Multi-Tenant Hybrid RAG + Agentic RAG Microservice optimized for low-resource ARM deployment.",
    version="1.7.1",
    lifespan=lifespan,
    # Disable auto docs so schemas/endpoints are not publicly enumerable.
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# CORS Middleware setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Multipart bodies are buffered by the framework BEFORE the endpoint runs, so
# without this a doomed 300MB upload would be received in full and only then
# rejected. Answer 413 as soon as Content-Length exceeds the theoretical
# ceiling (max files x max size + multipart overhead) — no body is read.
_UPLOAD_PATH_RE = re.compile(r"^/apps/[^/]+/files/?$")
_UPLOAD_CEILING_BYTES = int(MAX_FILES_PER_UPLOAD * MAX_FILE_BYTES * 1.1) + (4 * 1024 * 1024)


class UploadSizeLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] == "http"
            and scope.get("method") == "POST"
            and _UPLOAD_PATH_RE.match(scope.get("path", ""))
        ):
            content_length = 0
            for key, value in scope.get("headers", []):
                if key == b"content-length":
                    try:
                        content_length = int(value)
                    except ValueError:
                        content_length = 0
                    break
            if content_length > _UPLOAD_CEILING_BYTES:
                response = JSONResponse(
                    {"detail": (
                        "Upload too large: the total request exceeds this server's "
                        f"limit ({MAX_FILES_PER_UPLOAD} files x "
                        f"{get_settings().UPLOAD_MAX_MB} MB). Split the upload."
                    )},
                    status_code=413,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(UploadSizeLimitMiddleware)


@app.get("/api/upload-limits", dependencies=[Depends(require_console_user)])
async def upload_limits():
    """Per-file size cap and per-request file count, so the console can
    pre-reject oversized selections instantly instead of uploading them first."""
    return {
        "max_file_mb": get_settings().UPLOAD_MAX_MB,
        "max_files_per_upload": MAX_FILES_PER_UPLOAD,
        "upload_chunk_bytes": 2 * 1024 * 1024,
    }

# Console auth (login/logout/status) — public so the login page can authenticate.
app.include_router(auth.router)

# Console / management routers - require a valid console session (any active
# account). Per-app ownership scoping happens inside each router: customers
# only reach their own apps; admin-only endpoints gate themselves further.
# Protected from direct, unauthenticated access so no app/file/log data or
# generated API keys can be leaked by hitting these endpoints directly.
app.include_router(apps.router, dependencies=[Depends(require_console_user)])
app.include_router(files.router, dependencies=[Depends(require_console_user)])
app.include_router(conversation.router, dependencies=[Depends(require_console_user)])
app.include_router(stats.router, dependencies=[Depends(require_console_user)])
app.include_router(cache.router, dependencies=[Depends(require_console_user)])
app.include_router(llm_presets.router, dependencies=[Depends(require_console_user)])
# Per-user default AI connection ("Same AI for ALL MY apps") — the BYOK rule.
app.include_router(user_llm_settings.router, dependencies=[Depends(require_console_user)])
# BYOK embedding presets + per-app embedding mode (console-only; own module).
app.include_router(embedding_presets.router, dependencies=[Depends(require_console_user)])
app.include_router(dashboard.router, dependencies=[Depends(require_console_user)])
# Data Saving / lead capture management (console-only; additive, own module).
app.include_router(leadcapture.router, dependencies=[Depends(require_console_user)])

# User-account management — every endpoint demands an admin role internally.
app.include_router(users.router)

# Tenant API - keep per-app X-API-Key auth (no login/session needed).
# External clients query/ingest through these with their app's key. Account
# limits (rate limit / lifetime token quota / disabled kill switch) are
# enforced inside the query path, covering webhooks too.
app.include_router(ingest.router)
app.include_router(query.router)

# Inbound webhooks - public per-app URLs guarded by the token in the path.
app.include_router(webhooks.router)


@app.get("/login", include_in_schema=False)
async def login_page():
    """Standalone, public login page."""
    return FileResponse(_STATIC_DIR / "login.html", media_type="text/html")


@app.get("/ui", include_in_schema=False)
async def ui_page(request: Request):
    """Serve the console SPA shell.

    The shell contains no app/file/data and is not sensitive. Authentication is
    enforced in the browser (login state persisted via token) AND on every
    console/management API endpoint server-side, so nothing gated can be reached
    without a valid session.
    """
    return FileResponse(_STATIC_DIR / "index.html", media_type="text/html")


@app.get("/ui/", include_in_schema=False)
async def ui_page_slash():
    return RedirectResponse("/ui")


@app.get("/", tags=["System"])
async def root():
    """Root endpoint redirecting to the web console."""
    return RedirectResponse("/ui")


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint validating PostgreSQL and Redis connectivity."""
    db_status = "healthy"
    redis_status = "healthy"

    # Check Database
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"

    # Check Redis
    try:
        redis = await get_redis()
        await redis.ping()
    except Exception as e:
        redis_status = f"unhealthy: {str(e)}"

    status_code = 200 if (db_status == "healthy" and redis_status == "healthy") else 503

    return {
        "status": "healthy" if status_code == 200 else "degraded",
        "database": db_status,
        "redis": redis_status,
    }
