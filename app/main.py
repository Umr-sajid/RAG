"""Main FastAPI Application Entrypoint."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from sqlalchemy import text

from app.database import close_redis, engine, get_redis
from app.routers import apps, auth, cache, conversation, dashboard, files, ingest, query, stats, webhooks
from app.security import require_admin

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
    version="1.5.6",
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

# Console auth (login/logout/status) — public so the login page can authenticate.
app.include_router(auth.router)

# Console / management routers - require a valid admin session cookie.
# Protected from direct, unauthenticated access so no app/file/log data or
# generated API keys can be leaked by hitting these endpoints directly.
app.include_router(apps.router, dependencies=[Depends(require_admin)])
app.include_router(files.router, dependencies=[Depends(require_admin)])
app.include_router(conversation.router, dependencies=[Depends(require_admin)])
app.include_router(stats.router, dependencies=[Depends(require_admin)])
app.include_router(cache.router, dependencies=[Depends(require_admin)])
app.include_router(dashboard.router, dependencies=[Depends(require_admin)])

# Tenant API - keep per-app X-API-Key auth (no login/session needed).
# External clients query/ingest through these with their app's key.
app.include_router(ingest.router)
app.include_router(query.router)

# Inbound webhooks - public per-app URLs guarded by the token in the path.
app.include_router(webhooks.router)


@app.get("/login", include_in_schema=False)
async def login_page():
    """Standalone, public login page."""
    return FileResponse(_STATIC_DIR / "login.html", media_type="text/html")


@app.get("/usage", include_in_schema=False)
async def usage_page(request: Request):
    """Token/usage dashboard page (separate from the console shell)."""
    return FileResponse(_STATIC_DIR / "usage.html", media_type="text/html")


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
