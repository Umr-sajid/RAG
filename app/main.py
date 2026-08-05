"""Main FastAPI Application Entrypoint."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.database import close_redis, engine, get_redis
from app.routers import apps, conversation, files, ingest, query, stats

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag_service")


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
                "CREATE INDEX IF NOT EXISTS idx_messages_app_created ON messages(app_id, id)"
            ))
        logger.info("messages table ready.")
    except Exception as e:
        logger.warning("Could not ensure messages table: %s", e)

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
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(apps.router)
app.include_router(ingest.router)
app.include_router(files.router)
app.include_router(conversation.router)
app.include_router(query.router)
app.include_router(stats.router)

# Serve the browser console UI
app.mount("/ui", StaticFiles(directory="app/static", html=True), name="ui")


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
