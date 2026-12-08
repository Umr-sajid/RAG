"""Application configuration via environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://rag_user:changeme@postgres:5432/rag_db"

    # Redis
    REDIS_URL: str = "redis://redis:6379/0"

    # LLM / Embeddings (OpenAI-compatible)
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_MODEL: str = "google/gemma-4-26b-a4b-it:free"
    RERANK_MODEL: str = "google/gemma-4-26b-a4b-it:free"

    # Fast answer generation via Gemini (Google AI Studio key, OpenAI-compatible endpoint).
    # Measured: gemini-flash-lite-latest answers in ~1s vs OpenRouter free (2-9 tok/s, up to 114s).
    GENERATION_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    GENERATION_API_KEY: str = ""
    GENERATION_MODEL: str = "gemini-flash-lite-latest"
    RERANK_USE_LOCAL: bool = True
    RERANK_LOCAL_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # Embeddings — provider: "local" (fastembed ONNX, no quota) or "openai" (remote)
    EMBEDDING_PROVIDER: str = "local"
    EMBEDDING_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384

    # Cache
    DEFAULT_CACHE_TTL: int = 3600

    # How long cached answers survive (seconds, env-overridable). Auto-cached
    # Q&A persist for days so "Use cache" keeps working; hand-written entries
    # persist for months. Uploads/toggles/deletes still invalidate an app's
    # cache immediately, so a longer TTL can never serve answers from stale
    # documents. Redis maxmemory + allkeys-lru bounds total memory regardless.
    AUTO_CACHE_TTL_SECONDS: int = 7 * 24 * 3600
    CUSTOM_CACHE_TTL_SECONDS: int = 90 * 24 * 3600
    # Answers cached inside a conversation thread (personal data, follow-ups)
    # expire quickly — they are only useful while the visitor is still chatting.
    SESSION_CACHE_TTL_SECONDS: int = 24 * 3600

    # Uploads: per-file size cap in MB (validation + early-reject ceiling).
    # Raise it if you need bigger documents; extraction/OCR time grows with it.
    UPLOAD_MAX_MB: int = 25

    # Generation wall-clock budget (seconds) for cloud providers. A real RAG
    # answer (full context + up to 800 output tokens) routinely takes 5-15s on
    # free tiers, so 25s fits while never hanging for a minute. Local
    # self-hosted LLM servers use a longer budget (see query.py).
    GENERATION_TIMEOUT_SECONDS: int = 25

    # Logging
    LOG_LEVEL: str = "info"

    # Console login (protects the web UI + management endpoints).
    # Keep these strong and secret; they gate every console/management route.
    ADMIN_USERNAME: str = ""
    ADMIN_PASSWORD: str = ""
    # Second admin (same privileges) — optional. Add more via ADMIN_EXTRA_USERS JSON if needed.
    ADMIN2_USERNAME: str = ""
    ADMIN2_PASSWORD: str = ""
    # Optional comma-separated extra users as "user:pass" or JSON list. Kept for extensibility.
    ADMIN_EXTRA_USERS: str = ""
    # High-entropy secret used to HMAC-sign the login session cookie.
    AUTH_SECRET: str = ""

    # WhatsApp Web QR gateway (local Baileys bridge). Loopback-only.
    WA_GATEWAY_URL: str = "http://127.0.0.1:8010"
    WA_GATEWAY_TOKEN: str = ""
    # Internal base URL the gateway uses to call this app's webhook.
    WA_WEBHOOK_BASE_URL: str = "http://127.0.0.1:8000"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
