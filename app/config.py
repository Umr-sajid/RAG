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
    # Embeddings — provider: "local" (fastembed ONNX, no quota) or "openai" (remote)
    EMBEDDING_PROVIDER: str = "local"
    EMBEDDING_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384

    # Cache
    DEFAULT_CACHE_TTL: int = 3600

    # Logging
    LOG_LEVEL: str = "info"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
