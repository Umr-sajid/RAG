"""Pydantic v2 schemas for API requests, responses, and internal data structures."""

from datetime import date, datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class RegexBoostPattern(BaseModel):
    pattern: str = Field(..., description="Regex pattern to match query/content")
    boost: float = Field(default=1.5, description="Boost multiplier for exact/regex match")


# User (SaaS account) Schemas
class UserCreate(BaseModel):
    username: str = Field(
        ..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._@-]*$",
        description="Login name. Letters/digits plus . _ @ -"
    )
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="user", pattern="^(admin|user)$")
    token_limit_total: Optional[int] = Field(
        None, ge=0,
        description="LIFETIME cap on tokens_in+tokens_out across all of this user's apps. NULL/omitted = unlimited."
    )
    rate_limit_per_min: Optional[int] = Field(
        None, ge=1, le=10000,
        description="Requests/minute cap across this user's apps on /query + webhooks. NULL/omitted = server default."
    )


class UserUpdate(BaseModel):
    password: Optional[str] = Field(None, min_length=6, max_length=128, description="Set to reset the password")
    role: Optional[str] = Field(None, pattern="^(admin|user)$")
    token_limit_total: Optional[int] = Field(None, ge=0, description="New lifetime token cap; 0..N sets a limit")
    rate_limit_per_min: Optional[int] = Field(None, ge=1, le=10000)
    enabled: Optional[bool] = Field(None, description="False disables the account: no console login and all owned apps stop answering")


class UserResponse(BaseModel):
    id: UUID
    username: str
    role: str
    enabled: bool
    token_limit_total: Optional[int] = None
    rate_limit_per_min: Optional[int] = None
    created_at: datetime
    apps_count: int = 0
    tokens_used: int = 0

    class Config:
        from_attributes = True


# App Schemas
class AppCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    mode: str = Field(default="simple", pattern="^(simple|agentic)$")
    chunk_size: int = Field(default=400, ge=50, le=2000)
    overlap_pct: float = Field(default=0.15, ge=0.0, le=0.5)
    top_k: int = Field(default=15, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    max_context_tokens: int = Field(default=2500, ge=100, le=10000)
    max_output_tokens: int = Field(default=800, ge=50, le=4000)
    max_agent_tool_calls: int = Field(default=2, ge=0, le=5)
    regex_boost_patterns: List[RegexBoostPattern] = Field(default_factory=list)
    cache_enabled: bool = Field(default=True, description="Master switch: when off, responses are neither read from nor written to the Redis cache")
    cache_store_default: bool = Field(default=False, description="Per-app default for 'Cache Qs': whether responses are saved to the cache by default (request-level store_cache overrides)")
    cache_use_default: bool = Field(default=False, description="Per-app default for 'Use cache': whether cached answers are reused by default (request-level use_cache overrides)")
    history_pairs_default: int = Field(default=10, ge=1, le=1000, description="Per-app default memory depth: how many past question+answer exchanges feed the LLM (request-level history_pairs overrides)")
    system_prompt: Optional[str] = Field(None, description="Custom assistant system prompt. None uses the built-in default.")
    llm_base_url: Optional[str] = Field(None, max_length=500, description="Per-app LLM base URL override (OpenAI-compatible, e.g. a local LLaMA server)")
    llm_api_key: Optional[str] = Field(None, max_length=255, description="Per-app LLM API key override")
    llm_model: Optional[str] = Field(None, max_length=200, description="Per-app LLM model name override")
    llm_connection: Optional[str] = Field(None, pattern="^(cloud|local)$", description="'cloud' = API key on the default provider; 'local' = self-hosted base URL. Mutually exclusive.")
    llm_preset_id: Optional[UUID] = Field(None, description="Saved LLM API preset driving this app (wins over the per-app llm_* fields). Null = no preset.")
    enabled: bool = Field(default=True, description="When off, the app answers no queries/webhooks (fast 403)")


class AppUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    mode: Optional[str] = Field(None, pattern="^(simple|agentic)$")
    chunk_size: Optional[int] = Field(None, ge=50, le=2000)
    overlap_pct: Optional[float] = Field(None, ge=0.0, le=0.5)
    top_k: Optional[int] = Field(None, ge=1, le=100)
    rerank_top_k: Optional[int] = Field(None, ge=1, le=20)
    max_context_tokens: Optional[int] = Field(None, ge=100, le=10000)
    max_output_tokens: Optional[float] = Field(None, ge=50, le=4000)
    max_agent_tool_calls: Optional[int] = Field(None, ge=0, le=5)
    regex_boost_patterns: Optional[List[RegexBoostPattern]] = None
    cache_enabled: Optional[bool] = None
    cache_store_default: Optional[bool] = Field(None, description="Per-app default for 'Cache Qs' (server-side; request-level store_cache overrides)")
    cache_use_default: Optional[bool] = Field(None, description="Per-app default for 'Use cache' (server-side; request-level use_cache overrides)")
    history_pairs_default: Optional[int] = Field(None, ge=1, le=1000, description="Per-app default memory depth (server-side; request-level history_pairs overrides)")
    system_prompt: Optional[str] = Field(None, max_length=20000, description="Custom assistant system prompt; empty string resets to the built-in default")
    llm_base_url: Optional[str] = Field(None, max_length=500, description="Per-app LLM base URL override; empty string clears the override")
    llm_api_key: Optional[str] = Field(None, max_length=255, description="Per-app LLM API key override; empty string clears the override")
    llm_model: Optional[str] = Field(None, max_length=200, description="Per-app LLM model override; empty string clears the override")
    llm_connection: Optional[str] = Field(None, pattern="^(cloud|local)$", description="'cloud' or 'local' connection mode")
    llm_preset_id: Optional[UUID] = Field(None, description="Assign a saved preset (clears the per-app llm_* fields); null unassigns")
    embedding_mode: Optional[str] = Field(None, pattern="^(local|same|preset)$", description="How embeddings are produced: 'local' = built-in free model; 'same' = reuse this app's AI key with an embedding model; 'preset' = a saved embedding connection")
    embedding_preset_id: Optional[UUID] = Field(None, description="Saved embedding connection for this app when mode is 'preset'; null unassigns")
    embedding_model: Optional[str] = Field(None, max_length=200, description="Embedding model name override (used in 'same'/'preset' modes)")
    enabled: Optional[bool] = Field(None, description="Set False to disable the app (no answers), True to re-enable")


class AppResponse(BaseModel):
    id: UUID
    name: str
    mode: str
    chunk_size: int
    overlap_pct: float
    top_k: int
    rerank_top_k: int
    max_context_tokens: int
    max_output_tokens: int
    max_agent_tool_calls: int
    regex_boost_patterns: List[Dict[str, Any]]
    cache_enabled: bool
    cache_store_default: bool
    cache_use_default: bool
    history_pairs_default: int
    system_prompt: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_model: Optional[str] = None
    llm_connection: Optional[str] = None
    llm_preset_id: Optional[UUID] = None
    embedding_mode: str = "local"
    embedding_preset_id: Optional[UUID] = None
    embedding_model: Optional[str] = None
    embedding_reindex_needed: bool = False
    enabled: bool = True
    api_key: str
    owner_id: Optional[UUID] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class AppCreateResponse(AppResponse):
    """App response that also (re)displays the API key."""


# Saved LLM API presets ("ecom", ...) assignable to many apps at once
class LlmPresetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    llm_connection: str = Field(..., pattern="^(cloud|local)$")
    llm_base_url: Optional[str] = Field(None, max_length=500)
    llm_api_key: Optional[str] = Field(None, max_length=255)
    llm_model: Optional[str] = Field(None, max_length=200)


class LlmPresetUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    llm_connection: Optional[str] = Field(None, pattern="^(cloud|local)$")
    llm_base_url: Optional[str] = Field(None, max_length=500)
    llm_api_key: Optional[str] = Field(None, max_length=255)
    llm_model: Optional[str] = Field(None, max_length=200)


class LlmPresetResponse(BaseModel):
    id: UUID
    name: str
    llm_connection: str
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    has_api_key: bool = False
    owner_id: Optional[UUID] = None
    app_count: int = 0
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class LlmPresetAssign(BaseModel):
    app_ids: List[UUID] = Field(..., min_length=1, max_length=100, description="Apps to drive with this preset (replaces their current preset/custom LLM config)")


# Global LLM settings ("same API for all apps")
class GlobalLLMSettings(BaseModel):
    llm_base_url: Optional[str] = Field(None, max_length=500, description="Global LLM base URL (OpenAI-compatible, e.g. a local LLaMA server)")
    llm_api_key: Optional[str] = Field(None, max_length=255, description="Global LLM API key")
    llm_model: Optional[str] = Field(None, max_length=200, description="Global LLM model name")
    llm_connection: Optional[str] = Field(None, pattern="^(cloud|local)$", description="'cloud' or 'local' connection mode")


class GlobalLLMUpdate(BaseModel):
    llm_base_url: Optional[str] = Field(None, max_length=500, description="Global LLM base URL; empty string clears")
    llm_api_key: Optional[str] = Field(None, max_length=255, description="Global LLM API key; empty string clears")
    llm_model: Optional[str] = Field(None, max_length=200, description="Global LLM model; empty string clears")
    llm_connection: Optional[str] = Field(None, pattern="^(cloud|local)$", description="'cloud' or 'local' connection mode")


class LLMTestRequest(BaseModel):
    connection: str = Field(default="cloud", pattern="^(cloud|local)$", description="cloud (API key) or local (self-hosted URL)")
    base_url: str = Field(default="", max_length=500, description="OpenAI-compatible base URL; for cloud mode empty uses the default provider")
    api_key: str = Field(default="", max_length=255, description="API key; required for cloud mode, empty for local")
    model: str = Field(default="", max_length=200)


class LLMTestResult(BaseModel):
    connected: bool
    message: str
    latency_ms: Optional[int] = None


class LLMModelsRequest(BaseModel):
    connection: str = Field(default="cloud", pattern="^(cloud|local)$", description="cloud (API key) or local (self-hosted URL)")
    base_url: str = Field(default="", max_length=500, description="OpenAI-compatible base URL; for cloud mode empty uses the default provider")
    api_key: str = Field(default="", max_length=255, description="API key; required for cloud mode, empty for local")


class LLMModelsResult(BaseModel):
    ok: bool
    message: str
    models: List[str] = Field(default_factory=list)


# Embedding (BYOK) Schemas — saved named connections + per-app mode.
class EmbeddingPresetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    base_url: Optional[str] = Field(None, max_length=500, description="Provider OpenAI-compatible base URL; empty uses the default provider")
    api_key: str = Field(..., min_length=1, max_length=255)
    model: str = Field(..., min_length=1, max_length=200)


class EmbeddingPresetUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    base_url: Optional[str] = Field(None, max_length=500)
    api_key: Optional[str] = Field(None, max_length=255, description="Omitted/empty keeps the stored key")
    model: Optional[str] = Field(None, min_length=1, max_length=200)


class EmbeddingPresetResponse(BaseModel):
    id: UUID
    name: str
    base_url: Optional[str] = None
    model: Optional[str] = None
    dimension: Optional[int] = None
    batch_size: int = 32
    pace_seconds: float = 1.5
    has_api_key: bool = False
    key_last4: Optional[str] = None
    owner_id: Optional[UUID] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class EmbeddingModelsRequest(BaseModel):
    base_url: str = Field(default="", max_length=500, description="OpenAI-compatible base URL; empty uses the default provider")
    api_key: str = Field(default="", max_length=255)


class EmbeddingModelsResult(BaseModel):
    ok: bool
    message: str
    models: List[str] = Field(default_factory=list)


class EmbeddingTestRequest(BaseModel):
    base_url: str = Field(default="", max_length=500)
    api_key: str = Field(default="", max_length=255)
    model: str = Field(..., min_length=1, max_length=200)


class EmbeddingTestResult(BaseModel):
    ok: bool
    message: str
    latency_ms: Optional[int] = None
    dimension: Optional[int] = None


# Ingestion Schemas
class IngestRequest(BaseModel):
    source_uri: Optional[str] = Field(None, description="URI or path identifier for the source")
    text: Optional[str] = Field(None, description="Raw text content to ingest")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Custom metadata")

    @model_validator(mode="after")
    def validate_content_presence(self):
        if not self.text and not self.source_uri:
            raise ValueError("Either 'text' or 'source_uri' must be provided.")
        return self


class IngestResponse(BaseModel):
    document_id: UUID
    chunks_created: int
    skipped: bool = False
    message: str


# Query Schemas
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=50)
    mode: Optional[str] = Field(None, pattern="^(simple|agentic)$")
    use_cache: Optional[bool] = Field(
        default=None,
        description="Read cached answers for this request. True returns a cached answer "
        "when one exists. False/None always generates a fresh answer. Also gated by the "
        "app's cache_enabled master switch.",
    )
    store_cache: Optional[bool] = Field(
        default=None,
        description="Write this question+answer to the cache. True stores it for later "
        "reuse (only strong answers are ever cached). False/None does not write. Also "
        "gated by the app's cache_enabled master switch.",
    )
    session_id: Optional[str] = Field(
        default=None,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:\+\-]{1,128}$",
        description="Conversation thread ID (a client-generated UUID per chat). "
        "Conversation memory is isolated per session_id — requests without one are "
        "answered statelessly and never read another person's history.",
    )
    history_pairs: Optional[int] = Field(
        default=None,
        ge=1,
        le=1000,
        description="How many recent question+answer exchanges to feed the LLM as "
        "conversation memory (applies when session_id is present). Defaults to 10 "
        "when omitted. Max 1000.",
    )


class SourceChunk(BaseModel):
    chunk_id: UUID
    content: str
    score: float
    document_source: Optional[str] = None


class UsageInfo(BaseModel):
    tokens_in: int
    tokens_out: int
    latency_ms: int
    chunks_used: int


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    usage: UsageInfo
    cached: bool = False
    tool_calls: Optional[List[str]] = None
    error: Optional[str] = None


# Internal Chunk Score Schema
class ChunkScore(BaseModel):
    chunk_id: UUID
    content: str
    score: float
    token_count: int
    document_id: UUID
    source_uri: Optional[str] = None
    parent_chunk_id: Optional[UUID] = None
    parent_content: Optional[str] = None


# Stats / Monitoring Schemas
class DailyStat(BaseModel):
    date: date
    total_queries: int
    avg_latency_ms: float
    total_tokens_in: int
    total_tokens_out: int
    cache_hit_rate: float


class StatsResponse(BaseModel):
    app_id: UUID
    daily_stats: List[DailyStat]


# Dashboard / Usage Analytics Schemas
class DashboardOverview(BaseModel):
    requests: int
    tokens_in: int
    tokens_out: int
    total_tokens: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    avg_latency_ms: float
    avg_input_tokens: float
    avg_output_tokens: float
    zero_token_requests: int


class AppTokenUsage(BaseModel):
    app_id: Optional[str] = None
    app_name: str
    requests: int
    tokens_in: int
    tokens_out: int
    total_tokens: int
    avg_latency_ms: float
    cache_hits: int
    cache_hit_rate: float


class TimeSeriesPoint(BaseModel):
    bucket: datetime
    granularity: str
    requests: int
    tokens_in: int
    tokens_out: int
    total_tokens: int
    cache_hits: int


class TokenUsagePoint(BaseModel):
    created_at: datetime
    app_id: Optional[str] = None
    app_name: str
    query: str
    mode: str
    tokens_in: int
    tokens_out: int
    total_tokens: int
    latency_ms: int
    cache_hit: bool


# Files Schemas (per-app uploaded documents)
class FileResponse(BaseModel):
    id: UUID
    filename: str
    file_type: str
    size_bytes: Optional[int] = None
    chunks: int = 0
    source_uri: Optional[str] = None
    enabled: bool = True
    created_at: datetime

    class Config:
        from_attributes = True


class FileToggleRequest(BaseModel):
    enabled: bool = Field(..., description="True to include this file's chunks in answers, False to exclude them")


# Anti-clustered upload job status for the multi-file UI
class UploadJob(BaseModel):
    job_id: UUID
    filename: str
    status: str  # queued | extracting | indexing | done | error
    stage: str
    message: str
    current: int = 0
    total: int = 0
    progress: int = 0
    chunks_created: Optional[int] = None
    document_id: Optional[UUID] = None
    skipped: bool = False


class UploadJobsResponse(BaseModel):
    jobs: List[UploadJob]


# Resumable chunked upload sessions (pause/resume across refresh + net loss).
# The client slices the file (default 2 MiB chunks), PUTs each chunk, then
# POSTs complete. Sessions live on server disk so they survive restarts; the
# client finds its session again by re-selecting the same file
# (filename + size + mtime match) or via the stored upload_id.
class ResumableInitRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=512)
    size_bytes: int = Field(..., ge=1, description="Total file size in bytes")
    last_modified: Optional[int] = Field(None, description="JS File.lastModified (ms) — part of the resume identity")
    chunk_size: Optional[int] = Field(None, ge=256 * 1024, le=8 * 1024 * 1024, description="Desired chunk size; server clamps to 2 MiB when omitted")


class ResumableInitResponse(BaseModel):
    upload_id: UUID
    filename: str
    size_bytes: int
    chunk_size: int
    total_chunks: int
    received_chunks: List[int] = Field(default_factory=list)


class ResumableStatusResponse(BaseModel):
    upload_id: UUID
    filename: str
    size_bytes: int
    chunk_size: int
    total_chunks: int
    received_chunks: List[int] = Field(default_factory=list)
    done: bool = False


class ResumableCompleteResponse(BaseModel):
    job_id: UUID
    filename: str


# File content viewer (reassembled from this app's chunks, in order)
class FileChunkContent(BaseModel):
    chunk_index: int
    content: str


class FileContentResponse(BaseModel):
    id: UUID
    filename: str
    file_type: str
    source_uri: Optional[str] = None
    chunks: List[FileChunkContent]


# Conversation Schemas (per-app chat messages)
class MessageResponse(BaseModel):
    id: int
    role: str
    content: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class ConversationResponse(BaseModel):
    app_id: UUID
    messages: List[MessageResponse]


# Webhook Schemas (per-app inbound receiver)
class WebhookConfigResponse(BaseModel):
    app_id: UUID
    enabled: bool
    url: str
    token: str
    verify_token: Optional[str] = None


class WebhookUpdate(BaseModel):
    enabled: Optional[bool] = None
    regenerate: Optional[bool] = False


class WebhookMessage(BaseModel):
    message: str = Field(..., min_length=1, description="Inbound message text to answer")


class WebhookReply(BaseModel):
    reply: str
    cached: bool = False
    usage: UsageInfo


# Lead capture / Data Saving schemas (per-app visitor data collection)
LEAD_FIELD_TYPES = ("text", "phone", "email", "product", "appointment_time", "date", "choice", "note")


class LeadFieldCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="Field label the bot asks for (e.g. Phone, Product)")
    field_type: str = Field("text", pattern="^(text|phone|email|product|appointment_time|date|choice|note)$")
    required: bool = Field(default=True)
    position: int = Field(default=0, ge=0, le=100)
    form_entry_id: Optional[str] = Field(None, max_length=50, description="Google Form question ID (entry.<digits>) this field maps to")


class LeadFieldUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    field_type: Optional[str] = Field(None, pattern="^(text|phone|email|product|appointment_time|date|choice|note)$")
    required: Optional[bool] = None
    position: Optional[int] = Field(None, ge=0, le=100)
    form_entry_id: Optional[str] = Field(None, max_length=50)


class LeadFieldResponse(BaseModel):
    id: UUID
    app_id: UUID
    name: str
    field_type: str
    required: bool
    position: int
    form_entry_id: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class LeadCaptureConfigResponse(BaseModel):
    app_id: UUID
    enabled: bool
    sheet_url: Optional[str] = None
    form_url: Optional[str] = None
    fields: List[LeadFieldResponse] = Field(default_factory=list)


class LeadCaptureUpdate(BaseModel):
    enabled: Optional[bool] = Field(None, description="Master toggle: ON = bot asks for data + writes rows; OFF = everything stops, address box greys out")
    sheet_url: Optional[str] = Field(None, max_length=1000, description="Pasted Google Sheet link (connection check / header preview); empty clears")
    form_url: Optional[str] = Field(None, max_length=1000, description="Pasted linked-Google-Form responder link (row writes); empty clears")


class LeadTemplateApply(BaseModel):
    niche: str = Field(..., description="Niche template to apply (replaces existing fields): ecommerce, appointment, real_estate, gym, restaurant, generic")


class LeadResponse(BaseModel):
    id: UUID
    app_id: UUID
    session_id: Optional[str] = None
    status: str
    data: Dict[str, Any] = Field(default_factory=dict)
    sheet_row_synced: bool
    submit_count: int = 0
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class LeadTestRequest(BaseModel):
    send_test_row: bool = Field(default=False, description="When true, appends one TEST row to the active sheet so the company sees it land")


class LeadConnectionResult(BaseModel):
    sheet_ok: bool = False
    test_row_sent: bool = False
    message: str = ""


# Sheet-driven mapping schemas (columns come from the sheet's top row via
# the authenticated client; each column is assigned one AI-output slot).
class LeadMappingItem(BaseModel):
    header: str = Field(..., min_length=1, max_length=100, description="Exact sheet column header this row maps")
    slot: str = Field(..., pattern="^(name|phone|email|order_id|generic_id|product|service|appointment_time|date|quantity|note)$", description="AI output the bot collects for this column")
    required: bool = Field(default=True)
    form_entry_id: Optional[str] = Field(None, max_length=50, description="Legacy (Form-bridge era); ignored by direct writes")


class LeadMappingUpdate(BaseModel):
    sheet_url: Optional[str] = Field(None, max_length=1000)
    form_url: Optional[str] = Field(None, max_length=1000)
    mappings: List[LeadMappingItem] = Field(default_factory=list, description="One item per mapped column; unlisted columns are ignored")


# Google Sheets direct-write schemas (service-account key + saved sheets)
class GoogleKeySave(BaseModel):
    key_json: str = Field(..., min_length=10, max_length=30000, description="Full service-account JSON key file contents")


class GoogleKeyStatus(BaseModel):
    configured: bool = False
    client_email: Optional[str] = None
    project_id: Optional[str] = None


class SheetConnectionCreate(BaseModel):
    label: Optional[str] = Field(None, max_length=100, description="Display name (defaults to the sheet title)")
    spreadsheet_url: str = Field(..., max_length=1000, description="Pasted Google Sheet link")


class SheetConnectionUpdate(BaseModel):
    label: Optional[str] = Field(None, max_length=100)
    tab_name: Optional[str] = Field(None, max_length=255, description="Tab receiving rows")


class SheetConnectionResponse(BaseModel):
    id: UUID
    app_id: UUID
    label: str
    spreadsheet_id: str
    spreadsheet_url: Optional[str] = None
    spreadsheet_title: Optional[str] = None
    tab_name: Optional[str] = None
    active: bool = False
    mapped: int = 0

    class Config:
        from_attributes = True


class MappedColumn(BaseModel):
    header: str
    slot: str = "ignore"
    required: bool = True


class ConnColumnsResult(BaseModel):
    columns: List[MappedColumn] = Field(default_factory=list, description="Sheet headers in order, overlaid with the saved mapping")
    tabs: List[str] = Field(default_factory=list)
    active_tab: Optional[str] = None
    error: str = ""


class ConnMappingUpdate(BaseModel):
    mappings: List[LeadMappingItem] = Field(default_factory=list, description="One item per mapped column; unlisted columns are ignored")
