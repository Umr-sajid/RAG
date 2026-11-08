"""SQLAlchemy 2.0 ORM models matching database schema."""

from datetime import datetime
import uuid
from typing import Any, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BIGINT,
    BOOLEAN,
    FLOAT,
    INTEGER,
    VARCHAR,
    Column,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""
    pass


class User(Base):
    """SaaS account (console login).

    ``role='admin'`` is the platform owner: sees and manages every user and
    every app. ``role='user'`` is a customer account: manages ONLY the apps it
    owns (created while logged in as that user).

    ``token_limit_total`` is a LIFETIME cap on tokens_in + tokens_out summed
    across all of the user's apps (NULL = unlimited). Once usage reaches it,
    every /query and webhook call for that user's apps fails with 429 until an
    admin raises or removes the limit.

    ``rate_limit_per_min`` caps requests per minute across the user's apps
    (NULL = server default).
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    username: Mapped[str] = mapped_column(VARCHAR(64), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(VARCHAR(255), nullable=False)
    role: Mapped[str] = mapped_column(VARCHAR(10), default="user", nullable=False)
    enabled: Mapped[bool] = mapped_column(BOOLEAN, default=True)
    token_limit_total: Mapped[Optional[int]] = mapped_column(BIGINT, nullable=True)
    rate_limit_per_min: Mapped[Optional[int]] = mapped_column(INTEGER, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    apps: Mapped[List["App"]] = relationship("App", back_populates="owner")


class App(Base):
    __tablename__ = "apps"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(VARCHAR(255), unique=True, nullable=False)
    api_key: Mapped[str] = mapped_column(VARCHAR(255), unique=True, nullable=False)
    mode: Mapped[str] = mapped_column(VARCHAR(20), default="simple")
    chunk_size: Mapped[int] = mapped_column(INTEGER, default=400)
    overlap_pct: Mapped[float] = mapped_column(FLOAT, default=0.15)
    top_k: Mapped[int] = mapped_column(INTEGER, default=15)
    rerank_top_k: Mapped[int] = mapped_column(INTEGER, default=5)
    max_context_tokens: Mapped[int] = mapped_column(INTEGER, default=2500)
    max_output_tokens: Mapped[int] = mapped_column(INTEGER, default=800)
    max_agent_tool_calls: Mapped[int] = mapped_column(INTEGER, default=2)
    regex_boost_patterns: Mapped[Any] = mapped_column(JSONB, default=list)
    cache_enabled: Mapped[bool] = mapped_column(BOOLEAN, default=True)
    cache_store_default: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    cache_use_default: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    history_pairs_default: Mapped[int] = mapped_column(INTEGER, default=10)
    webhook_token: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    webhook_verify_token: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    webhook_enabled: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    system_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    llm_base_url: Mapped[Optional[str]] = mapped_column(VARCHAR(500), nullable=True)
    llm_api_key: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    llm_model: Mapped[Optional[str]] = mapped_column(VARCHAR(200), nullable=True)
    llm_connection: Mapped[Optional[str]] = mapped_column(VARCHAR(10), nullable=True, comment="'cloud' (API key) or 'local' (self-hosted URL); mutually exclusive")
    llm_preset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("llm_presets.id", ondelete="SET NULL"),
        nullable=True,
        comment="Saved LLM API preset assigned to this app. Wins over the legacy per-app llm_* fields.",
    )
    enabled: Mapped[bool] = mapped_column(BOOLEAN, default=True)
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        comment="Owning SaaS user. NULL = platform-owned (admin-created / legacy).",
    )
    # --- Lead capture / Data Saving (additive; gated by lead_capture_enabled).
    # When False, the bot never asks for visitor data and nothing is written
    # anywhere. URLs are console-pasted links: lead_form_url is a Google Form
    # (linked to the company's Sheet) used for row writes; lead_sheet_url is
    # the Sheet itself, used for the connection check / header preview.
    lead_capture_enabled: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    lead_sheet_url: Mapped[Optional[str]] = mapped_column(VARCHAR(1000), nullable=True)
    lead_form_url: Mapped[Optional[str]] = mapped_column(VARCHAR(1000), nullable=True)
    # --- Google Sheets direct writes (service-account key, lifetime in DB).
    # Pasted once from the console; only client_email is ever displayed.
    # Same at-rest practice as the per-app LLM keys.
    google_sa_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Active sheet connection receiving rows (NULL = none active → local only).
    lead_connection_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("sheet_connections.id", ondelete="SET NULL"),
        nullable=True,
    )
    # --- Embedding (BYOK) settings. ``embedding_mode`` selects how document
    # and query embeddings are produced for this app: 'local' = built-in
    # BGE-small (default, unchanged behavior), 'same' = reuse this app's AI
    # (LLM) connection credentials but with an embedding model, 'preset' =
    # a saved EmbeddingPreset. ``embedding_reindex_needed`` is set whenever
    # the mode/model changes: existing chunks keep their old vectors until
    # the user runs "Re-embed all documents" (vectors only, chunks and
    # documents are never touched).
    embedding_mode: Mapped[str] = mapped_column(VARCHAR(20), default="local")
    embedding_preset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("embedding_presets.id", ondelete="SET NULL"),
        nullable=True,
    )
    embedding_model: Mapped[Optional[str]] = mapped_column(VARCHAR(200), nullable=True)
    embedding_reindex_needed: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    owner: Mapped[Optional["User"]] = relationship("User", back_populates="apps")

    documents: Mapped[List["Document"]] = relationship(
        "Document", back_populates="app", cascade="all, delete-orphan"
    )
    chunks: Mapped[List["Chunk"]] = relationship(
        "Chunk", back_populates="app", cascade="all, delete-orphan"
    )
    usage_logs: Mapped[List["UsageLog"]] = relationship(
        "UsageLog", back_populates="app"
    )
    messages: Mapped[List["Message"]] = relationship(
        "Message", back_populates="app", cascade="all, delete-orphan"
    )
    lead_fields: Mapped[List["LeadField"]] = relationship(
        "LeadField", back_populates="app", cascade="all, delete-orphan"
    )
    leads: Mapped[List["Lead"]] = relationship(
        "Lead", back_populates="app", cascade="all, delete-orphan"
    )
    sheet_connections: Mapped[List["SheetConnection"]] = relationship(
        "SheetConnection",
        back_populates="app",
        cascade="all, delete-orphan",
        foreign_keys="SheetConnection.app_id",
    )


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False
    )
    source_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str] = mapped_column(VARCHAR(64), nullable=False)
    metadata_: Mapped[Any] = mapped_column("metadata_", JSONB, default=dict)
    enabled: Mapped[bool] = mapped_column(BOOLEAN, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    app: Mapped["App"] = relationship("App", back_populates="documents")
    chunks: Mapped[List["Chunk"]] = relationship(
        "Chunk", back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False
    )
    parent_chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chunks.id", ondelete="SET NULL"), nullable=True
    )
    chunk_index: Mapped[int] = mapped_column(INTEGER, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(INTEGER, nullable=False)
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(384), nullable=True)
    tsv: Mapped[Optional[Any]] = mapped_column(TSVECTOR, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    app: Mapped["App"] = relationship("App", back_populates="chunks")
    document: Mapped["Document"] = relationship("Document", back_populates="chunks")
    parent_chunk: Mapped[Optional["Chunk"]] = relationship(
        "Chunk", remote_side=[id], backref="child_chunks"
    )


class UsageLog(Base):
    __tablename__ = "usage_logs"

    id: Mapped[int] = mapped_column(BIGINT, primary_key=True, autoincrement=True)
    app_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="SET NULL"), nullable=True
    )
    query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mode: Mapped[Optional[str]] = mapped_column(VARCHAR(20), nullable=True)
    tokens_in: Mapped[Optional[int]] = mapped_column(INTEGER, nullable=True)
    tokens_out: Mapped[Optional[int]] = mapped_column(INTEGER, nullable=True)
    latency_ms: Mapped[Optional[int]] = mapped_column(INTEGER, nullable=True)
    cache_hit: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    retrieved_chunk_ids: Mapped[Any] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    app: Mapped[Optional["App"]] = relationship("App", back_populates="usage_logs")


class Message(Base):
    """Per-app conversation message stored in the database.

    Each app has its own conversation; a message records the retrieved sources
    (the actual data pulled for that query) so per-app chat + provenance is kept.

    ``session_id`` isolates conversation memory per end-user/thread (website
    visitor, WhatsApp sender, …). A NULL value marks legacy or stateless
    messages that are never fed into any session's memory.
    """

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BIGINT, primary_key=True, autoincrement=True)
    app_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(VARCHAR(10), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sources: Mapped[Any] = mapped_column(JSONB, default=list)
    meta: Mapped[Any] = mapped_column(JSONB, default=dict)
    session_id: Mapped[Optional[str]] = mapped_column(VARCHAR(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    app: Mapped["App"] = relationship("App", back_populates="messages")


class LlmPreset(Base):
    """Named, reusable LLM API connection (e.g. "ecom").

    One preset can drive many apps: assigning it to app1/app2/app4 means all
    three answer through the same key/model, and editing the preset updates
    every assigned app at once. Owned like apps: admins see all presets,
    customers only their own.
    """

    __tablename__ = "llm_presets"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(VARCHAR(100), nullable=False)
    llm_connection: Mapped[str] = mapped_column(VARCHAR(10), nullable=False, comment="'cloud' (API key) or 'local' (self-hosted URL); mutually exclusive")
    llm_base_url: Mapped[Optional[str]] = mapped_column(VARCHAR(500), nullable=True)
    llm_api_key: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    llm_model: Mapped[Optional[str]] = mapped_column(VARCHAR(200), nullable=True)
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        comment="Owning SaaS user. NULL = platform-owned (legacy).",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class EmbeddingPreset(Base):
    """Named, reusable BYOK embedding connection (e.g. "My OpenAI key").

    Mirrors LlmPreset: one preset can drive many apps, admins see all,
    customers see only their own. Only models whose output dimension is
    384 (or which accept dimension reduction to 384) are allowed — the
    router enforces this with a probe before saving.
    """

    __tablename__ = "embedding_presets"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(VARCHAR(100), nullable=False)
    base_url: Mapped[Optional[str]] = mapped_column(VARCHAR(500), nullable=True)
    api_key: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    model: Mapped[Optional[str]] = mapped_column(VARCHAR(200), nullable=True)
    dimension: Mapped[Optional[int]] = mapped_column(INTEGER, nullable=True)
    batch_size: Mapped[int] = mapped_column(INTEGER, default=32)
    pace_seconds: Mapped[float] = mapped_column(FLOAT, default=1.5)
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        comment="Owning SaaS user. NULL = platform-owned (legacy).",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class GlobalSetting(Base):
    """Singleton row of global LLM configuration used when a specific app does
    not override its own LLM connection (base URL / API key / model).

    ``id`` is always ``true`` so there is exactly one configurable row.
    """

    __tablename__ = "global_settings"
    id: Mapped[bool] = mapped_column(BOOLEAN, primary_key=True, default=True)
    llm_base_url: Mapped[Optional[str]] = mapped_column(VARCHAR(500), nullable=True)
    llm_api_key: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    llm_model: Mapped[Optional[str]] = mapped_column(VARCHAR(200), nullable=True)
    llm_connection: Mapped[Optional[str]] = mapped_column(VARCHAR(10), nullable=True, comment="'cloud' (API key) or 'local' (self-hosted URL); mutually exclusive")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class UserLlmSetting(Base):
    """Per-user default AI connection ("Same AI for ALL MY apps").

    Each console user (customer and admin) brings one BYOK connection that
    answers for every app they own whose preset/custom setting is unset.
    Owner row only: endpoints never expose the key and never cross users —
    an admin cannot read another user's row either.
    """

    __tablename__ = "user_llm_settings"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    llm_base_url: Mapped[Optional[str]] = mapped_column(VARCHAR(500), nullable=True)
    llm_api_key: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    llm_model: Mapped[Optional[str]] = mapped_column(VARCHAR(200), nullable=True)
    llm_connection: Mapped[Optional[str]] = mapped_column(VARCHAR(10), nullable=True, comment="'cloud' or 'local'")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class LeadField(Base):
    """One required/optional data slot a company wants the bot to collect.

    ``name`` is the exact sheet column header, ``field_type`` the AI-output
    slot collected for it (name/phone/email/order_id/…​). ``sheet_connection_id``
    scopes the field to one saved sheet; NULL = legacy app-level field.
    ``form_entry_id`` is legacy (Form-bridge era) and unused by direct writes.
    """
    __tablename__ = "lead_fields"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(VARCHAR(100), nullable=False)
    field_type: Mapped[str] = mapped_column(VARCHAR(30), default="text", nullable=False)
    required: Mapped[bool] = mapped_column(BOOLEAN, default=True)
    position: Mapped[int] = mapped_column(INTEGER, default=0)
    form_entry_id: Mapped[Optional[str]] = mapped_column(VARCHAR(50), nullable=True)
    # Owning sheet connection (NULL = legacy app-level field, used only when
    # the app has no active connection).
    sheet_connection_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("sheet_connections.id", ondelete="CASCADE"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    app: Mapped["App"] = relationship("App", back_populates="lead_fields")


class SheetConnection(Base):
    """One saved Google Sheet target for an app (bill book / order book / …).

    Auth comes from the app's lifetime service-account key; each connection
    only stores WHICH spreadsheet + tab to write. The app's
    ``lead_connection_id`` marks the active one receiving rows. Saved until
    deleted — add another anytime, delete anytime.
    """

    __tablename__ = "sheet_connections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(VARCHAR(100), nullable=False, default="Sheet")
    spreadsheet_id: Mapped[str] = mapped_column(VARCHAR(100), nullable=False)
    spreadsheet_url: Mapped[Optional[str]] = mapped_column(VARCHAR(1000), nullable=True)
    spreadsheet_title: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    tab_name: Mapped[Optional[str]] = mapped_column(VARCHAR(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    app: Mapped["App"] = relationship(
        "App",
        back_populates="sheet_connections",
        foreign_keys="SheetConnection.app_id",
    )
    fields: Mapped[List["LeadField"]] = relationship(
        "LeadField",
        primaryjoin="SheetConnection.id == foreign(LeadField.sheet_connection_id)",
        cascade="all, delete-orphan",
    )


class Lead(Base):
    """One visitor's collected data for an app (local audit trail).

    ``status`` is ``partial`` while slots are still missing, ``complete``
    once every required field holds a valid value. ``sheet_row_synced`` marks
    whether the row also landed in the company's Google Sheet (via the linked
    Form); local storage + CSV export always work regardless. At most one
    submitted row per (app, session): ``sheet_row_synced`` flips exactly once.
    """

    __tablename__ = "leads"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[Optional[str]] = mapped_column(VARCHAR(128), nullable=True)
    status: Mapped[str] = mapped_column(VARCHAR(20), default="partial")
    data: Mapped[Any] = mapped_column(JSONB, default=dict)
    sheet_row_synced: Mapped[bool] = mapped_column(BOOLEAN, default=False)
    # Slot the bot just asked for (sheet header). A short direct reply is
    # assigned to it with zero LLM calls; NULL = nothing pending.
    pending_slot: Mapped[Optional[str]] = mapped_column(VARCHAR(100), nullable=True)
    # Successful sheet submits for this lead (cap: initial + 1 correction).
    submit_count: Mapped[int] = mapped_column(INTEGER, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    app: Mapped["App"] = relationship("App", back_populates="leads")
