-- ============================================================
-- RAG Microservice Database Schema
-- PostgreSQL 16 + pgvector
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ============================================================
-- Trigger function: auto-update updated_at
-- ============================================================
CREATE OR REPLACE FUNCTION update_modified_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ============================================================
-- Trigger function: auto-populate tsvector from content
-- ============================================================
CREATE OR REPLACE FUNCTION update_chunks_tsvector()
RETURNS TRIGGER AS $$
BEGIN
    NEW.tsv = to_tsvector('english', NEW.content);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ============================================================
-- Users table: SaaS accounts for the console (multi-user).
-- role 'admin' = platform owner; 'user' = customer account that
-- owns its own apps. token_limit_total is a LIFETIME cap on
-- tokens_in + tokens_out (NULL = unlimited); rate_limit_per_min
-- caps requests/minute across the account's apps (NULL = default).
-- ============================================================
CREATE TABLE IF NOT EXISTS users (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    username            VARCHAR(64) UNIQUE NOT NULL,
    password_hash       VARCHAR(255) NOT NULL,
    role                VARCHAR(10) NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    enabled             BOOLEAN DEFAULT true,
    token_limit_total   BIGINT,
    rate_limit_per_min  INTEGER,
    created_at          TIMESTAMPTZ DEFAULT now(),
    updated_at          TIMESTAMPTZ DEFAULT now()
);

CREATE TRIGGER update_users_modtime
    BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION update_modified_column();

-- ============================================================
-- Apps table: per-tenant configuration
-- ============================================================
CREATE TABLE IF NOT EXISTS apps (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            VARCHAR(255) UNIQUE NOT NULL,
    api_key         VARCHAR(255) UNIQUE NOT NULL,
    mode            VARCHAR(20) DEFAULT 'simple' CHECK (mode IN ('simple', 'agentic')),
    chunk_size      INT DEFAULT 400,
    overlap_pct     FLOAT DEFAULT 0.15,
    top_k           INT DEFAULT 15,
    rerank_top_k    INT DEFAULT 5,
    max_context_tokens  INT DEFAULT 2500,
    max_output_tokens   INT DEFAULT 800,
    max_agent_tool_calls INT DEFAULT 2,
    regex_boost_patterns JSONB DEFAULT '[]'::jsonb,
    cache_enabled    BOOLEAN DEFAULT true,
    webhook_token    VARCHAR(255),
    webhook_verify_token VARCHAR(255),
    webhook_enabled  BOOLEAN DEFAULT false,
    system_prompt    TEXT,
    deterministic_enabled BOOLEAN DEFAULT false,
    llm_base_url     VARCHAR(500),
    llm_api_key      VARCHAR(255),
    llm_model        VARCHAR(200),
    llm_connection   VARCHAR(10),
    enabled          BOOLEAN DEFAULT true,
    owner_id         UUID REFERENCES users(id) ON DELETE CASCADE,
    -- Data Saving / lead capture (bot asks visitors for these; toggle-gated)
    lead_capture_enabled BOOLEAN DEFAULT false,
    lead_sheet_url   VARCHAR(1000),
    lead_form_url    VARCHAR(1000),
    google_sa_key    TEXT,
    lead_connection_id UUID,
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_apps_owner_id ON apps(owner_id);

CREATE TRIGGER update_apps_modtime
    BEFORE UPDATE ON apps
    FOR EACH ROW EXECUTE FUNCTION update_modified_column();

-- ============================================================
-- Global settings table: singleton row of the "same API for all
-- apps" LLM connection (base URL / API key / model).
-- ============================================================
CREATE TABLE IF NOT EXISTS global_settings (
    id              BOOLEAN PRIMARY KEY DEFAULT true,
    llm_base_url    VARCHAR(500),
    llm_api_key     VARCHAR(255),
    llm_model       VARCHAR(200),
    llm_connection  VARCHAR(10),
    updated_at      TIMESTAMPTZ DEFAULT now()
);

-- ============================================================
-- Documents table: ingested source documents
-- ============================================================
CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id          UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
    source_uri      TEXT,
    content_hash    VARCHAR(64) NOT NULL,
    metadata_       JSONB DEFAULT '{}'::jsonb,
    enabled         BOOLEAN DEFAULT true,
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now(),
    UNIQUE (app_id, content_hash)
);

CREATE TRIGGER update_documents_modtime
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION update_modified_column();

CREATE INDEX IF NOT EXISTS idx_documents_app_id ON documents(app_id);

-- ============================================================
-- Chunks table: document chunks with embeddings + tsvector
-- ============================================================
CREATE TABLE IF NOT EXISTS chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    app_id          UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
    parent_chunk_id UUID REFERENCES chunks(id) ON DELETE SET NULL,
    chunk_index     INT NOT NULL,
    content         TEXT NOT NULL,
    token_count     INT NOT NULL,
    embedding       vector(384),
    tsv             tsvector,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE TRIGGER trigger_update_chunks_tsvector
    BEFORE INSERT OR UPDATE OF content ON chunks
    FOR EACH ROW EXECUTE FUNCTION update_chunks_tsvector();

-- HNSW index for vector similarity (works on empty tables, unlike ivfflat)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN(tsv);
-- Trigram index so family/typo substring lookups (ILIKE '%mouse%') stay fast at scale.
CREATE INDEX IF NOT EXISTS idx_chunks_content_trgm ON chunks USING GIN (content gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_app_id ON chunks(app_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_chunk_id ON chunks(parent_chunk_id);

-- ============================================================
-- Usage logs table: query tracking and monitoring
-- ============================================================
CREATE TABLE IF NOT EXISTS usage_logs (
    id              BIGSERIAL PRIMARY KEY,
    app_id          UUID REFERENCES apps(id) ON DELETE SET NULL,
    query           TEXT,
    mode            VARCHAR(20),
    tokens_in       INT,
    tokens_out      INT,
    latency_ms      INT,
    cache_hit       BOOLEAN DEFAULT false,
    retrieved_chunk_ids JSONB DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_usage_logs_app_created
    ON usage_logs(app_id, created_at);

-- ============================================================
-- Messages table: per-app conversation history
-- (role user/bot, content, retrieved sources, meta) - isolated per app
-- ============================================================
CREATE TABLE IF NOT EXISTS messages (
    id          BIGSERIAL PRIMARY KEY,
    app_id      UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
    role        VARCHAR(10) NOT NULL,
    content     TEXT NOT NULL,
    sources     JSONB DEFAULT '[]'::jsonb,
    meta        JSONB DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_messages_app_created
    ON messages(app_id, id);

-- ============================================================
-- Data Saving / lead capture: per-app required fields + collected leads.
-- lead_fields: one row per slot the company wants the bot to ask for
--   (field_type: text | phone | email | product | appointment_time |
--   date | choice | note; form_entry_id maps to a Google Form question
--   entry.<digits> for sheet-row writes).
-- leads: one row per visitor session (partial -> complete); data is JSONB
--   {field_name: value}; sheet_row_synced flips exactly once per session.
-- ============================================================
CREATE TABLE IF NOT EXISTS lead_fields (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id         UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
    name           VARCHAR(100) NOT NULL,
    field_type     VARCHAR(30) DEFAULT 'text' NOT NULL,
    required       BOOLEAN DEFAULT true,
    position       INT DEFAULT 0,
    form_entry_id  VARCHAR(50),
    sheet_connection_id UUID,
    created_at     TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS leads (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id           UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
    session_id       VARCHAR(128),
    status           VARCHAR(20) DEFAULT 'partial',
    data             JSONB DEFAULT '{}'::jsonb,
    sheet_row_synced BOOLEAN DEFAULT false,
    pending_slot     VARCHAR(100),
    submit_count     INT DEFAULT 0,
    created_at       TIMESTAMPTZ DEFAULT now(),
    updated_at       TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_lead_fields_app_position
    ON lead_fields(app_id, position);
CREATE INDEX IF NOT EXISTS idx_leads_app_session
    ON leads(app_id, session_id);

-- ============================================================
-- Google Sheets direct-write targets (service-account key lives on
-- apps.google_sa_key; apps.lead_connection_id marks the active one).
-- ============================================================
CREATE TABLE IF NOT EXISTS sheet_connections (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id            UUID NOT NULL REFERENCES apps(id) ON DELETE CASCADE,
    label             VARCHAR(100) DEFAULT 'Sheet' NOT NULL,
    spreadsheet_id    VARCHAR(100) NOT NULL,
    spreadsheet_url   VARCHAR(1000),
    spreadsheet_title VARCHAR(255),
    tab_name          VARCHAR(255),
    created_at        TIMESTAMPTZ DEFAULT now(),
    updated_at        TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sheet_conns_app
    ON sheet_connections(app_id);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_apps_lead_connection'
    ) THEN
        ALTER TABLE apps ADD CONSTRAINT fk_apps_lead_connection
            FOREIGN KEY (lead_connection_id)
            REFERENCES sheet_connections(id) ON DELETE SET NULL;
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_lead_fields_connection'
    ) THEN
        ALTER TABLE lead_fields ADD CONSTRAINT fk_lead_fields_connection
            FOREIGN KEY (sheet_connection_id)
            REFERENCES sheet_connections(id) ON DELETE CASCADE;
    END IF;
END $$;

CREATE TRIGGER update_leads_modtime
    BEFORE UPDATE ON leads
    FOR EACH ROW EXECUTE FUNCTION update_modified_column();

-- ============================================================
-- Embedding (BYOK) presets: saved named connections (per-owner) + per-app
-- mode columns (local | same | preset). Vectors stay Vector(384); only
-- models returning 384 dims are allowed (enforced by a probe before save).
-- ============================================================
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
);

CREATE INDEX IF NOT EXISTS idx_embedding_presets_owner
    ON embedding_presets(owner_id);

ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_mode VARCHAR(20) DEFAULT 'local';
ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_preset_id UUID REFERENCES embedding_presets(id) ON DELETE SET NULL;
ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(200);
ALTER TABLE apps ADD COLUMN IF NOT EXISTS embedding_reindex_needed BOOLEAN DEFAULT false;

-- Per-user default AI connection ("Same AI for ALL MY apps").
-- Each console user brings their own BYOK connection that answers for every
-- app they own whose preset / per-app custom setting is unset. The key is
-- never returned (masked as has_api_key); rows are strictly per-user.
CREATE TABLE IF NOT EXISTS user_llm_settings (
    user_id     UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    llm_base_url VARCHAR(500),
    llm_api_key  VARCHAR(255),
    llm_model    VARCHAR(200),
    llm_connection VARCHAR(10),
    updated_at   TIMESTAMPTZ DEFAULT now()
);
