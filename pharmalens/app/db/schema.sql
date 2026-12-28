-- PharmaLens metadata schema (PostgreSQL)

CREATE TABLE IF NOT EXISTS drugs (
    id            SERIAL PRIMARY KEY,
    generic_name  TEXT NOT NULL UNIQUE,
    brand_names   TEXT[] NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS documents (
    id             SERIAL PRIMARY KEY,
    drug_id        INT NOT NULL REFERENCES drugs(id) ON DELETE CASCADE,
    set_id         TEXT NOT NULL UNIQUE,         -- openFDA label id
    version        TEXT,
    effective_date DATE,
    manufacturer   TEXT,
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id            UUID PRIMARY KEY,
    document_id   INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section       TEXT NOT NULL,                 -- e.g. contraindications
    chunk_index   INT NOT NULL,
    text          TEXT NOT NULL,
    token_count   INT NOT NULL,
    strategy      TEXT NOT NULL                  -- fixed | section_recursive
);

CREATE TABLE IF NOT EXISTS query_logs (
    id                BIGSERIAL PRIMARY KEY,
    endpoint          TEXT NOT NULL,
    question          TEXT NOT NULL,
    provider          TEXT,
    model             TEXT,
    cache_hit         BOOLEAN NOT NULL DEFAULT false,
    latency_ms        INT,
    prompt_tokens     INT,
    completion_tokens INT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_drug ON documents(drug_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_section ON chunks(document_id, section);
CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs(created_at);
