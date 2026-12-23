-- PharmaLens metadata schema (PostgreSQL)

CREATE TABLE IF NOT EXISTS drugs (
    id            SERIAL PRIMARY KEY,
    generic_name  TEXT NOT NULL,
    brand_names   TEXT[] DEFAULT '{}',
    manufacturer  TEXT,
    UNIQUE (generic_name)
);

CREATE TABLE IF NOT EXISTS documents (
    id            SERIAL PRIMARY KEY,
    drug_id       INT NOT NULL REFERENCES drugs(id) ON DELETE CASCADE,
    set_id        TEXT NOT NULL UNIQUE,          -- openFDA label set_id
    version       TEXT,
    effective_date DATE,
    ingested_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id            UUID PRIMARY KEY,
    document_id   INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section       TEXT NOT NULL,                 -- e.g. contraindications
    chunk_index   INT NOT NULL,
    text          TEXT NOT NULL,
    token_count   INT,
    strategy      TEXT NOT NULL                  -- fixed | section_recursive
);

CREATE TABLE IF NOT EXISTS query_logs (
    id            BIGSERIAL PRIMARY KEY,
    endpoint      TEXT NOT NULL,
    question      TEXT NOT NULL,
    provider      TEXT,
    model         TEXT,
    cache_hit     BOOLEAN DEFAULT false,
    latency_ms    INT,
    prompt_tokens INT,
    completion_tokens INT,
    created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_drug ON documents(drug_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_section ON chunks(document_id, section);
CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs(created_at);

-- Example analytics query: cache hit rate and p95 latency per endpoint
-- SELECT endpoint,
--        AVG(cache_hit::int) AS hit_rate,
--        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms
-- FROM query_logs GROUP BY endpoint;
