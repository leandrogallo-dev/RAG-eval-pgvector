-- extension de vectores
CREATE EXTENSION IF NOT EXISTS vector;

-- crear tablas
CREATE TABLE IF NO EXISTS chunks (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(20),
    filing VARCHAR(50),
    content TEXT NOT NULL,
    embedding vector(768),
    -- (Hybrid Search)
    content_tsv tsvector() GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    create_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding
ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv
ON chunks USING gin (content_tsv);

CREATE TABLE IF NO EXISTS query_logs (
    id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieved_chunk_id INT[],
    retrieved_ms FLOAT,
    generation_ms FLOAT, 
    feedback INT, -- -1 bad, +1 ok
    create_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);