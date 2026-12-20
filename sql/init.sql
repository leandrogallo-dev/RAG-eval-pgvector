-- extension de vectores
CREATE EXTENSION IF NOT EXISTS vector;

-- crear tablas
CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(20),
    filing VARCHAR(50),
    content TEXT NOT NULL,
    embedding vector(768),
    -- Columna generada automáticamente para búsqueda por palabras clave (Hybrid Search)
    content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding 
ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding 
ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS query_logs (
    id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieved_chunk_ids INT[],
    retrieval_ms FLOAT,
    generation_ms FLOAT,
    feedback INT, -- 1 = ok, -1 = bad, NULL = nada
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);