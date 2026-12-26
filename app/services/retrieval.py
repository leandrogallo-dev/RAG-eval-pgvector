import time
from app.db import get_connection
from app.services.embeddings import get_embedding

def _format_vector(emb: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in emb) + "]"

def retrieve_vector(question: str, top_k: int = 5) -> tuple[list[dict], float]:
    # busqueda de pgvectores usandos distancias (<=> coseno)
    t0 = time.perf_counter()
    query_emb = _format_vector(get_embedding(question))

    sql = """
        SELECT id, ticker, filing, content, 1 - (embedding <=> %s::vector) as score
        FROM chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (query_emb, query_emb, top_k))
            rows = cur.fetchall()
    finally:
        conn.close()

    latency_ms = (time.perf_counter() - t0) * 1000
    return [dict(r) for r in rows], latency_ms

def retrieve_hybrid(question: str, top_k: int = 5, rrf_k: int = 60, candidate_k: int = 20) -> tuple[list[dict], float]:
    # busqueda hibrida, pgvector + fulltext (tsvector) unidos con RRF
    t0 = time.perf_counter()
    query_emb = _format_vector(get_embedding(question))

    sql = """
        WITH vector_search AS (
            SELECT
                id,
                ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_emb)s::vector) AS rank_vec
            FROM chunks
            ORDER BY embedding <=> %(query_emb)s::vector
            LIMIT %(candidate_k)s
        ),
        keyword_search AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(content_tsv, replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery) DESC
                ) AS rank_kw
            FROM chunks
            WHERE content_tsv @@ replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery
            ORDER BY rank_kw          -- acá: elige los mejores candidatos
            LIMIT %(candidate_k)s
        )
        SELECT
            c.id,
            c.ticker,
            c.filing,
            c.content,
            COALESCE(1.0 / (%(rrf_k)s + v.rank_vec), 0.0)
              + COALESCE(1.0 / (%(rrf_k)s + k.rank_kw), 0.0) AS score
        FROM chunks c
        LEFT JOIN vector_search v ON c.id = v.id
        LEFT JOIN keyword_search k ON c.id = k.id
        WHERE v.id IS NOT NULL OR k.id IS NOT NULL
        ORDER BY score DESC           -- ordena por RRF
        LIMIT %(top_k)s;
    """

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                {
                    "query_emb": query_emb,
                    "question": question,
                    "candidate_k": candidate_k,
                    "rrf_k": rrf_k,
                    "top_k": top_k,
                },
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    latency_ms = (time.perf_counter() - t0) * 1000
    return [dict(r) for r in rows], latency_ms