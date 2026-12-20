from fastapi import FastAPI, HTTPException

from app.db import get_connection
from app.schemas import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    SourceChunk,
    StatsResponse,
)
from app.services.llm import generate_answer
from app.services.retrieval import retrieve_hybrid, retrieve_vector

app = FastAPI(
    title="RAG Financial 10-K API",
    description="API de RAG sobre reportes SEC 10-K usando PostgreSQL (pgvector), búsqueda híbrida y Ollama.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    try:
        conn = get_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
        conn.close()
        return {"status": "ok", "database": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database error: {e}")


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    # 1. Recuperación (elegimos entre vector puro o híbrido con RRF)
    if payload.mode == "vector":
        chunks, retrieval_ms = retrieve_vector(payload.question, top_k=payload.top_k)
    else:
        chunks, retrieval_ms = retrieve_hybrid(payload.question, top_k=payload.top_k)

    # 2. Generación con LLM (Ollama)
    answer, generation_ms = generate_answer(payload.question, chunks)
    chunk_ids = [c["id"] for c in chunks]

    # 3. Guardar log en PostgreSQL
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_logs
                    (question, answer, retrieved_chunk_ids, retrieval_ms, generation_ms)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (payload.question, answer, chunk_ids, retrieval_ms, generation_ms),
            )
            log_id = cur.fetchone()["id"]
            conn.commit()
    finally:
        conn.close()

    sources = [
        SourceChunk(
            id=c["id"],
            ticker=c.get("ticker") or "N/A",
            filing=c.get("filing") or "10-K",
            score=round(float(c["score"]), 4),
            content=c["content"],
        )
        for c in chunks
    ]

    return AskResponse(
        log_id=log_id,
        question=payload.question,
        answer=answer,
        mode=payload.mode,
        sources=sources,
        retrieval_ms=round(retrieval_ms, 2),
        generation_ms=round(generation_ms, 2),
        total_ms=round(retrieval_ms + generation_ms, 2),
    )


@app.post("/feedback")
def submit_feedback(payload: FeedbackRequest):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE query_logs SET feedback = %s WHERE id = %s RETURNING id;",
                (payload.feedback, payload.log_id),
            )
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="log_id not found")
            conn.commit()
    finally:
        conn.close()

    return {"status": "updated", "log_id": payload.log_id, "feedback": payload.feedback}


@app.get("/stats", response_model=StatsResponse)
def get_stats():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(AVG(retrieval_ms), 0.0) AS avg_retrieval_ms,
                    COALESCE(AVG(generation_ms), 0.0) AS avg_generation_ms,
                    COUNT(*) FILTER (WHERE feedback = 1) AS positive_feedback,
                    COUNT(*) FILTER (WHERE feedback = -1) AS negative_feedback
                FROM query_logs;
                """
            )
            stats = cur.fetchone()

            cur.execute("SELECT COUNT(*) AS total_chunks FROM chunks;")
            total_chunks = cur.fetchone()["total_chunks"]
    finally:
        conn.close()

    return StatsResponse(
        total_queries=stats["total_queries"],
        avg_retrieval_ms=round(float(stats["avg_retrieval_ms"]), 2),
        avg_generation_ms=round(float(stats["avg_generation_ms"]), 2),
        positive_feedback=stats["positive_feedback"],
        negative_feedback=stats["negative_feedback"],
        total_chunks=total_chunks,
    )