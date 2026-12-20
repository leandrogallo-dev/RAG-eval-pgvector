import json
import sys
from pathlib import Path
import psycopg2
from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from app.services.embeddings import get_embedding # this line after adding the project root to sys.path

DB_CONFIG = {
    "dbname": "rag_db",
    "user": "rag_user",
    "password": "rag_password",
    "host": "localhost",
    "port": "5432",
}

MAX_CHUNKS = 200
EVAL_SIZE = 50

def main():
    print("[+] descargando financial-qa-10K...")
    ds = load_dataset("virattt/financial-qa-10K", split="train")

    data_dir = ROOT_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    eval_path = data_dir / "eval_dataset.json"

    eval_set = []
    for i, row in enumerate(ds.select(range(EVAL_SIZE))):
        eval_set.append({
            "id": i,
            "ticker": row.get("ticker", ""),
            "filing": row.get("filing", ""),
            "question": row["question"],
            "expected_answer": row["answer"],
            "expected_context": row["context"],
        })

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, indent=2, ensure_ascii=False)
    print(f"[+] guardado {eval_path} con {len(eval_set)} casos de evaluación.")

    # desduplicar contextos (evita dupes)
    seen = set()
    unique_chunks = []
    for row in ds:
        ctx = (row.get("context") or "").strip()
        if not ctx or ctx in seen:
            continue
        seen.add(ctx)
        unique_chunks.append({
            "ticker": row.get("ticker", ""),
            "filing": row.get("filing", ""),
            "content": ctx,
        })
        if len(unique_chunks) >= MAX_CHUNKS:
            break

    # generar embeddings e insertar en postgres
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    try:
        for i, chunk in enumerate(unique_chunks, start=1):
            emb = get_embedding(chunk["content"])
            # pgvector con su formato [0.1, 0.2, ...]
            emb_str = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"

            cur.execute(
                """
                INSERT INTO chunks (ticker, filing, content, embedding)
                VALUES (%s, %s, %s, %s::vector)
                """,
                (chunk["ticker"], chunk["filing"], chunk["content"], emb_str)
            )

            if i % 20 == 0 or i == len(unique_chunks):
                conn.commit()
                print(f"[i] procesados {i}/{len(unique_chunks)} chunks...")
        
        print("[+] ingesta completada con exito")
    finally:
        cur.close()
        conn.close()

if __name__ == "__file__":
    main()
