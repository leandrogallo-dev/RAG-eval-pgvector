import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from app.services.retrieval import retrieve_hybrid, retrieve_vector

EVAL_PATH = ROOT_DIR / "data" / "eval_dataset.json"
RESULTS_PATH = ROOT_DIR / "data" / "eval_results.json"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def is_match(retrieved_content: str, expected_context: str) -> bool:
    # compara el chunk recuperado si coincide con el contexto esperado
    r = normalize(retrieved_content)
    e = normalize(expected_context)
    
    return r == e or e[:120] in r or r[:120] in e


def evaluate_mode(mode: str, dataset: list[dict], top_k: int = 5) -> dict:
    retrieve_fn = retrieve_vector if mode == "vector" else retrieve_hybrid

    hits = 0
    rr_sum = 0.0
    total_ms = 0.0
    details = []

    for item in dataset:
        question = item["question"]
        expected_ctx = item["expected_context"]

        chunks, latency_ms = retrieve_fn(question, top_k=top_k)
        total_ms += latency_ms

        rank = None
        for idx, c in enumerate(chunks, start=1):
            if is_match(c["content"], expected_ctx):
                rank = idx
                break

        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank

        details.append({
            "id": item["id"],
            "ticker": item.get("ticker", ""),
            "question": question,
            "found": rank is not None,
            "rank": rank,
            "latency_ms": round(latency_ms, 2),
        })

    n = len(dataset)
    return {
        "mode": mode,
        "top_k": top_k,
        "total_questions": n,
        "hit_rate": round(hits / n, 4) if n else 0.0,
        "mrr": round(rr_sum / n, 4) if n else 0.0,
        "avg_latency_ms": round(total_ms / n, 2) if n else 0.0,
        "details": details,
    }


def main():
    if not EVAL_PATH.exists():
        print(f"[x] no se encontró {EVAL_PATH}. fijarse si se inicio priero ingest.py.")
        return

    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    top_k = 5
    print(f"[i] evaluando {len(dataset)} preguntas con top_k={top_k}...\n")

    results = {}
    for mode in ("vector", "hybrid"):
        print(f"--- modo: {mode.upper()} ---")
        res = evaluate_mode(mode, dataset, top_k=top_k)
        results[mode] = res
        print(
            f"  Hit Rate@{top_k}: {res['hit_rate']*100:.1f}% | "
            f"MRR: {res['mrr']:.4f} | "
            f"Latencia avg: {res['avg_latency_ms']:.1f} ms"
        )

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n[+] reporte guardado en {RESULTS_PATH}")


if __name__ == "__main__":
    main()