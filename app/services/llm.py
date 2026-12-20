import os
import time
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b") # modelo de llama

SYSTEM_PROMPT = """You are a precise financial analyst assistant.
Answer the user's question ONLY using the provided context excerpts from SEC 10-K filings.

Rules:
1. Rely strictly on the facts directly stated in the context. Do NOT use external knowledge.
2. If the answer cannot be found in the provided context, respond exactly with:
   "I don't have enough information in the provided documents to answer that."
3. Cite your sources inline using the chunk label, e.g., [Chunk 12 | AAPL | 10-K].
4. Be concise, clear, and preserve exact numbers, dates, and currency units.
"""

def build_context_block(chunks: list[dict]) -> str:
    """Formatea los chunks recuperados con etiquetas claras para que el LLM pueda citarlos."""
    blocks = []
    for c in chunks:
        label = f"Chunk {c['id']} | {c.get('ticker', 'N/A')} | {c.get('filing', '10-K')}"
        blocks.append(f"[{label}]\n{c['content']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, chunks: list[dict]) -> tuple[str, float]:
    # genera una respuesta grounded en los chunks usando llama
    t0 = time.perf_counter()

    if not chunks:
        return "I don't have enough information in the provided documents to answer that.", 0.0

    context_text = build_context_block(chunks)
    user_prompt = f"""
        Context:
        {context_text}
        Question: {question}
        Answer:
    """

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,  # Baja temperatura para evitar alucinaciones
            "top_p": 0.9,
        },
    }

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()

    answer = response.json()["message"]["content"].strip()
    latency_ms = (time.perf_counter() - t0) * 1000
    return answer, latency_ms