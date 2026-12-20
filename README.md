# rag-eval-pgvector

End-to-end **Hybrid RAG** system over **SEC 10-K financial filings** (`virattt/financial-qa-10K`), built with **PostgreSQL (`pgvector` + `tsvector` RRF)**, **FastAPI**, **Ollama**, and **Streamlit**, including automated retrieval evaluation (**Hit Rate@K** and **MRR**).

Designed as a production-style applied AI project focused on traceability, strict grounding (anti-hallucination guardrails), latency telemetry, and measurable retrieval performance.

---

## Architecture

```text
[SEC 10-K Dataset]
        │
        ▼  (scripts/ingest.py + Ollama nomic-embed-text)
[PostgreSQL 16 + pgvector]
   ├── chunks (vector(768) + HNSW index + tsvector GIN index)
   └── query_logs (latency telemetry + user feedback)
        │
        ▼  (Hybrid Search: pgvector cosine + FTS fused via RRF)
[FastAPI Backend]  ◄──►  [Ollama LLM (qwen2.5:3b / local)]
   ├── POST /ask           Grounded answer + inline citations
   ├── POST /feedback      👍 / 👎 persisted in PostgreSQL
   ├── GET  /stats         Live usage & latency metrics
   └── GET  /health        DB health check
        │
        ├──► [Streamlit Dashboard]  (Chat w/ sources + Eval & Stats tabs)
        └──► [scripts/eval.py]      (Automated Vector vs. Hybrid benchmark)
```

### Key Features
- **Hybrid Retrieval with RRF:** Combines semantic search (`pgvector` cosine distance `<=>`) with exact keyword search (`tsvector` + `ts_rank_cd`) directly inside PostgreSQL using Reciprocal Rank Fusion (`k = 60`).
- **Strict Grounding & Citations:** System prompt enforces inline citations (`[Chunk ID | Ticker | Filing]`) and explicit abstention when the answer is not present in the retrieved context.
- **Automated Evaluation:** `scripts/eval.py` benchmarks `vector` vs. `hybrid` retrieval on `data/eval_dataset.json`, reporting **Hit Rate@K**, **MRR**, and average latency.
- **Observability & Feedback Loop:** Every query logs retrieved chunk IDs, retrieval/generation latency, and user feedback (`1` / `-1`) in PostgreSQL.

---

## Project Structure

```text
rag-eval-pgvector/
├── docker-compose.yml          # PostgreSQL 16 + pgvector container
├── sql/
│   └── init.sql                # Enables vector ext, creates chunks & query_logs tables
├── app/
│   ├── main.py                 # FastAPI app (/health, /ask, /feedback, /stats)
│   ├── db.py                   # PostgreSQL connection helper
│   ├── schemas.py              # Pydantic request/response models
│   └── services/
│       ├── embeddings.py       # Ollama /api/embed client (nomic-embed-text)
│       ├── retrieval.py        # Vector search & Hybrid RRF SQL queries
│       └── llm.py              # Prompt builder & Ollama /api/chat client
├── scripts/
│   ├── ingest.py               # Downloads 10-K dataset, saves eval set & populates DB
│   └── eval.py                 # Runs Hit Rate@K & MRR benchmark (Vector vs. Hybrid)
├── dashboard/
│   └── app.py                  # Streamlit UI (Chat with citations + Metrics tab)
├── test/
│   └── test_retrieval.py       # Quick retrieval smoke test
└── data/
    ├── eval_dataset.json       # Generated evaluation set (50 Q&A pairs)
    └── eval_results.json       # Benchmark output used by the dashboard
```

---

## Getting Started

### Prerequisites
- **Docker** & **Docker Compose**
- **Python 3.10+**
- **Ollama** installed and running locally (`http://localhost:11434`)

### 1. Pull Ollama Models
```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```
*(You can use another local chat model by setting the `LLM_MODEL` environment variable.)*

### 2. Start PostgreSQL with `pgvector`
```bash
docker compose up -d
```
If port `5432` is already in use on your machine, map the container to `5433:5432` in `docker-compose.yml` and set `POSTGRES_PORT=5433`.

Verify the extension and tables:
```bash
docker exec -it rag_pgvector_db psql -U rag_user -d rag_db -c "\dt" -c "\dx"
```
*(If tables were not created automatically, run `docker exec -i rag_pgvector_db psql -U rag_user -d rag_db < sql/init.sql`.)*

### 3. Install Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install datasets psycopg2-binary requests python-dotenv fastapi uvicorn pydantic streamlit pandas
```

### 4. Ingest Data & Generate Evaluation Set
```bash
python scripts/ingest.py
```
This downloads `virattt/financial-qa-10K`, generates `data/eval_dataset.json` (50 evaluation cases), computes 768-dim embeddings via Ollama (`/api/embed`), and inserts unique chunks into PostgreSQL.

### 5. Run Evaluation Benchmark (Optional)
```bash
python scripts/eval.py
```
Outputs **Hit Rate@5**, **MRR**, and average latency for both `vector` and `hybrid` modes into `data/eval_results.json`.

### 6. Run the API & Dashboard
Open two terminals (with `.venv` activated):

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn app.main:app --reload --port 8000
```
Interactive Swagger docs available at `http://localhost:8000/docs`.

**Terminal 2 — Streamlit Dashboard:**
```bash
streamlit run dashboard/app.py
```
Opens in your browser at `http://localhost:8501`.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `POSTGRES_HOST` | `localhost` | PostgreSQL host |
| `POSTGRES_PORT` | `5432` | PostgreSQL port |
| `POSTGRES_DB` | `rag_db` | Database name |
| `POSTGRES_USER` | `rag_user` | Database user |
| `POSTGRES_PASSWORD` | `rag_password` | Database password |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server base URL |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model (768 dims) |
| `LLM_MODEL` | `qwen2.5:3b` | Chat model for grounded generation |
| `API_URL` | `http://localhost:8000` | FastAPI base URL used by Streamlit |

---

## Evaluation Results

> Replace these placeholders with your actual output from `python scripts/eval.py`.

| Retrieval Mode | Hit Rate@5 | MRR | Avg Latency (ms) | Questions |
| :--- | :---: | :---: | :---: | :---: |
| `VECTOR` (`pgvector`) | `--%` | `0.----` | `--` | `50` |
| `HYBRID` (`pgvector` + FTS RRF) | `--%` | `0.----` | `--` | `50` |

---

## Roadmap & Possible Improvements
- **PDF Ingestion:** Add raw SEC EDGAR 10-K PDF/HTML parsing and section-aware chunking (`Item 1A`, `Item 7`).
- **Reranking:** Add a lightweight cross-encoder reranker on top of the RRF candidates.
- **LLM-as-a-Judge:** Extend `scripts/eval.py` to automatically score answer faithfulness and citation accuracy.
- **Dockerized Full Stack:** Add Dockerfiles for `FastAPI` and `Streamlit` to run the entire stack with a single `docker compose up`.

---

## License
MIT License — feel free to use, adapt, and build on top of this project.