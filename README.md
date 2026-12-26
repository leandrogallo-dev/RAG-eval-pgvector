# rag-eval-pgvector

End-to-end **Hybrid RAG** system over **SEC 10-K financial filings** (`virattt/financial-qa-10K`), built with **PostgreSQL (`pgvector` + `tsvector` RRF)**, **FastAPI**, **Ollama**, and **Streamlit**, including automated retrieval evaluation (**Hit Rate@K** and **MRR**).

Designed as a production-style applied AI project focused on traceability, strict grounding (anti-hallucination guardrails), latency telemetry, and measurable retrieval performance.

---

## Architecture

```mermaid
flowchart TB
    %% Estilos
    classDef data fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px;
    classDef db fill:#0f4c81,stroke:#38bdf8,color:#f8fafc,stroke-width:2px;
    classDef service fill:#14532d,stroke:#4ade80,color:#f8fafc,stroke-width:1.5px;
    classDef llm fill:#581c87,stroke:#c084fc,color:#f8fafc,stroke-width:2px;
    classDef ui fill:#7c2d12,stroke:#fb923c,color:#f8fafc,stroke-width:1.5px;
    classDef eval fill:#713f12,stroke:#facc15,color:#f8fafc,stroke-width:1.5px;

    %% FASE 1: INGESTA OFFLINE
    subgraph OFFLINE ["1. Pipeline de Ingesta (Offline)"]
        direction LR
        DS[("Dataset Hugging Face\nvirattt/financial-qa-10K")]:::data
        ING["scripts/ingest.py\n(Deduplica contextos)"]:::service
        EMB_O["Ollama: nomic-embed-text\nPOST /api/embed (768 dims)"]:::llm
        EVAL_DS["data/eval_dataset.json\n(50 pares Q&A + contexto)"]:::eval

        DS --> ING
        ING -->|"Extrae 50 casos"| EVAL_DS
        ING -->|"Contexto único"| EMB_O
        EMB_O -->|"Vector float[768]"| ING
    end

    %% BASE DE DATOS
    subgraph POSTGRES ["PostgreSQL 16 + pgvector (Docker :5432/:5433)"]
        direction TB
        CHUNKS[("Tabla: chunks\n• id, ticker, filing, content\n• embedding vector(768) [HNSW]\n• content_tsv tsvector [GIN]")]:::db
        LOGS[("Tabla: query_logs\n• question, answer\n• retrieved_chunk_ids[]\n• retrieval_ms, generation_ms\n• feedback (1 / -1)")]:::db
    end

    ING -->|"INSERT chunks + vector"| CHUNKS

    %% FASE 2: ONLINE / API
    subgraph ONLINE ["2. Pipeline Online — FastAPI (app/main.py)"]
        direction TB
        USER(("Usuario / Cliente")):::ui
        ST["Streamlit Dashboard\ndashboard/app.py\n• Tab 1: Chat + Citas + 👍/👎\n• Tab 2: Stats + Eval"]:::ui

        API_ASK["POST /ask\n(question, top_k, mode)"]:::service
        API_FB["POST /feedback\n(log_id, 1 | -1)"]:::service
        API_ST["GET /stats\n(métricas SQL)"]:::service

        RET_VEC["Vector Search\npgvector cosine (<=>)"]:::service
        RET_KW["Keyword Search\ntsvector + ts_rank_cd"]:::service
        RRF["Reciprocal Rank Fusion (RRF)\n1/(60+r_vec) + 1/(60+r_kw)"]:::service

        LLM_GEN["Ollama: qwen2.5:3b\nPOST /api/chat (temp=0.1)\nStrict Grounding + Citas"]:::llm

        USER <--> ST
        ST -->|"pregunta"| API_ASK
        ST -->|"calificación"| API_FB
        ST -->|"consulta"| API_ST

        API_ASK --> EMB_Q["get_embedding(question)"]:::llm
        EMB_Q --> RET_VEC
        API_ASK --> RET_KW

        RET_VEC <-->|"Top 20 candidatos"| CHUNKS
        RET_KW <-->|"Top 20 candidatos"| CHUNKS

        RET_VEC --> RRF
        RET_KW --> RRF
        RRF -->|"Top-K chunks"| LLM_GEN
        LLM_GEN -->|"Respuesta con [Chunk ID | Ticker]"| API_ASK
        API_ASK -->|"INSERT telemetría"| LOGS
        API_FB -->|"UPDATE feedback"| LOGS
        API_ST <-->|"SELECT AVG / COUNT"| LOGS
    end

    %% FASE 3: EVALUACIÓN
    subgraph EVAL ["3. Evaluación Automática (scripts/eval.py)"]
        direction LR
        EVAL_SCRIPT["scripts/eval.py\nCompara vector vs. hybrid"]:::eval
        EVAL_RES["data/eval_results.json\n• Hit Rate@5\n• MRR\n• Avg Latency (ms)"]:::eval

        EVAL_DS --> EVAL_SCRIPT
        EVAL_SCRIPT <-->|"Mide ranking real"| CHUNKS
        EVAL_SCRIPT --> EVAL_RES
    end

    EVAL_RES -.->|"Gráficos comparativos"| ST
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

| Mode | Hit Rate@5 | MRR | Avg Latency (ms) | Questions |
|---|---|---|---|---|
| Vector | 92.0% | 0.845 | 80.2 | 50 |
| Hybrid (RRF) | 92.0% | 0.835 | 71.6 | 50 |

**Limitations:** all 50 questions are about NVIDIA, over a corpus of at most 200 pre-extracted passages.

---

## Roadmap & Possible Improvements
- **PDF Ingestion:** Add raw SEC EDGAR 10-K PDF/HTML parsing and section-aware chunking (`Item 1A`, `Item 7`).
- **Reranking:** Add a lightweight cross-encoder reranker on top of the RRF candidates.
- **LLM-as-a-Judge:** Extend `scripts/eval.py` to automatically score answer faithfulness and citation accuracy.
- **Dockerized Full Stack:** Add Dockerfiles for `FastAPI` and `Streamlit` to run the entire stack with a single `docker compose up`.

---

## License
MIT License — feel free to use, adapt, and build on top of this project.
