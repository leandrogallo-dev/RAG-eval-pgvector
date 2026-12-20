# app hecha con gemini

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_RESULTS_PATH = ROOT_DIR / "data" / "eval_results.json"

st.set_page_config(
    page_title="RAG Financial 10-K",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Financial 10-K RAG Assistant")
st.caption("PostgreSQL (pgvector) + Búsqueda Híbrida (RRF) + FastAPI + Ollama")

# Sidebar de configuración
with st.sidebar:
    st.header("Configuración")
    mode = st.selectbox("Modo de recuperación", ["hybrid", "vector"], index=0)
    top_k = st.slider("Cantidad de chunks (top_k)", min_value=1, max_value=10, value=3)
    st.divider()
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        if health.get("status") == "ok":
            st.success("API y PostgreSQL conectados")
    except Exception:
        st.error("API desconectada. Corré: uvicorn app.main:app --port 8000")

tab_chat, tab_stats = st.tabs(["💬 Chat con Citas", "📈 Evaluación y Estadísticas"])

# ---------------------------------------------------------
# TAB 1: CHAT CON CITAS Y FEEDBACK
# ---------------------------------------------------------
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Mostrar historial
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                m = msg["meta"]
                st.caption(
                    f"Modo: `{m['mode']}` | Retrieval: `{m['retrieval_ms']} ms` | "
                    f"Generation: `{m['generation_ms']} ms` | Total: `{m['total_ms']} ms`"
                )
                with st.expander(f"Ver {len(m['sources'])} fuentes recuperadas"):
                    for s in m["sources"]:
                        st.markdown(
                            f"**Chunk {s['id']} | {s['ticker']} | {s['filing']}** "
                            f"(score: `{s['score']}`)"
                        )
                        st.text(s["content"])
                        st.divider()

                # Botones de feedback guardados en PostgreSQL
                col1, col2, _ = st.columns([1, 1, 8])
                with col1:
                    if st.button("👍", key=f"up_{m['log_id']}"):
                        requests.post(
                            f"{API_URL}/feedback",
                            json={"log_id": m["log_id"], "feedback": 1},
                        )
                        st.toast("Feedback positivo guardado")
                with col2:
                    if st.button("👎", key=f"down_{m['log_id']}"):
                        requests.post(
                            f"{API_URL}/feedback",
                            json={"log_id": m["log_id"], "feedback": -1},
                        )
                        st.toast("Feedback negativo guardado")

    # Input del usuario
    if prompt := st.chat_input("Hacé una pregunta sobre los reportes 10-K..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Buscando en pgvector y generando respuesta..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/ask",
                        json={"question": prompt, "top_k": top_k, "mode": mode},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    st.markdown(data["answer"])
                    st.caption(
                        f"Modo: `{data['mode']}` | Retrieval: `{data['retrieval_ms']} ms` | "
                        f"Generation: `{data['generation_ms']} ms` | Total: `{data['total_ms']} ms`"
                    )

                    with st.expander(f"Ver {len(data['sources'])} fuentes recuperadas"):
                        for s in data["sources"]:
                            st.markdown(
                                f"**Chunk {s['id']} | {s['ticker']} | {s['filing']}** "
                                f"(score: `{s['score']}`)"
                            )
                            st.text(s["content"])
                            st.divider()

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": data["answer"],
                            "meta": data,
                        }
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Error al consultar la API: {e}")

# ---------------------------------------------------------
# TAB 2: EVALUACIÓN Y ESTADÍSTICAS
# ---------------------------------------------------------
with tab_stats:
    st.subheader("Métricas de uso en tiempo real (PostgreSQL)")
    try:
        stats = requests.get(f"{API_URL}/stats", timeout=5).json()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Consultas totales", stats["total_queries"])
        c2.metric("Chunks indexados", stats["total_chunks"])
        c3.metric("Retrieval promedio", f"{stats['avg_retrieval_ms']} ms")
        c4.metric("Generación promedio", f"{stats['avg_generation_ms']} ms")

        st.markdown(
            f"**Feedback acumulado:** 👍 {stats['positive_feedback']} | "
            f"👎 {stats['negative_feedback']}"
        )
    except Exception as e:
        st.warning(f"No se pudieron cargar las estadísticas desde la API: {e}")

    st.divider()
    st.subheader("Resultados de Evaluación Automática (Vector vs. Hybrid)")

    if EVAL_RESULTS_PATH.exists():
        with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        rows = []
        for m_name in ("vector", "hybrid"):
            if m_name in eval_data:
                r = eval_data[m_name]
                rows.append(
                    {
                        "Modo": m_name.upper(),
                        "Hit Rate@K (%)": round(r["hit_rate"] * 100, 1),
                        "MRR": r["mrr"],
                        "Latencia avg (ms)": r["avg_latency_ms"],
                        "Preguntas": r["total_questions"],
                    }
                )

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Hit Rate@K (%)**")
            st.bar_chart(df.set_index("Modo")["Hit Rate@K (%)"])
        with col_b:
            st.markdown("**MRR (Mean Reciprocal Rank)**")
            st.bar_chart(df.set_index("Modo")["MRR"])

        with st.expander("Ver detalle por pregunta (modo hybrid)"):
            if "hybrid" in eval_data:
                df_det = pd.DataFrame(eval_data["hybrid"]["details"])
                st.dataframe(df_det, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Todavía no existe `data/eval_results.json`. Corré `python scripts/eval.py` para generarlo."
        )