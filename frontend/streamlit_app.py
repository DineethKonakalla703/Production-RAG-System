"""Streamlit UI for the Production RAG System with Telemetry & Evaluation."""

import os
import pandas as pd
import httpx
import streamlit as st

st.set_page_config(
    page_title="Production RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

if "api_access_token" not in st.session_state:
    st.session_state["api_access_token"] = os.getenv("APP_ACCESS_TOKEN", "")


def _auth_headers() -> dict:
    """Build Authorization header from session/env token without hardcoding secrets."""
    token = (st.session_state.get("api_access_token") or "").strip()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def check_backend_health():
    """Verify server liveness (/health) and fetch authenticated diagnostics (/diagnostics)."""
    try:
        live_resp = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
        if live_resp.status_code != 200:
            return False, False, {"error": f"Liveness status {live_resp.status_code}"}
        diag_resp = httpx.get(f"{API_BASE_URL}/diagnostics", headers=_auth_headers(), timeout=5.0)
        if diag_resp.status_code == 200:
            return True, True, diag_resp.json()
        return True, False, {"auth_error": f"Status {diag_resp.status_code}", "liveness": live_resp.json()}
    except Exception as e:
        return False, False, {"error": str(e)}


# -----------------------------------------------------------------------------
# Sidebar Navigation & System Telemetry Status
# -----------------------------------------------------------------------------

st.sidebar.title("🔍 RAG System Control")
st.sidebar.caption("Unified BM25 + MiniLM Dense RRF + TinyBERT Cross-Encoder")

token_input = st.sidebar.text_input(
    "API Access Token",
    value=st.session_state["api_access_token"],
    type="password",
    help="Set APP_ACCESS_TOKEN in environment or enter it here to unlock authenticated API routes.",
)
if token_input != st.session_state["api_access_token"]:
    st.session_state["api_access_token"] = token_input

is_online, is_authed, health_info = check_backend_health()

if is_online and is_authed:
    st.sidebar.success("● Backend API: Connected & Authenticated")
    cfg = health_info.get("config", {})
    st.sidebar.markdown(f"**Embedding Provider:** `{cfg.get('embedding_provider', 'unknown')}`")
    st.sidebar.markdown(f"**Embedding Model:** `{cfg.get('embedding_model', 'unknown')}` ({cfg.get('embedding_dim', '?')}d)")
    st.sidebar.markdown(f"**Reranker Provider:** `{cfg.get('reranker_provider', 'unknown')}`")
    st.sidebar.markdown(f"**Reranker Model:** `{cfg.get('reranker_model', 'unknown')}`")
    st.sidebar.markdown(f"**LLM Provider:** `{cfg.get('llm_provider', 'unknown')}` (`{cfg.get('llm_model', 'unknown')}`)")
    st.sidebar.markdown(f"**Indexed Docs / Chunks:** `{health_info.get('indexed_documents_count', 0)}` / `{health_info.get('total_chunks_count', 0)}`")
elif is_online and not is_authed:
    st.sidebar.warning("🔒 Backend Online — Authentication Required")
    st.sidebar.info("Enter your `APP_ACCESS_TOKEN` above (or export `APP_ACCESS_TOKEN` before starting Streamlit).")
else:
    st.sidebar.error("○ Backend API: Offline")
    st.sidebar.warning(
        f"Cannot connect to `{API_BASE_URL}`. Start FastAPI with `uvicorn app.main:app`."
    )

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Observability & Retrieval Config")
if is_online and is_authed:
    cfg = health_info.get("config", {})
    st.sidebar.markdown(
        f"- **RRF k / Pool / Top-k:** `{cfg.get('rrf_k', 60)}` / `{cfg.get('retrieval_candidate_pool', 20)}` / `{cfg.get('top_k', 4)}`"
    )
    st.sidebar.markdown(
        f"- **Score Threshold:** `{cfg.get('similarity_score_threshold', 0.05)}`"
    )
    st.sidebar.markdown(
        f"- **LangSmith:** {'🟢 Enabled' if cfg.get('langsmith_tracing') else '⚪ Inactive (Keyless)'}"
    )
    st.sidebar.markdown(
        f"- **Arize Phoenix:** {'🟢 Enabled' if cfg.get('phoenix_tracing') else '⚪ Inactive'}"
    )
else:
    st.sidebar.info("Awaiting backend connection.")

nav_choice = st.sidebar.radio(
    "Navigation",
    [
        "💬 Question Answering",
        "⚖️ Retrieval Strategy Compare",
        "📁 Document Management",
        "📊 Evaluation Dashboard",
        "📡 Retrieval Audit Logs",
        "⚙️ System Diagnostics",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption("Production RAG System v0.2.0")


# -----------------------------------------------------------------------------
# View 1: Question Answering
# -----------------------------------------------------------------------------
if nav_choice == "💬 Question Answering":
    st.title("💬 Grounded Question Answering")
    st.markdown(
        "Ask questions over indexed documents via **Unified BM25 + MiniLM Dense RRF + TinyBERT Cross-Encoder**."
    )

    if not is_online or not is_authed:
        st.error("Backend API is offline or awaiting authentication token in the sidebar.")
    else:
        cfg = health_info.get("config", {})
        if cfg.get("llm_provider") == "mock":
            st.info(
                "ℹ️ **Active LLM Provider: `mock` (`DeterministicMockLLM`)** — Extractive offline testing mode. "
                "Configure `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env` for generative LLM responses."
            )

        col1, col2 = st.columns([3, 1])
        with col1:
            question_input = st.text_input(
                "Enter your question:",
                placeholder="e.g., What are the disaster recovery RTO and RPO targets?",
            )
        with col2:
            top_k_select = st.slider("Top-k passages:", min_value=1, max_value=8, value=4)

        if st.button("Submit Question", type="primary") and question_input:
            with st.spinner("Executing unified retrieval and answer generation..."):
                try:
                    payload = {"question": question_input, "top_k": top_k_select}
                    resp = httpx.post(f"{API_BASE_URL}/query", json=payload, headers=_auth_headers(), timeout=45.0)

                    if resp.status_code == 200:
                        data = resp.json()
                        st.markdown("### Answer")
                        st.caption(
                            f"LLM: `{data.get('llm_provider')}/{data.get('llm_model')}` | "
                            f"Embeddings: `{data.get('embedding_model')}` | "
                            f"Reranker: `{data.get('reranker_model')}`"
                        )

                        if data.get("insufficient_context"):
                            st.warning("⚠️ **Insufficient Context Acknowledged**")
                            st.info(data.get("answer"))
                        else:
                            st.success(data.get("answer"))

                        timing = data.get("timing", {})
                        m_col1, m_col2, m_col3 = st.columns(3)
                        m_col1.metric("Retrieval Latency", f"{timing.get('retrieval_ms', 0):.1f} ms")
                        m_col2.metric("Generation Latency", f"{timing.get('llm_generation_ms', 0):.1f} ms")
                        m_col3.metric("Total Latency", f"{timing.get('total_ms', 0):.1f} ms")

                        citations = data.get("citations", [])
                        if citations:
                            st.markdown("#### 📚 Supporting Citations")
                            for cit in citations:
                                with st.expander(
                                    f"Citation [{cit.get('citation_id')}]: {cit.get('filename')} (Score: {cit.get('score', 0):.2f})"
                                ):
                                    st.markdown(f"**Chunk Index:** {cit.get('chunk_index')}")
                                    st.markdown(f"**Excerpt:** *\"{cit.get('excerpt')}\"*")

                        chunks = data.get("retrieved_chunks", [])
                        if chunks:
                            with st.expander(f"🔍 Inspect All Re-ranked Candidate Chunks ({len(chunks)})"):
                                for i, chunk in enumerate(chunks, 1):
                                    st.markdown(
                                        f"**Passage {i}** — `{chunk.get('filename')}` | "
                                        f"Score: `{chunk.get('score'):.4f}`"
                                    )
                                    st.code(chunk.get("content"), language="markdown")
                                    st.divider()
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Failed to execute query: {ex}")


# -----------------------------------------------------------------------------
# View 2: Retrieval Strategy Comparison
# -----------------------------------------------------------------------------
elif nav_choice == "⚖️ Retrieval Strategy Compare":
    st.title("⚖️ Live Retrieval Strategy Comparison")
    st.markdown(
        "Compare **BM25**, **Dense Vector (MiniLM)**, **Hybrid RRF (k=60)**, and **Hybrid + TinyBERT Reranking** side-by-side using the live application index."
    )

    if not is_online or not is_authed:
        st.error("Backend API is offline or awaiting authentication token in the sidebar.")
    else:
        c1, c2 = st.columns([3, 1])
        with c1:
            cmp_query = st.text_input("Query to compare:", placeholder="e.g., What TLS version is required for external APIs?")
        with c2:
            cmp_k = st.slider("Top-k:", min_value=1, max_value=10, value=4)

        if st.button("Compare Strategies", type="primary") and cmp_query:
            with st.spinner("Running 4 retrieval pipelines..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE_URL}/retrieval/compare",
                        json={"query": cmp_query, "top_k": cmp_k},
                        headers=_auth_headers(),
                        timeout=30.0,
                    )
                    if resp.status_code == 200:
                        cmp = resp.json()
                        summary = cmp.get("summary", {})
                        lat_map = summary.get("latency_comparison_ms", {})

                        lc1, lc2, lc3, lc4 = st.columns(4)
                        lc1.metric("BM25 Latency", f"{lat_map.get('bm25', 0):.2f} ms")
                        lc2.metric("Dense Latency", f"{lat_map.get('dense', 0):.2f} ms")
                        lc3.metric("Hybrid RRF Latency", f"{lat_map.get('hybrid', 0):.2f} ms")
                        lc4.metric("RRF + TinyBERT Latency", f"{lat_map.get('reranked', 0):.2f} ms")

                        st.caption(
                            f"Lexical-Dense Overlap: `{summary.get('lexical_dense_overlap_count', 0)}/{cmp_k}` "
                            f"(`{summary.get('lexical_dense_overlap_pct', 0)}%`)"
                        )

                        cols = st.columns(4)
                        strategies = cmp.get("strategies", {})
                        for col, key in zip(cols, ["bm25", "dense", "hybrid", "reranked"]):
                            strat = strategies.get(key, {})
                            with col:
                                st.markdown(f"#### {strat.get('strategy_name', key)}")
                                for idx, ch in enumerate(strat.get("chunks", []), 1):
                                    st.markdown(f"**#{idx} `{ch.get('filename')}`** (score `{ch.get('score'):.4f}`)")
                                    st.caption(ch.get("content", "")[:160] + "...")
                                    st.divider()
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Comparison failed: {ex}")


# -----------------------------------------------------------------------------
# View 3: Document Management
# -----------------------------------------------------------------------------
elif nav_choice == "📁 Document Management":
    st.title("📁 Document Management")
    st.markdown("Upload and manage documents indexed in ChromaDB (384-d MiniLM) and the synchronized BM25 corpus.")

    if not is_online or not is_authed:
        st.error("Backend API is offline or awaiting authentication token in the sidebar.")
    else:
        tab_upload, tab_sample, tab_list = st.tabs(["Upload New File", "Ingest Sample Corpus", "Indexed Documents"])

        with tab_upload:
            st.subheader("Upload Document")
            uploaded_file = st.file_uploader(
                "Choose a file (PDF, TXT, Markdown)",
                type=["pdf", "txt", "md", "markdown"],
            )
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                custom_chunk_size = st.number_input("Chunk Size (characters)", value=800, min_value=100, max_value=3000)
            with col_c2:
                custom_chunk_overlap = st.number_input("Chunk Overlap (characters)", value=150, min_value=0, max_value=800)

            if st.button("Upload and Ingest", type="primary"):
                if uploaded_file is None:
                    st.warning("Please select a file to upload.")
                else:
                    with st.spinner(f"Ingesting '{uploaded_file.name}'..."):
                        try:
                            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                            data_form = {"chunk_size": str(custom_chunk_size), "chunk_overlap": str(custom_chunk_overlap)}
                            resp = httpx.post(f"{API_BASE_URL}/documents/upload", files=files, data=data_form, headers=_auth_headers(), timeout=60.0)
                            if resp.status_code == 201:
                                res_json = resp.json()
                                st.success(
                                    f"✅ Indexed '{res_json.get('filename')}' into {res_json.get('total_chunks')} chunks "
                                    f"(Doc ID: `{res_json.get('document_id')}`)."
                                )
                                st.rerun()
                            else:
                                st.error(f"Upload failed ({resp.status_code}): {resp.text}")
                        except Exception as ex:
                            st.error(f"Upload error: {ex}")

        with tab_sample:
            st.subheader("Load Sample Documents (3 Documents)")
            if st.button("Load All 3 Sample Documents"):
                sample_files = [
                    ("data/sample_documents/acme_platform_architecture.md", "acme_platform_architecture.md"),
                    ("data/sample_documents/incident_response_playbook.txt", "incident_response_playbook.txt"),
                    ("data/sample_documents/api_security_standards.md", "api_security_standards.md"),
                ]
                with st.spinner("Ingesting sample documents..."):
                    loaded_count = 0
                    for path, name in sample_files:
                        if os.path.exists(path):
                            with open(path, "rb") as f:
                                b = f.read()
                            r = httpx.post(f"{API_BASE_URL}/documents/upload", files={"file": (name, b, "text/plain")}, headers=_auth_headers(), timeout=30.0)
                            if r.status_code == 201:
                                loaded_count += 1
                    st.success(f"Ingested {loaded_count} sample documents into ChromaDB & BM25.")
                    st.rerun()

        with tab_list:
            st.subheader("Currently Indexed Documents")
            try:
                resp = httpx.get(f"{API_BASE_URL}/documents", headers=_auth_headers(), timeout=5.0)
                if resp.status_code == 200:
                    docs = resp.json().get("documents", [])
                    st.markdown(f"**Total Documents:** {len(docs)}")
                    if not docs:
                        st.info("No documents are currently indexed.")
                    else:
                        for d in docs:
                            with st.container(border=True):
                                c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                                with c1:
                                    st.markdown(f"**{d.get('filename')}**")
                                    st.caption(f"ID: `{d.get('document_id')}` | Added: {d.get('created_at')[:19]}")
                                with c2:
                                    st.markdown(f"Type: `{d.get('file_type')}`")
                                with c3:
                                    st.markdown(f"Chunks: `{d.get('total_chunks')}`")
                                with c4:
                                    if st.button("🗑️ Delete", key=f"del_{d.get('document_id')}"):
                                        del_resp = httpx.delete(f"{API_BASE_URL}/documents/{d.get('document_id')}", headers=_auth_headers(), timeout=10.0)
                                        if del_resp.status_code == 200:
                                            st.rerun()
                                        else:
                                            st.error(f"Failed to delete: {del_resp.text}")
                else:
                    st.error(f"Failed to fetch documents: {resp.text}")
            except Exception as ex:
                st.error(f"Error fetching document list: {ex}")


# -----------------------------------------------------------------------------
# View 4: Evaluation Dashboard
# -----------------------------------------------------------------------------
elif nav_choice == "📊 Evaluation Dashboard":
    st.title("📊 Evaluation & Benchmark Dashboard")
    st.markdown(
        "This dashboard strictly separates **(A) Retrieval-Only SQuAD v2.0 Benchmarks** from "
        "**(B) End-to-End Application QA Evaluations**."
    )

    if not is_online or not is_authed:
        st.error("Backend API is offline or awaiting authentication token in the sidebar.")
    else:
        tab_ret_bench, tab_e2e = st.tabs([
            "🎯 Retrieval-Only Benchmark (SQuAD v2.0)",
            "🧪 End-to-End App QA Runs (60-Item Suite)",
        ])

        # --- Tab A: Retrieval-Only Benchmark ---
        with tab_ret_bench:
            st.subheader("Unified Retrieval-Only Benchmarks (No Answer Generation)")
            st.caption(
                "Measured via unified `app.services` components (`all-MiniLM-L6-v2` 384-d + ChromaDB + BM25 + RRF k=60 + `ms-marco-TinyBERT-L-2-v2`)."
            )
            try:
                bench_resp = httpx.get(f"{API_BASE_URL}/benchmarks/squad", headers=_auth_headers(), timeout=10.0)
                if bench_resp.status_code == 200 and bench_resp.json().get("available"):
                    bdata = bench_resp.json()["benchmarks"]
                    selected_scale = st.selectbox(
                        "Select Benchmark Dataset:",
                        list(bdata.keys()),
                        format_func=lambda k: {
                            "small_1k": "SQuAD v2.0 Dev — 1,000 Passages (80 Answerable + 20 Unanswerable)",
                            "medium_5k": "SQuAD v2.0 Train — 5,000 Passages (500 Answerable + 100 Unanswerable)",
                        }.get(k, k),
                    )
                    scale_obj = bdata[selected_scale]
                    manifest = scale_obj.get("manifest", {})
                    rows = scale_obj.get("summary_rows", [])

                    if manifest:
                        m_corp = manifest.get("corpus_statistics", {})
                        m_q = manifest.get("query_statistics", {})
                        m_models = manifest.get("neural_models", {})
                        mc1, mc2, mc3, mc4 = st.columns(4)
                        mc1.metric("Passages Indexed", f"{m_corp.get('total_passages', 'N/A')}")
                        mc2.metric("Answerable / Unanswerable", f"{m_q.get('answerable_queries', 0)} / {m_q.get('unanswerable_queries', 0)}")
                        mc3.metric("Embedding Model", m_models.get("embedding_model", "N/A").split("/")[-1])
                        mc4.metric("Reranker Model", m_models.get("cross_encoder_model", "N/A").split("/")[-1])

                    if rows:
                        df_rows = pd.DataFrame(rows)
                        top_row = rows[-1]
                        rc1, rc2, rc3, rc4, rc5 = st.columns(5)
                        rc1.metric("Full Pipeline P@1", f"{float(top_row.get('precision_at_1', 0)):.2%}")
                        rc2.metric("Full Pipeline Hit@5", f"{float(top_row.get('hit_rate_at_5', 0)):.2%}")
                        rc3.metric("Full Pipeline MRR@10", f"{float(top_row.get('mrr_at_10_primary', 0)):.4f}")
                        rc4.metric("Median (P50) Latency", f"{float(top_row.get('p50_warm_latency_ms', 0)):.2f} ms")
                        rc5.metric("P95 Latency", f"{float(top_row.get('p95_warm_latency_ms', 0)):.2f} ms")

                        st.markdown("#### Five-Configuration Retrieval Comparison")
                        st.dataframe(df_rows, use_container_width=True)

                    abs_rows = scale_obj.get("abstention_rows", [])
                    if abs_rows:
                        st.markdown("#### Unanswerable Query Abstention Analysis (Evaluated Separately)")
                        st.dataframe(pd.DataFrame(abs_rows), use_container_width=True)
                else:
                    st.info("No saved SQuAD retrieval benchmark CSVs found in `large_scale_rag_evaluation/`.")
            except Exception as ex:
                st.error(f"Error loading SQuAD benchmark data: {ex}")

        # --- Tab B: End-to-End QA Runs ---
        with tab_e2e:
            st.subheader("End-to-End Application QA Suite (`data/evaluation/dataset.json`)")
            cfg = health_info.get("config", {})
            st.warning(
                f"Active Answer Generation Provider: **`{cfg.get('llm_provider')}`** (`{cfg.get('llm_model')}`). "
                "When `mock` is active, open-ended & faithfulness metrics reflect **custom lexical/token-overlap heuristics**, NOT external RAGAS or real LLM evaluations."
            )

            if st.button("🚀 Run End-to-End App QA Evaluation", type="primary"):
                with st.spinner("Executing end-to-end QA suite..."):
                    try:
                        resp = httpx.post(f"{API_BASE_URL}/evaluation/run", json={}, headers=_auth_headers(), timeout=180.0)
                        if resp.status_code == 200:
                            st.success("Evaluation run completed!")
                            st.session_state["latest_eval"] = resp.json()
                        else:
                            st.error(f"Evaluation failed ({resp.status_code}): {resp.text}")
                    except Exception as ex:
                        st.error(f"Error triggering evaluation: {ex}")

            eval_runs_resp = httpx.get(f"{API_BASE_URL}/evaluation/results", headers=_auth_headers(), timeout=5.0)
            saved_runs = eval_runs_resp.json() if eval_runs_resp.status_code == 200 else []

            if not saved_runs and "latest_eval" not in st.session_state:
                st.info("No end-to-end evaluation runs recorded yet.")
            else:
                selected_run = None
                if saved_runs:
                    run_options = {
                        f"{r.get('run_id')} ({r.get('timestamp')[:19]}) — {r.get('llm_provider', 'legacy-mock')} / {r.get('evaluation_mode', 'legacy')}": r
                        for r in saved_runs
                    }
                    selected_run_label = st.selectbox("Select Evaluation Run:", list(run_options.keys()))
                    selected_run = run_options[selected_run_label]
                elif "latest_eval" in st.session_state:
                    selected_run = st.session_state["latest_eval"]

                if selected_run:
                    summary = selected_run.get("summary_metrics", {})
                    st.markdown(
                        f"**Run Mode:** `{selected_run.get('evaluation_mode', 'legacy_historical')}` | "
                        f"**LLM:** `{selected_run.get('llm_provider', 'mock')}` | "
                        f"**Embeddings:** `{selected_run.get('embedding_model', 'legacy-128d-mock')}`"
                    )

                    st.markdown("#### ⚖️ End-to-End QA & Dual Scoring")
                    d_c1, d_c2 = st.columns(2)
                    d_c1.metric("Exact Match (Factual)", f"{summary.get('avg_exact_match', 0):.2%}")
                    oe_val = summary.get("avg_open_ended_score", summary.get("avg_llm_judge_score", 0))
                    d_c2.metric("Open-Ended Score (LLM Judge / Lexical Heuristic)", f"{oe_val:.2%}")

                    st.markdown("#### 📐 Custom Lexical Heuristics (Internal Overlap Rules — Not Official RAGAS)")
                    h_c1, h_c2, h_c3, h_c4 = st.columns(4)
                    h_c1.metric(
                        "Heuristic Faithfulness",
                        f"{summary.get('heuristic_faithfulness', summary.get('ragas_faithfulness', 0)):.2%}",
                    )
                    h_c2.metric(
                        "Heuristic Answer Relevance",
                        f"{summary.get('heuristic_answer_relevance', summary.get('ragas_answer_relevance', 0)):.2%}",
                    )
                    h_c3.metric(
                        "Heuristic Context Precision",
                        f"{summary.get('heuristic_context_precision', summary.get('ragas_context_precision', 0)):.2%}",
                    )
                    h_c4.metric(
                        "Heuristic Context Recall",
                        f"{summary.get('heuristic_context_recall', summary.get('ragas_context_recall', 0)):.2%}",
                    )

                    st.markdown("#### 🎯 Retrieval & Operational Metrics (Sample-Doc Suite)")
                    r_c1, r_c2, r_c3, r_c4 = st.columns(4)
                    r_c1.metric("Doc/Passage Precision@k", f"{summary.get('precision_at_k', 0):.2%}")
                    r_c2.metric("Doc/Passage Hit Recall@k", f"{summary.get('recall_at_k', 0):.2%}")
                    r_c3.metric("MRR", f"{summary.get('mrr', 0):.4f}")
                    r_c4.metric("Avg Total Latency", f"{summary.get('avg_total_ms', 0):.1f} ms")

                    st.markdown("---")
                    st.subheader("📋 Sample-by-Sample Inspection")
                    for s in selected_run.get("sample_results", []):
                        status_emoji = "✅" if s.get("status") == "success" else "❌"
                        q_type = s.get("question_type", "factual")
                        with st.expander(f"{status_emoji} [{s.get('example_id')}] ({q_type.upper()}) {s.get('question')}"):
                            st.markdown(f"**Generated Answer:** {s.get('generated_answer')}")
                            st.markdown(f"**Expected Answer:** {s.get('expected_answer')}")
                            if q_type == "factual":
                                st.info(f"**Exact Match:** `{s.get('exact_match_score', 0):.2f}`")
                            else:
                                oe_s = s.get("open_ended_score", s.get("llm_judge_score", 0))
                                st.info(f"**Open-Ended Score:** `{oe_s:.2f}` | **Rationale:** {s.get('judge_rationale')}")


# -----------------------------------------------------------------------------
# View 5: Retrieval Instrumentation & Audit Log
# -----------------------------------------------------------------------------
elif nav_choice == "📡 Retrieval Audit Logs":
    st.title("📡 Retrieval Instrumentation & Query Audit Log")
    st.markdown("Inspect every query, provider active at execution time, returned chunk scores, and usage tracking.")

    if not is_online or not is_authed:
        st.error("Backend API is offline or awaiting authentication token in the sidebar.")
    else:
        try:
            audit_resp = httpx.get(f"{API_BASE_URL}/telemetry/queries", headers=_auth_headers(), timeout=5.0)
            if audit_resp.status_code == 200:
                audit_logs = audit_resp.json()
                if not audit_logs:
                    st.info("No query audit records found yet.")
                else:
                    st.markdown(f"**Total Queries Logged:** {len(audit_logs)}")
                    for entry in audit_logs:
                        with st.container(border=True):
                            head_col1, head_col2 = st.columns([3, 1])
                            with head_col1:
                                st.markdown(f"#### ❓ \"{entry.get('query')}\"")
                                pinfo = entry.get("provider_info", {})
                                st.caption(
                                    f"Query ID: `{entry.get('query_id')}` | Timestamp: {entry.get('timestamp')[:19]} | "
                                    f"LLM: `{pinfo.get('llm_provider', 'n/a')}` | Embed: `{pinfo.get('embedding_model', 'n/a')}`"
                                )
                            with head_col2:
                                st.metric("Chunk Utilization", f"{entry.get('chunk_utilization_rate', 0.0):.1%}")

                            st.markdown(f"**Final Answer:** {entry.get('answer_snippet')}")
                            for ch in entry.get("retrieved_chunks", []):
                                used_badge = "🟢 USED IN ANSWER" if ch.get("used_in_final_answer") else "⚪ UNUSED"
                                c1, c2, c3 = st.columns([2, 1, 1])
                                with c1:
                                    st.markdown(f"**{ch.get('filename')}** (Chunk {ch.get('chunk_index')})")
                                    st.caption(ch.get("snippet"))
                                with c2:
                                    st.markdown(f"Score: `{ch.get('similarity_score'):.4f}`")
                                with c3:
                                    st.markdown(f"**Status:** {used_badge}")
                                st.divider()
            else:
                st.error(f"Failed to fetch audit logs: {audit_resp.text}")
        except Exception as ex:
            st.error(f"Error fetching audit records: {ex}")


# -----------------------------------------------------------------------------
# View 6: System Diagnostics
# -----------------------------------------------------------------------------
elif nav_choice == "⚙️ System Diagnostics":
    st.title("⚙️ System Diagnostics & Runtime Configuration")
    st.markdown("Monitor active models, retrieval hyperparameters, storage counts, and telemetry integrations.")

    if not is_online or not is_authed:
        st.error("Backend API is offline or awaiting authentication token in the sidebar.")
    else:
        st.subheader("Active Configuration & Diagnostics (`/diagnostics`)")
        st.json(health_info)
