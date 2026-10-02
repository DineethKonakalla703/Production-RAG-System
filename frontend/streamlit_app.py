"""Streamlit UI for the Production RAG System with Telemetry & Evaluation."""

import os
import json
import httpx
import streamlit as st
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Production RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# API Server URL
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def check_backend_health():
    """Verify connectivity to FastAPI backend."""
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=3.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, {"error": f"Status {resp.status_code}"}
    except Exception as e:
        return False, {"error": str(e)}


# -----------------------------------------------------------------------------
# Sidebar Navigation & System Telemetry Status
# -----------------------------------------------------------------------------

st.sidebar.title("🔍 RAG System Control")
st.sidebar.caption("Hybrid BM25 + Dense RRF + Cross-Encoder Reranker")

is_online, health_info = check_backend_health()

if is_online:
    st.sidebar.success("● Backend API: Connected")
    config_data = health_info.get("config", {})
    st.sidebar.markdown(f"**LLM Provider:** `{config_data.get('llm_provider', 'unknown')}`")
    st.sidebar.markdown(f"**LLM Model:** `{config_data.get('llm_model', 'unknown')}`")
    st.sidebar.markdown(f"**Embedding:** `{config_data.get('embedding_provider', 'unknown')}`")
    st.sidebar.markdown(f"**Indexed Docs:** `{health_info.get('indexed_documents_count', 0)}`")
    st.sidebar.markdown(f"**Total Chunks:** `{health_info.get('total_chunks_count', 0)}`")
else:
    st.sidebar.error("○ Backend API: Offline")
    st.sidebar.warning(
        f"Cannot connect to `{API_BASE_URL}`. Make sure the FastAPI server is running with `uvicorn app.main:app`."
    )

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Observability & Tracing")
if is_online:
    cfg = health_info.get("config", {})
    st.sidebar.markdown(
        f"- **LangSmith:** {'🟢 Enabled' if cfg.get('langsmith_tracing') else '⚪ Inactive (Keyless)'}"
    )
    st.sidebar.markdown(
        f"- **Arize Phoenix:** {'🟢 Enabled' if cfg.get('phoenix_tracing') else '⚪ Inactive'}"
    )
    st.sidebar.markdown("- **Query Audit Trail:** 🟢 Active (Logging every query)")
else:
    st.sidebar.info("Awaiting backend connection to inspect telemetry.")

nav_choice = st.sidebar.radio(
    "Navigation",
    [
        "💬 Question Answering",
        "📁 Document Management",
        "📊 Evaluation Dashboard",
        "📡 Retrieval Audit Logs",
        "⚙️ System Diagnostics",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption("Production RAG System v0.1.0")


# -----------------------------------------------------------------------------
# View 1: Question Answering
# -----------------------------------------------------------------------------
if nav_choice == "💬 Question Answering":
    st.title("💬 Grounded Question Answering")
    st.markdown(
        "Ask questions about your uploaded documents. Powered by **Hybrid BM25 + Dense RRF** and a **Cross-Encoder Re-ranker**."
    )

    if not is_online:
        st.error("Backend API is offline. Please start FastAPI to use Question Answering.")
    else:
        col1, col2 = st.columns([3, 1])
        with col1:
            question_input = st.text_input(
                "Enter your question:",
                placeholder="e.g., What are the disaster recovery RTO and RPO targets?",
            )
        with col2:
            top_k_select = st.slider("Top-k passages:", min_value=1, max_value=8, value=4)

        query_btn = st.button("Submit Question", type="primary")

        if query_btn and question_input:
            with st.spinner("Retrieving evidence (BM25 + Dense RRF + Cross-Encoder) and generating answer..."):
                try:
                    payload = {"question": question_input, "top_k": top_k_select}
                    resp = httpx.post(f"{API_BASE_URL}/query", json=payload, timeout=30.0)

                    if resp.status_code == 200:
                        data = resp.json()
                        st.markdown("### Answer")

                        if data.get("insufficient_context"):
                            st.warning("⚠️ **Insufficient Context Acknowledged**")
                            st.info(data.get("answer"))
                        else:
                            st.success(data.get("answer"))

                        # Performance timing metrics
                        timing = data.get("timing", {})
                        m_col1, m_col2, m_col3 = st.columns(3)
                        m_col1.metric("Retrieval Latency", f"{timing.get('retrieval_ms', 0):.1f} ms")
                        m_col2.metric("Generation Latency", f"{timing.get('llm_generation_ms', 0):.1f} ms")
                        m_col3.metric("Total Latency", f"{timing.get('total_ms', 0):.1f} ms")

                        # Citations Section
                        citations = data.get("citations", [])
                        if citations:
                            st.markdown("#### 📚 Supporting Citations")
                            for cit in citations:
                                with st.expander(
                                    f"Citation [{cit.get('citation_id')}]: {cit.get('filename')} (Relevance: {cit.get('score', 0):.2f})"
                                ):
                                    st.markdown(f"**Chunk Index:** {cit.get('chunk_index')}")
                                    st.markdown(f"**Excerpt:** *\"{cit.get('excerpt')}\"*")

                        # Retrieved Chunks Details
                        chunks = data.get("retrieved_chunks", [])
                        if chunks:
                            with st.expander(f"🔍 Inspect All Re-ranked Candidate Chunks ({len(chunks)})"):
                                for i, chunk in enumerate(chunks, 1):
                                    st.markdown(
                                        f"**Passage {i}** — `{chunk.get('filename')}` | "
                                        f"Re-rank Score: `{chunk.get('score'):.4f}`"
                                    )
                                    st.code(chunk.get("content"), language="markdown")
                                    st.divider()

                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Failed to execute query: {ex}")


# -----------------------------------------------------------------------------
# View 2: Document Management
# -----------------------------------------------------------------------------
elif nav_choice == "📁 Document Management":
    st.title("📁 Document Management")
    st.markdown("Upload and manage documents indexed in ChromaDB and the BM25 lexical corpus.")

    if not is_online:
        st.error("Backend API is offline. Please start FastAPI to manage documents.")
    else:
        tab_upload, tab_sample, tab_list = st.tabs(["Upload New File", "Ingest Full Benchmark Corpus", "Indexed Documents"])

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
                            data_form = {
                                "chunk_size": str(custom_chunk_size),
                                "chunk_overlap": str(custom_chunk_overlap),
                            }
                            resp = httpx.post(
                                f"{API_BASE_URL}/documents/upload",
                                files=files,
                                data=data_form,
                                timeout=60.0,
                            )
                            if resp.status_code == 201:
                                res_json = resp.json()
                                st.success(
                                    f"✅ Successfully indexed '{res_json.get('filename')}' into "
                                    f"{res_json.get('total_chunks')} chunks (Doc ID: `{res_json.get('document_id')}`)."
                                )
                                st.rerun()
                            else:
                                st.error(f"Upload failed ({resp.status_code}): {resp.text}")
                        except Exception as ex:
                            st.error(f"Upload error: {ex}")

        with tab_sample:
            st.subheader("Load Full Evaluation Benchmark Corpus (3 Documents)")
            st.markdown(
                "Ingest the complete architectural ground truth:\n"
                "1. `acme_platform_architecture.md` (System components, disaster recovery, database & cache tiers)\n"
                "2. `incident_response_playbook.txt` (SEV-1/2/3 SLAs, Incident Commander protocol, post-mortems)\n"
                "3. `api_security_standards.md` (TLS 1.3, AES-256-GCM, rate limits, CORS, vulnerability remediation)"
            )
            if st.button("Load All 3 Benchmark Documents"):
                sample_files = [
                    ("data/sample_documents/acme_platform_architecture.md", "acme_platform_architecture.md"),
                    ("data/sample_documents/incident_response_playbook.txt", "incident_response_playbook.txt"),
                    ("data/sample_documents/api_security_standards.md", "api_security_standards.md"),
                ]
                with st.spinner("Ingesting benchmark documents..."):
                    loaded_count = 0
                    for path, name in sample_files:
                        if os.path.exists(path):
                            with open(path, "rb") as f:
                                b = f.read()
                            files = {"file": (name, b, "text/plain")}
                            r = httpx.post(f"{API_BASE_URL}/documents/upload", files=files, timeout=30.0)
                            if r.status_code == 201:
                                loaded_count += 1
                    st.success(f"Successfully ingested {loaded_count} benchmark documents into ChromaDB & BM25!")
                    st.rerun()

        with tab_list:
            st.subheader("Currently Indexed Documents")
            try:
                resp = httpx.get(f"{API_BASE_URL}/documents", timeout=5.0)
                if resp.status_code == 200:
                    doc_data = resp.json()
                    docs = doc_data.get("documents", [])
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
                                    del_key = f"del_{d.get('document_id')}"
                                    if st.button("🗑️ Delete", key=del_key):
                                        del_resp = httpx.delete(
                                            f"{API_BASE_URL}/documents/{d.get('document_id')}",
                                            timeout=10.0,
                                        )
                                        if del_resp.status_code == 200:
                                            st.success(f"Deleted {d.get('filename')}")
                                            st.rerun()
                                        else:
                                            st.error(f"Failed to delete: {del_resp.text}")
                else:
                    st.error(f"Failed to fetch documents: {resp.text}")
            except Exception as ex:
                st.error(f"Error fetching document list: {ex}")


# -----------------------------------------------------------------------------
# View 3: Evaluation Dashboard
# -----------------------------------------------------------------------------
elif nav_choice == "📊 Evaluation Dashboard":
    st.title("📊 Advanced RAG Evaluation & Benchmarking Dashboard")
    st.markdown(
        "Automated benchmark across 60 ground-truth questions probing failure modes. Features **Exact Match** for factual answers, "
        "**LLM-as-a-Judge** for open-ended synthesis, and full **RAGAS** scorecards."
    )

    if not is_online:
        st.error("Backend API is offline. Please start FastAPI to run evaluations.")
    else:
        eval_action_col1, eval_action_col2 = st.columns([2, 1])
        with eval_action_col1:
            st.markdown("Runs evaluation harness across all 60 test questions in `data/evaluation/dataset.json`.")
        with eval_action_col2:
            run_eval_btn = st.button("🚀 Run 60-Item Evaluation Benchmark", type="primary")

        if run_eval_btn:
            with st.spinner("Executing evaluation pipeline and scoring outputs automatically..."):
                try:
                    resp = httpx.post(f"{API_BASE_URL}/evaluation/run", json={}, timeout=120.0)
                    if resp.status_code == 200:
                        st.success("Evaluation completed successfully!")
                        st.session_state["latest_eval"] = resp.json()
                    else:
                        st.error(f"Evaluation failed ({resp.status_code}): {resp.text}")
                except Exception as ex:
                    st.error(f"Error triggering evaluation: {ex}")

        # Display results
        eval_runs_resp = httpx.get(f"{API_BASE_URL}/evaluation/results", timeout=5.0)
        saved_runs = eval_runs_resp.json() if eval_runs_resp.status_code == 200 else []

        if not saved_runs and "latest_eval" not in st.session_state:
            st.info("No evaluation runs recorded yet. Click 'Run 60-Item Evaluation Benchmark' to execute.")
        else:
            selected_run = None
            if saved_runs:
                run_options = {
                    f"{r.get('run_id')} ({r.get('timestamp')[:19]}) - {r.get('total_examples')} samples": r
                    for r in saved_runs
                }
                selected_run_label = st.selectbox("Select Evaluation Run:", list(run_options.keys()))
                selected_run = run_options[selected_run_label]
            elif "latest_eval" in st.session_state:
                selected_run = st.session_state["latest_eval"]

            if selected_run:
                summary = selected_run.get("summary_metrics", {})
                st.subheader(f"Summary Scorecard — Run `{selected_run.get('run_id')}`")

                # Section 1: Dual Scoring
                st.markdown("#### ⚖️ Dual Scoring Engine (Exact Match vs LLM-as-Judge)")
                d_c1, d_c2 = st.columns(2)
                d_c1.metric("Exact Match (Factual Questions)", f"{summary.get('avg_exact_match', 0):.2%}")
                d_c2.metric("LLM-as-Judge (Open-Ended Questions)", f"{summary.get('avg_llm_judge_score', 0):.2%}")

                # Section 2: RAGAS Metrics
                st.markdown("#### 📐 RAGAS Metrics Scorecard")
                rg_c1, rg_c2, rg_c3, rg_c4 = st.columns(4)
                rg_c1.metric("Faithfulness", f"{summary.get('ragas_faithfulness', 0):.2%}")
                rg_c2.metric("Answer Relevance", f"{summary.get('ragas_answer_relevance', 0):.2%}")
                rg_c3.metric("Context Precision", f"{summary.get('ragas_context_precision', 0):.2%}")
                rg_c4.metric("Context Recall", f"{summary.get('ragas_context_recall', 0):.2%}")

                # Section 3: Retrieval Metrics
                st.markdown("#### 🎯 Multi-Stage Retrieval Performance")
                r_c1, r_c2, r_c3 = st.columns(3)
                r_c1.metric("Precision@k", f"{summary.get('precision_at_k', 0):.2%}")
                r_c2.metric("Recall@k", f"{summary.get('recall_at_k', 0):.2%}")
                r_c3.metric("Mean Reciprocal Rank (MRR)", f"{summary.get('mrr', 0):.4f}")

                # Section 4: Operational & Reliability
                st.markdown("#### ⏱️ Latency & Integrity")
                l_c1, l_c2, l_c3, l_c4 = st.columns(4)
                l_c1.metric("Insufficient-Context Accuracy", f"{summary.get('insufficient_context_accuracy', 0):.2%}")
                l_c2.metric("Citation Correctness", f"{summary.get('citation_correctness', 0):.2%}")
                l_c3.metric("Avg Total Latency", f"{summary.get('avg_total_ms', 0):.1f} ms")
                l_c4.metric("Error Rate", f"{summary.get('error_rate', 0):.2%}")

                # Sample Breakdown
                st.markdown("---")
                st.subheader("📋 Sample-by-Sample Inspection")
                samples = selected_run.get("sample_results", [])
                for s in samples:
                    status_emoji = "✅" if s.get("status") == "success" else "❌"
                    q_type = s.get("question_type", "factual")
                    with st.expander(f"{status_emoji} [{s.get('example_id')}] ({q_type.upper()}) {s.get('question')}"):
                        st.markdown(f"**Generated Answer:** {s.get('generated_answer')}")
                        st.markdown(f"**Expected Gold Answer:** {s.get('expected_answer')}")

                        if q_type == "factual":
                            st.info(f"**Exact Match Score:** `{s.get('exact_match_score', 0):.2f}`")
                        else:
                            st.info(f"**LLM-as-Judge Score:** `{s.get('llm_judge_score', 0):.2f}` | **Rationale:** {s.get('judge_rationale')}")

                        sc1, sc2, sc3, sc4 = st.columns(4)
                        sc1.markdown(f"- **RAGAS Faithfulness:** `{s.get('ragas_faithfulness', 0):.2f}`")
                        sc2.markdown(f"- **RAGAS Relevance:** `{s.get('ragas_answer_relevance', 0):.2f}`")
                        sc3.markdown(f"- **RAGAS C-Precision:** `{s.get('ragas_context_precision', 0):.2f}`")
                        sc4.markdown(f"- **RAGAS C-Recall:** `{s.get('ragas_context_recall', 0):.2f}`")


# -----------------------------------------------------------------------------
# View 4: Retrieval Instrumentation & Audit Log
# -----------------------------------------------------------------------------
elif nav_choice == "📡 Retrieval Audit Logs":
    st.title("📡 Retrieval Instrumentation & Query Audit Log")
    st.markdown(
        "Inspect every query, the candidate chunks returned, their similarity scores, and "
        "whether the final synthesized answer **actually used each chunk**."
    )

    if not is_online:
        st.error("Backend API is offline.")
    else:
        try:
            audit_resp = httpx.get(f"{API_BASE_URL}/telemetry/queries", timeout=5.0)
            if audit_resp.status_code == 200:
                audit_logs = audit_resp.json()
                if not audit_logs:
                    st.info("No query audit records found yet. Ask a question in '💬 Question Answering' to populate logs.")
                else:
                    st.markdown(f"**Total Queries Logged:** {len(audit_logs)}")
                    for entry in audit_logs:
                        with st.container(border=True):
                            head_col1, head_col2 = st.columns([3, 1])
                            with head_col1:
                                st.markdown(f"#### ❓ \"{entry.get('query')}\"")
                                st.caption(f"Query ID: `{entry.get('query_id')}` | Timestamp: {entry.get('timestamp')[:19]}")
                            with head_col2:
                                u_rate = entry.get("chunk_utilization_rate", 0.0)
                                st.metric("Chunk Utilization", f"{u_rate:.1%}")

                            st.markdown(f"**Final Answer:** {entry.get('answer_snippet')}")

                            # Table of returned chunks with scores and utilization flag
                            chunks = entry.get("retrieved_chunks", [])
                            if chunks:
                                st.markdown("##### Returned Chunks & Answer Usage Breakdown:")
                                for ch in chunks:
                                    used_badge = "🟢 USED IN ANSWER" if ch.get("used_in_final_answer") else "⚪ UNUSED"
                                    c_col1, c_col2, c_col3 = st.columns([2, 1, 1])
                                    with c_col1:
                                        st.markdown(f"**{ch.get('filename')}** (Chunk {ch.get('chunk_index')})")
                                        st.caption(ch.get("snippet"))
                                    with c_col2:
                                        st.markdown(f"Similarity Score: `{ch.get('similarity_score'):.4f}`")
                                    with c_col3:
                                        st.markdown(f"**Status:** {used_badge}")
                                    st.divider()
            else:
                st.error(f"Failed to fetch audit logs: {audit_resp.text}")
        except Exception as ex:
            st.error(f"Error fetching audit records: {ex}")


# -----------------------------------------------------------------------------
# View 5: System Diagnostics
# -----------------------------------------------------------------------------
elif nav_choice == "⚙️ System Diagnostics":
    st.title("⚙️ System Diagnostics & Observability")
    st.markdown("Monitor application health, storage paths, telemetry hooks, and runtime settings.")

    if not is_online:
        st.error("Backend API is offline.")
    else:
        st.subheader("Health Status")
        st.json(health_info)

        st.subheader("Observability & Architecture Stack")
        st.markdown(
            """
            - **Retrieval Pipeline**: Hybrid BM25 (`rank_bm25`) + Dense Vector Search (`ChromaDB`) + Cross-Encoder Re-ranker (`sentence-transformers`).
            - **Evaluation Engine**: Dual Scoring (Exact Match for Factual + LLM-as-Judge for Open-Ended) + RAGAS Scorecards.
            - **Telemetry**: Query Audit Trail with Chunk Utilization Tracking + Optional LangSmith & Arize Phoenix.
            """
        )
