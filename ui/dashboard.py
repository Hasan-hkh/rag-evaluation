"""Dashboard overview page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.state import (
    get_indexed_documents,
    get_latest_evaluation,
    get_test_questions_count,
    get_vector_store,
)


def render_dashboard() -> None:
    st.title("RAG System & Evaluation Dashboard")
    st.caption(
        "Overview of indexed knowledge base, retrieval performance, generation quality, and failure attribution."
    )

    docs = get_indexed_documents()
    store = get_vector_store()
    total_questions = get_test_questions_count()
    report = get_latest_evaluation()

    # Row 1: Knowledge Base & Dataset Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Indexed Documents", len(docs))
    col2.metric("Indexed Chunks", store.total_chunks)
    col3.metric("Test Questions", total_questions)
    col4.metric("Vector Store Status", "Ready" if store.is_ready() else "Not Built")

    st.divider()

    if not report:
        st.info(
            "No evaluation results found yet. Go to **Retrieval Evaluation** or **Generation Evaluation** "
            "to run the benchmark suite, or run `python -m src.evaluation.evaluation_runner`."
        )
        return

    ret = report.get("retrieval_summary", {})
    gen = report.get("generation_summary", {})
    fail = report.get("failure_summary", {})

    # Row 2: Retrieval Metrics
    st.subheader(f"Retrieval Metrics (Top-K = {ret.get('k', report.get('top_k', 3))})")
    r1, r2, r3 = st.columns(3)
    r1.metric("Average Precision@K", f"{ret.get('avg_precision_at_k', 0.0):.3f}")
    r2.metric("Average Recall@K", f"{ret.get('avg_recall_at_k', 0.0):.3f}")
    r3.metric("MRR", f"{ret.get('mrr', 0.0):.3f}")

    # Row 3: Generation Metrics
    st.subheader("Generation Metrics (Automated Estimates)")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Average Faithfulness", f"{gen.get('avg_faithfulness', 0.0):.3f}")
    g2.metric("Average Context Relevance", f"{gen.get('avg_context_relevance', 0.0):.3f}")
    g3.metric("Answer Correctness", f"{gen.get('avg_answer_correctness', 0.0):.3f}")
    g4.metric("Hallucination Rate", f"{gen.get('hallucination_rate', 0.0):.1%}")

    st.divider()

    # Charts
    c_left, c_right = st.columns(2)

    with c_left:
        metrics_df = pd.DataFrame(
            {
                "Metric": [
                    "Precision@K",
                    "Recall@K",
                    "MRR",
                    "Faithfulness",
                    "Context Relevance",
                    "Answer Correctness",
                ],
                "Score": [
                    ret.get("avg_precision_at_k", 0.0),
                    ret.get("avg_recall_at_k", 0.0),
                    ret.get("mrr", 0.0),
                    gen.get("avg_faithfulness", 0.0),
                    gen.get("avg_context_relevance", 0.0),
                    gen.get("avg_answer_correctness", 0.0),
                ],
            }
        )
        fig = px.bar(
            metrics_df,
            x="Metric",
            y="Score",
            range_y=[0, 1.05],
            color="Metric",
            title="Overall RAG Evaluation Scores",
        )
        fig.update_layout(showlegend=False, xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    with c_right:
        by_attr = fail.get("by_attribution", {})
        if by_attr:
            attr_df = pd.DataFrame(
                {"Attribution": list(by_attr.keys()), "Count": list(by_attr.values())}
            )
            fig2 = px.pie(
                attr_df,
                names="Attribution",
                values="Count",
                title="Failure Attribution Breakdown (NONE = Passed)",
            )
            st.plotly_chart(fig2, use_container_width=True)
