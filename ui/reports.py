"""Reports page: export CSV/JSON evaluation results and render summary charts."""

import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config.settings import settings
from ui.state import get_latest_evaluation


def render_reports() -> None:
    st.title("Evaluation Reports & Exports")
    st.caption("Download structured CSV/JSON evaluation reports and view summary visualizations.")

    report = get_latest_evaluation()
    if not report:
        st.info("No evaluation report found. Run **Generation Evaluation** first.")
        return

    ret = report.get("retrieval_summary", {})
    gen = report.get("generation_summary", {})
    fail = report.get("failure_summary", {})

    st.subheader("Executive Summary")
    st.markdown(
        f"""
        - **Evaluation Timestamp (UTC):** `{report.get('timestamp_utc', 'N/A')}`
        - **Top-K:** `{report.get('top_k', 3)}` | **Generator Model:** `{report.get('generator_model', 'N/A')}`
        - **Retrieval:** Precision@K = `{ret.get('avg_precision_at_k', 0):.3f}`, Recall@K = `{ret.get('avg_recall_at_k', 0):.3f}`, MRR = `{ret.get('mrr', 0):.3f}`
        - **Generation:** Faithfulness = `{gen.get('avg_faithfulness', 0):.3f}`, Context Relevance = `{gen.get('avg_context_relevance', 0):.3f}`, Answer Correctness = `{gen.get('avg_answer_correctness', 0):.3f}`, Hallucination Rate = `{gen.get('hallucination_rate', 0):.1%}`
        - **Pass Rate:** `{fail.get('pass_rate', 0):.1%}` ({fail.get('total_passed', 0)}/{fail.get('total_evaluated', 0)})
        """
    )

    st.divider()
    st.subheader("Download Reports")
    col1, col2, col3 = st.columns(3)

    complete_json = settings.outputs_dir / "complete_evaluation.json"
    json_data = complete_json.read_bytes() if complete_json.exists() else json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
    col1.download_button(
        label="Complete Report (JSON)",
        data=json_data,
        file_name="complete_evaluation.json",
        mime="application/json",
    )

    md_path = settings.outputs_dir / "final_evaluation_report.md"
    if md_path.exists():
        col2.download_button(
            label="Final Report (Markdown)",
            data=md_path.read_bytes(),
            file_name="final_evaluation_report.md",
            mime="text/markdown",
        )

    csv_path = settings.outputs_dir / "latest_evaluation.csv"
    if csv_path.exists():
        col3.download_button(
            label="Combined Results (CSV)",
            data=csv_path.read_bytes(),
            file_name="latest_evaluation.csv",
            mime="text/csv",
        )

    c4, c5, c6 = st.columns(3)
    for col, fname, label in (
        (c4, "retrieval_results.csv", "Retrieval Results (CSV)"),
        (c5, "generation_results.csv", "Generation Results (CSV)"),
        (c6, "failure_analysis.csv", "Failure Analysis (CSV)"),
    ):
        fpath = settings.outputs_dir / fname
        if fpath.exists():
            col.download_button(
                label=label,
                data=fpath.read_bytes(),
                file_name=fname,
                mime="text/csv",
            )

    st.divider()
    st.subheader("Matplotlib Evaluation Summary Chart")
    fig, ax = plt.subplots(figsize=(8, 4))
    names = ["Precision@K", "Recall@K", "MRR", "Faithfulness", "Context Rel.", "Correctness"]
    values = [
        ret.get("avg_precision_at_k", 0.0),
        ret.get("avg_recall_at_k", 0.0),
        ret.get("mrr", 0.0),
        gen.get("avg_faithfulness", 0.0),
        gen.get("avg_context_relevance", 0.0),
        gen.get("avg_answer_correctness", 0.0),
    ]
    bars = ax.bar(names, values, color=["#2b6cb0", "#3182ce", "#63b3ed", "#2f855a", "#38a169", "#68d391"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("RAG Retrieval & Generation Evaluation Summary")
    plt.xticks(rotation=20, ha="right")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
