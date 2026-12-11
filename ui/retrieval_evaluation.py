"""Retrieval Evaluation page: Precision@K, Recall@K, MRR, and ranking inspection."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation.evaluation_runner import EvaluationRunner
from ui.state import get_retriever, get_vector_store


def render_retrieval_evaluation() -> None:
    st.title("Retrieval Evaluation")
    st.caption("Evaluate Precision@K, Recall@K, MRR, and document-level retrieval rankings.")

    store = get_vector_store()
    if not store.is_ready():
        st.warning("Vector store is not ready. Please rebuild the index in **Document Management** first.")
        return

    k_choice = st.selectbox("Select Top-K", options=[1, 3, 5], index=1)
    run_btn = st.button("Run Retrieval Evaluation", type="primary")

    if run_btn:
        runner = EvaluationRunner(retriever=get_retriever())
        with st.spinner(f"Evaluating retrieval at K={k_choice}..."):
            ret_report = runner.run_retrieval_evaluation(k=k_choice)
        st.session_state["retrieval_eval_report"] = ret_report

    ret_report = st.session_state.get("retrieval_eval_report")
    if not ret_report:
        st.info("Click **Run Retrieval Evaluation** to evaluate the retrieval ground-truth dataset.")
        return

    summary = ret_report["summary"]
    per_q = ret_report["per_question"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Precision@{summary['k']}", f"{summary['avg_precision_at_k']:.3f}")
    c2.metric(f"Recall@{summary['k']}", f"{summary['avg_recall_at_k']:.3f}")
    c3.metric("MRR", f"{summary['mrr']:.3f}")
    c4.metric("Questions w/ Ground Truth", f"{summary['questions_with_relevant_docs']}/{summary['total_questions']}")

    df = pd.DataFrame(
        [
            {
                "ID": r["question_id"],
                "Scenario": r["scenario_type"],
                "Precision@K": r["precision_at_k"],
                "Recall@K": r["recall_at_k"],
                "RR": r["reciprocal_rank"],
                "Retrieved Docs": ", ".join(r["retrieved_doc_ids"]),
                "Expected Docs": ", ".join(r["expected_relevant_doc_ids"]),
                "Relevant Retrieved": ", ".join(r["relevant_retrieved_doc_ids"]),
                "Missing Docs": ", ".join(r["missing_relevant_doc_ids"]),
            }
            for r in per_q
        ]
    )

    st.subheader("Per-Question Retrieval Breakdown")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Chart by scenario
    gt_df = df[df["Expected Docs"] != ""]
    if not gt_df.empty:
        grouped = gt_df.groupby("Scenario")[["Precision@K", "Recall@K", "RR"]].mean().reset_index()
        melted = grouped.melt(id_vars="Scenario", var_name="Metric", value_name="Score")
        fig = px.bar(
            melted,
            x="Scenario",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1.05],
            title=f"Retrieval Metrics by Scenario (K={summary['k']})",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Detailed ranking expander
    with st.expander("Inspect Chunk-Level Retrieval Rankings"):
        for r in per_q:
            st.markdown(f"**{r['question_id']}** ({r['scenario_type']}): {r['question']}")
            if r["retrieval_ranking"]:
                st.dataframe(pd.DataFrame(r["retrieval_ranking"]), use_container_width=True, hide_index=True)
