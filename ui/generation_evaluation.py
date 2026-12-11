"""Generation Evaluation page: Faithfulness, Context Relevance, Answer Correctness, Hallucination Rate."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation.evaluation_runner import EvaluationRunner
from src.evaluation.generation_metrics import GenerationEvaluator
from src.generation.llm_generator import LLMGenerator
from ui.state import get_latest_evaluation, get_retriever, get_vector_store


def render_generation_evaluation(selected_model: str) -> None:
    st.title("Generation Evaluation")
    st.caption(
        "Evaluate Faithfulness, Context Relevance, Answer Correctness, and Hallucination Rate across all 4 test scenarios."
    )

    store = get_vector_store()
    if not store.is_ready():
        st.warning("Vector store is not ready. Please rebuild the index in **Document Management** first.")
        return

    c1, c2 = st.columns(2)
    top_k = c1.selectbox("Top-K for Evaluation", options=[1, 3, 5], index=1)
    use_llm_judge = c2.checkbox(
        "Use Local Ollama LLM-as-a-Judge (falls back transparently to heuristics if unavailable)",
        value=True,
    )

    if st.button("Run Full RAG Evaluation Suite", type="primary"):
        runner = EvaluationRunner(
            retriever=get_retriever(),
            generator=LLMGenerator(model_name=selected_model),
            generation_evaluator=GenerationEvaluator(
                use_llm_judge=use_llm_judge,
                judge_model=selected_model,
            ),
        )
        with st.spinner("Running full RAG evaluation across all test questions..."):
            report = runner.run_full_evaluation(k=top_k, save_outputs=True)
        st.session_state["latest_evaluation"] = report
        st.success("Full evaluation completed and saved to outputs/evaluation_results/.")

    report = get_latest_evaluation()
    if not report:
        st.info("Click **Run Full RAG Evaluation Suite** to evaluate all test questions.")
        return

    gen = report.get("generation_summary", {})
    st.info(
        f"**Evaluation Provenance:** Automated estimates "
        f"(LLM Judge: {gen.get('llm_judge_count', 0)}, "
        f"Heuristic Fallback: {gen.get('heuristic_fallback_count', 0)}). "
        "Automated scores are distinct from human-verified ground truth."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Avg Faithfulness", f"{gen.get('avg_faithfulness', 0.0):.3f}")
    m2.metric("Avg Context Relevance", f"{gen.get('avg_context_relevance', 0.0):.3f}")
    m3.metric("Avg Answer Correctness", f"{gen.get('avg_answer_correctness', 0.0):.3f}")
    m4.metric("Hallucination Rate", f"{gen.get('hallucination_rate', 0.0):.1%}")

    rows = []
    for rec in report.get("results", []):
        g = rec["generation"]
        rows.append(
            {
                "ID": rec["question_id"],
                "Scenario": rec["scenario_type"],
                "Faithfulness": g["faithfulness"],
                "Context Rel.": g["context_relevance"],
                "Correctness": g["answer_correctness"],
                "Hallucination": g["has_hallucination"],
                "Method": g["evaluation_method"],
                "Human Verified": g["human_verified"],
            }
        )
    df = pd.DataFrame(rows)
    st.subheader("Question-Level Generation Metrics")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Chart by scenario
    grouped = df.groupby("Scenario")[["Faithfulness", "Context Rel.", "Correctness"]].mean().reset_index()
    melted = grouped.melt(id_vars="Scenario", var_name="Metric", value_name="Score")
    fig = px.bar(
        melted,
        x="Scenario",
        y="Score",
        color="Metric",
        barmode="group",
        range_y=[0, 1.05],
        title="Generation Quality by Scenario Type",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Inspect Individual Answers & Judge Rationales"):
        for rec in report.get("results", []):
            g = rec["generation"]
            st.markdown(f"**{rec['question_id']} ({rec['scenario_type']})** — {rec['question']}")
            st.markdown(f"- **Generated Answer:** {rec['generated_answer']}")
            st.markdown(f"- **Expected Answer:** {rec['expected_answer']}")
            st.caption(f"Method: `{g['evaluation_method']}` | Rationale: {g['rationale']}")
            st.divider()
