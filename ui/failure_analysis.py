"""Failure Analysis page: Retrieval vs Generation failure attribution and diagnostics."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.state import get_latest_evaluation


def render_failure_analysis() -> None:
    st.title("Failure Analysis & Attribution")
    st.caption(
        "Diagnose whether unsuccessful RAG responses originate from RETRIEVAL, GENERATION, or KNOWLEDGE BASE gaps."
    )

    report = get_latest_evaluation()
    if not report:
        st.info("No evaluation results available yet. Run the suite in **Generation Evaluation** first.")
        return

    summary = report.get("failure_summary", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Evaluated", summary.get("total_evaluated", 0))
    c2.metric("Passed", summary.get("total_passed", 0))
    c3.metric("Failed", summary.get("total_failed", 0))
    c4.metric("Pass Rate", f"{summary.get('pass_rate', 0.0):.1%}")

    by_cat = summary.get("by_category", {})
    if by_cat:
        cat_df = pd.DataFrame({"Category": list(by_cat.keys()), "Count": list(by_cat.values())})
        fig = px.bar(
            cat_df,
            x="Category",
            y="Count",
            color="Category",
            title="Diagnosis Distribution Across All Questions",
        )
        fig.update_layout(showlegend=False, xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    results = report.get("results", [])
    diagnoses = [r["failure_diagnosis"] for r in results]

    f1, f2 = st.columns(2)
    show_only_failures = f1.checkbox("Show Only Failed Questions", value=True)
    attr_filter = f2.multiselect(
        "Filter by Primary Attribution",
        options=["RETRIEVAL", "GENERATION", "KNOWLEDGE_BASE", "NONE"],
        default=["RETRIEVAL", "GENERATION", "KNOWLEDGE_BASE"] if show_only_failures else ["RETRIEVAL", "GENERATION", "KNOWLEDGE_BASE", "NONE"],
    )

    filtered = [
        d
        for d in diagnoses
        if (not show_only_failures or d["is_failure"]) and d["primary_attribution"] in attr_filter
    ]

    if not filtered:
        st.success("No matching failure cases under the current filters.")
        return

    st.subheader(f"Diagnosed Cases ({len(filtered)})")
    for d in filtered:
        badge = "PASS" if not d["is_failure"] else f"FAIL ({d['primary_attribution']} -> {d['failure_category']})"
        with st.expander(f"{d['question_id']} | {badge} | {d['question'][:80]}", expanded=d["is_failure"]):
            st.markdown(f"**1. Question:** {d['question']}")
            st.markdown(f"**2. Expected Answer:** {d['expected_answer']}")
            st.markdown(f"**3. Retrieved Documents:** `{d['retrieved_documents']}`")
            st.markdown(f"**4. Relevant Documents:** `{d['relevant_documents']}`")
            st.markdown(f"**5. Generated Answer:** {d['generated_answer']}")
            st.markdown(f"**6. Evaluation Result:** `{d['evaluation_result']}`")
            st.markdown(f"**7. Failure Category:** `{d['failure_category']}` (Primary: `{d['primary_attribution']}`)")
            st.markdown(f"**8. Explanation of Failure:** {d['explanation']}")
            st.markdown(f"**9. Suggested Improvement:** {d['suggested_improvement']}")
