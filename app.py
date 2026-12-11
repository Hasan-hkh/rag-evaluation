"""Main Streamlit entry point for the RAG System & Evaluation Application."""

import streamlit as st

from config.settings import settings
from src.generation.llm_generator import check_ollama_available, list_ollama_models
from ui.ask_questions import render_ask_questions
from ui.dashboard import render_dashboard
from ui.document_management import render_document_management
from ui.failure_analysis import render_failure_analysis
from ui.generation_evaluation import render_generation_evaluation
from ui.reports import render_reports
from ui.retrieval_evaluation import render_retrieval_evaluation


st.set_page_config(
    page_title="RAG System & Evaluation",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.sidebar.title("RAG Evaluation Suite")

    pages = [
        "Dashboard",
        "Document Management",
        "Ask Questions",
        "Retrieval Evaluation",
        "Generation Evaluation",
        "Failure Analysis",
        "Reports",
    ]
    selected_page = st.sidebar.radio("Navigation", pages)

    st.sidebar.divider()
    st.sidebar.subheader("LLM Configuration")
    ollama_up = check_ollama_available()
    if ollama_up:
        st.sidebar.success("Ollama: Connected")
        models = list_ollama_models() or [settings.ollama_model]
    else:
        st.sidebar.warning("Ollama: Offline (Fallback active)")
        models = [settings.ollama_model]

    default_idx = models.index(settings.ollama_model) if settings.ollama_model in models else 0
    selected_model = st.sidebar.selectbox("Ollama Model", options=models, index=default_idx)

    if selected_page == "Dashboard":
        render_dashboard()
    elif selected_page == "Document Management":
        render_document_management()
    elif selected_page == "Ask Questions":
        render_ask_questions(selected_model)
    elif selected_page == "Retrieval Evaluation":
        render_retrieval_evaluation()
    elif selected_page == "Generation Evaluation":
        render_generation_evaluation(selected_model)
    elif selected_page == "Failure Analysis":
        render_failure_analysis()
    elif selected_page == "Reports":
        render_reports()


if __name__ == "__main__":
    main()
