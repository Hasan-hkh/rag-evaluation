"""Ask Questions page: interactive RAG query, citations, and chunk inspection."""

import streamlit as st

from src.generation.llm_generator import LLMGenerator
from ui.state import get_retriever, get_vector_store


def render_ask_questions(selected_model: str) -> None:
    st.title("Ask Questions")
    st.caption("Query the indexed knowledge base and inspect retrieved chunks, similarity scores, and grounded answers.")

    store = get_vector_store()
    if not store.is_ready():
        st.warning("Vector store is not built yet. Go to **Document Management** and click **Rebuild Vector Index**.")
        return

    question = st.text_area(
        "Enter your question:",
        placeholder="e.g., According to PEP 8, how many spaces per indentation level should Python code use?",
        height=90,
    )

    col1, col2 = st.columns([1, 3])
    top_k = col1.slider("Top-K Chunks", min_value=1, max_value=10, value=3)
    ask_clicked = col2.button("Retrieve & Generate Answer", type="primary")

    if ask_clicked:
        if not question.strip():
            st.error("Please enter a non-empty question.")
            return

        retriever = get_retriever()
        with st.spinner("Retrieving relevant chunks..."):
            retrieved = retriever.retrieve(question, top_k=top_k)

        generator = LLMGenerator(model_name=selected_model)
        with st.spinner(f"Generating answer with {selected_model}..."):
            gen_res = generator.generate(question, retrieved)

        st.subheader("Generated Answer")
        if gen_res.used_fallback:
            st.warning(f"Fallback mode active ({gen_res.error_message})")
        else:
            st.caption(f"Provider: `{gen_res.provider}` | Model: `{gen_res.model_name}`")

        st.markdown(gen_res.answer)

        if gen_res.citations:
            st.markdown("**Cited Documents:** " + ", ".join(f"`{c}`" for c in gen_res.citations))

        st.divider()
        st.subheader(f"Retrieved Chunks (Top {len(retrieved)})")

        if not retrieved:
            st.info("No chunks retrieved.")
            return

        for chunk in retrieved:
            badge = " [SYNTHETIC]" if chunk.is_synthetic else ""
            label = (
                f"Rank #{chunk.rank} | {chunk.doc_id}{badge} — "
                f"Similarity: {chunk.score:.4f} | {chunk.title}"
            )
            with st.expander(label, expanded=(chunk.rank == 1)):
                st.caption(f"Chunk ID: `{chunk.chunk_id}` | Source: {chunk.source_url or chunk.file_name}")
                st.write(chunk.text)
