"""Document Management page: upload files, inspect metadata, rebuild vector index."""

from pathlib import Path
import pandas as pd
import streamlit as st

from config.settings import settings
from ui.state import get_indexed_documents, get_vector_store, rebuild_index


def render_document_management() -> None:
    st.title("Document Management")
    st.caption("Upload PDF, TXT, or DOCX files, inspect metadata, and rebuild the FAISS vector index.")

    # Upload section
    with st.expander("Upload New Documents", expanded=True):
        uploaded_files = st.file_uploader(
            "Choose PDF, TXT, or DOCX files to add to data/documents/",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Save Uploaded Files"):
            saved_names: list[str] = []
            for up in uploaded_files:
                dest = settings.documents_dir / Path(up.name).name
                dest.write_bytes(up.getvalue())
                saved_names.append(up.name)
            st.success(f"Saved {len(saved_names)} file(s): {', '.join(saved_names)}. Click 'Rebuild Vector Index' below to index them.")

    st.divider()

    # Index configuration & rebuild
    st.subheader("Vector Index Configuration")
    c1, c2, c3 = st.columns(3)
    chunk_size = c1.number_input("Chunk Size (chars)", min_value=150, max_value=2000, value=settings.chunk_size, step=50)
    chunk_overlap = c2.number_input("Chunk Overlap (chars)", min_value=0, max_value=500, value=settings.chunk_overlap, step=25)
    include_synthetic = c3.checkbox("Include Synthetic Conflict Fixtures", value=True)

    if st.button("Rebuild Vector Index", type="primary"):
        if chunk_overlap >= chunk_size:
            st.error("Chunk overlap must be smaller than chunk size.")
        else:
            with st.spinner("Ingesting documents, generating embeddings, and building FAISS index..."):
                summary = rebuild_index(
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                    include_synthetic_conflicts=include_synthetic,
                )
            st.success(
                f"Index rebuilt: {summary['total_documents']} documents, {summary['total_chunks']} chunks."
            )
            if summary.get("skipped_empty_docs"):
                st.warning(f"Skipped empty documents: {summary['skipped_empty_docs']}")

    st.divider()

    # Indexed documents table
    st.subheader("Indexed Documents & Chunk Counts")
    docs = get_indexed_documents()
    store = get_vector_store()

    chunk_counts: dict[str, int] = {}
    for ch in store.chunks:
        did = ch.get("doc_id", "unknown")
        chunk_counts[did] = chunk_counts.get(did, 0) + 1

    if not docs:
        st.info("No indexed documents yet. Click **Rebuild Vector Index** above.")
        return

    rows = []
    for d in docs:
        did = d["doc_id"]
        rows.append(
            {
                "Doc ID": did,
                "Title": d.get("title", ""),
                "Type": d.get("file_type", "").upper(),
                "Chunks": chunk_counts.get(did, 0),
                "Chars": d.get("char_count", 0),
                "Synthetic": d.get("is_synthetic", False),
                "Source URL": d.get("source_url", ""),
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
