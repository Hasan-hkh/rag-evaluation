"""Shared Streamlit state, resource caching, and backend wiring."""

from typing import Any
import streamlit as st

from config.settings import settings
from src.embeddings.embedding_model import EmbeddingModel
from src.evaluation.evaluation_runner import EvaluationRunner
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import FaissVectorStore
from src.utils.file_utils import read_json


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel()


def get_vector_store() -> FaissVectorStore:
    if "vector_store" not in st.session_state:
        store = FaissVectorStore()
        store.load()
        st.session_state["vector_store"] = store
    return st.session_state["vector_store"]


def rebuild_index(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    include_synthetic_conflicts: bool = True,
) -> dict[str, Any]:
    """Run ingestion pipeline, embed chunks, and rebuild/save FAISS index."""
    pipeline = IngestionPipeline(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    ingestion_res = pipeline.run(include_synthetic_conflicts=include_synthetic_conflicts)

    emb_model = get_embedding_model()
    texts = [c.text for c in ingestion_res.chunks]
    embeddings = emb_model.embed_texts(texts)

    store = FaissVectorStore()
    store.build(ingestion_res.chunks, embeddings)
    if store.is_ready():
        store.save()

    st.session_state["vector_store"] = store
    return ingestion_res.summary()


def get_retriever() -> Retriever:
    return Retriever(embedding_model=get_embedding_model(), vector_store=get_vector_store())


def get_indexed_documents() -> list[dict[str, Any]]:
    docs = read_json(settings.processed_dir / "documents.json", default=[])
    return docs if isinstance(docs, list) else []


def get_latest_evaluation() -> dict[str, Any] | None:
    if "latest_evaluation" in st.session_state and st.session_state["latest_evaluation"]:
        return st.session_state["latest_evaluation"]
    saved = read_json(settings.outputs_dir / "latest_evaluation.json", default=None)
    if saved:
        st.session_state["latest_evaluation"] = saved
    return saved


def get_test_questions_count() -> int:
    return len(EvaluationRunner.load_test_questions())
