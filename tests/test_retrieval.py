"""Unit tests for FAISS vector store and Retriever interfaces."""

from pathlib import Path
import numpy as np

from src.ingestion.chunker import TextChunk
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import FaissVectorStore


class _DummyEmbeddingModel:
    """Deterministic unit-vector embedding model for fast unit testing."""

    def embed_query(self, query: str) -> np.ndarray:
        q = query.lower()
        if "pep 8" in q or "indentation" in q:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "pandas" in q or "dataframe" in q:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def test_faiss_vector_store_build_save_load_and_fewer_than_k(tmp_path: Path):
    chunks = [
        TextChunk(
            chunk_id="pep8::chunk_0000",
            doc_id="pep8_style_guide",
            chunk_index=0,
            text="Use 4 spaces per indentation level.",
            title="PEP 8",
        ),
        TextChunk(
            chunk_id="pandas::chunk_0000",
            doc_id="pandas_10min",
            chunk_index=0,
            text="pandas provides Series and DataFrame.",
            title="10 Minutes to pandas",
        ),
    ]
    embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    store = FaissVectorStore(store_dir=tmp_path)
    store.build(chunks, embeddings)
    assert store.is_ready()
    store.save()

    reloaded = FaissVectorStore(store_dir=tmp_path)
    assert reloaded.load() is True
    assert reloaded.total_chunks == 2

    retriever = Retriever(embedding_model=_DummyEmbeddingModel(), vector_store=reloaded)
    # Requesting K=5 when only 2 chunks exist must return 2 results cleanly
    results = retriever.retrieve("How many spaces in PEP 8 indentation?", top_k=5)
    assert len(results) == 2
    assert results[0].doc_id == "pep8_style_guide"
    assert results[0].rank == 1
    assert results[0].score > results[1].score


def test_retriever_empty_query_returns_empty(tmp_path: Path):
    store = FaissVectorStore(store_dir=tmp_path)
    retriever = Retriever(embedding_model=_DummyEmbeddingModel(), vector_store=store)
    assert retriever.retrieve("") == []
    assert retriever.retrieve("   ") == []
