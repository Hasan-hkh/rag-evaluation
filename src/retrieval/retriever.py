"""Semantic retrieval module separate from generation."""

from dataclasses import dataclass
from typing import Any

from config.settings import settings
from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.vector_store import FaissVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """Represents a retrieved chunk with its similarity score and rank."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    rank: int
    source_url: str = ""
    file_name: str = ""
    chunk_index: int = 0
    is_synthetic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "score": round(self.score, 4),
            "rank": self.rank,
            "source_url": self.source_url,
            "file_name": self.file_name,
            "chunk_index": self.chunk_index,
            "is_synthetic": self.is_synthetic,
        }


class Retriever:
    """Retrieves top-K semantically similar chunks from the vector store."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FaissVectorStore,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-K chunks for a query, ordered by descending similarity."""
        if not query or not query.strip():
            logger.warning("Empty query passed to Retriever.retrieve().")
            return []

        if not self.vector_store.is_ready():
            logger.warning("Vector store is not ready for retrieval.")
            return []

        k = top_k if top_k is not None else settings.top_k
        threshold = min_score if min_score is not None else 0.0

        query_vec = self.embedding_model.embed_query(query)
        raw_results = self.vector_store.search(query_vec, top_k=k)

        retrieved: list[RetrievedChunk] = []
        rank_counter = 1
        for chunk_dict, score in raw_results:
            if score < threshold:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_dict["chunk_id"],
                    doc_id=chunk_dict["doc_id"],
                    title=chunk_dict.get("title", chunk_dict["doc_id"]),
                    text=chunk_dict["text"],
                    score=score,
                    rank=rank_counter,
                    source_url=chunk_dict.get("source_url", ""),
                    file_name=chunk_dict.get("file_name", ""),
                    chunk_index=chunk_dict.get("chunk_index", 0),
                    is_synthetic=bool(chunk_dict.get("is_synthetic", False)),
                )
            )
            rank_counter += 1

        return retrieved

    @staticmethod
    def build_context(retrieved_chunks: list[RetrievedChunk]) -> str:
        """Construct a structured context string with explicit source labels."""
        if not retrieved_chunks:
            return ""

        blocks: list[str] = []
        for item in retrieved_chunks:
            synthetic_tag = " [SYNTHETIC FIXTURE]" if item.is_synthetic else ""
            header = (
                f"[Rank {item.rank} | Doc ID: {item.doc_id} | Title: {item.title}"
                f"{synthetic_tag} | Score: {item.score:.4f}]"
            )
            blocks.append(f"{header}\n{item.text}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def unique_doc_ids(retrieved_chunks: list[RetrievedChunk]) -> list[str]:
        """Return unique retrieved doc_ids preserving first-seen rank order."""
        seen: set[str] = set()
        ordered: list[str] = []
        for chunk in retrieved_chunks:
            if chunk.doc_id not in seen:
                seen.add(chunk.doc_id)
                ordered.append(chunk.doc_id)
        return ordered
