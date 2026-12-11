"""FAISS-based vector store for chunk embeddings and metadata persistence."""

from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config.settings import settings
from src.ingestion.chunker import TextChunk
from src.utils.file_utils import read_json, write_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FaissVectorStore:
    """Manages a FAISS IndexFlatIP index alongside chunk metadata."""

    INDEX_FILENAME = "faiss_index.bin"
    CHUNKS_FILENAME = "chunks_metadata.json"

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or settings.vector_store_dir
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict[str, Any]] = []

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    def is_ready(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.chunks) > 0

    def build(self, chunks: list[TextChunk], embeddings: np.ndarray) -> None:
        """Build a new FAISS index from TextChunks and their normalized embeddings."""
        if len(chunks) == 0 or embeddings.shape[0] == 0:
            self.index = None
            self.chunks = []
            logger.warning("Built empty vector store (0 chunks).")
            return

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and embeddings ({embeddings.shape[0]})."
            )

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        index.add(vectors)

        self.index = index
        self.chunks = [c.to_dict() for c in chunks]
        logger.info("Built FAISS index with %d vectors (dim=%d).", index.ntotal, dim)

    def save(self, directory: Path | None = None) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        target_dir = directory or self.store_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        if self.index is None:
            raise RuntimeError("Cannot save an uninitialized vector store.")

        faiss.write_index(self.index, str(target_dir / self.INDEX_FILENAME))
        write_json(target_dir / self.CHUNKS_FILENAME, self.chunks)
        logger.info("Saved vector store to %s", target_dir)

    def load(self, directory: Path | None = None) -> bool:
        """Load FAISS index and chunk metadata from disk. Returns True on success."""
        target_dir = directory or self.store_dir
        index_path = target_dir / self.INDEX_FILENAME
        chunks_path = target_dir / self.CHUNKS_FILENAME

        if not index_path.exists() or not chunks_path.exists():
            logger.info("Vector store files not found in %s", target_dir)
            return False

        try:
            self.index = faiss.read_index(str(index_path))
            self.chunks = read_json(chunks_path, default=[])
            logger.info("Loaded vector store: %d chunks", len(self.chunks))
            return self.is_ready()
        except Exception as exc:
            logger.error("Failed to load vector store: %s", exc)
            self.index = None
            self.chunks = []
            return False

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[tuple[dict[str, Any], float]]:
        """Search the index for top_k most similar chunks. Returns (chunk_dict, score) pairs."""
        if not self.is_ready() or self.index is None or top_k <= 0:
            return []

        k = min(top_k, self.index.ntotal)
        query_vec = np.ascontiguousarray(query_embedding.reshape(1, -1), dtype=np.float32)
        scores, indices = self.index.search(query_vec, k)

        results: list[tuple[dict[str, Any], float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[idx], float(score)))
        return results
