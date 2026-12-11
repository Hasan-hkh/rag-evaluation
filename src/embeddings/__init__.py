"""Embedding generation module using Sentence Transformers."""

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """Wrapper around SentenceTransformer for normalized dense embeddings."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.device = device or settings.embedding_device
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s (device=%s)", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError("Could not determine embedding dimension.")
        return int(dim)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for a list of texts."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized 1D float32 embedding for a single query string."""
        if not query or not query.strip():
            return np.zeros((self.dimension,), dtype=np.float32)

        vec = self.embed_texts([query.strip()], batch_size=1)
        return vec[0]
