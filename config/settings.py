"""Centralized configuration settings for the RAG system and evaluation suite."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Application settings loaded from environment variables with sensible defaults."""

    # Project paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    documents_dir: Path = BASE_DIR / "data" / "documents"
    synthetic_conflicts_dir: Path = BASE_DIR / "data" / "synthetic_conflicts"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    vector_store_dir: Path = BASE_DIR / "vector_store"
    outputs_dir: Path = BASE_DIR / "outputs" / "evaluation_results"
    logs_dir: Path = BASE_DIR / "logs"

    # Dataset paths
    test_questions_path: Path = BASE_DIR / "data" / "test_questions.json"
    retrieval_ground_truth_path: Path = BASE_DIR / "data" / "retrieval_ground_truth.json"
    document_metadata_path: Path = BASE_DIR / "data" / "documents" / "metadata.json"
    synthetic_metadata_path: Path = BASE_DIR / "data" / "synthetic_conflicts" / "metadata.json"

    # Embedding settings (8 GB RAM optimized)
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "8"))

    # Chunking settings
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "75"))

    # Retrieval settings
    top_k: int = int(os.getenv("TOP_K", "3"))
    min_similarity_threshold: float = float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.25"))
    supported_extensions: tuple[str, ...] = (".pdf", ".txt", ".docx")

    # Ollama LLM settings (local, free, 8 GB RAM optimized)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_fallback_model: str = os.getenv("OLLAMA_FALLBACK_MODEL", "qwen2.5:1.5b")
    ollama_judge_model: str = os.getenv("OLLAMA_JUDGE_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
    ollama_num_predict: int = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    ollama_concurrency: int = int(os.getenv("OLLAMA_CONCURRENCY", "1"))
    ollama_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "90"))

    # Optional external OpenAI-compatible settings (never required)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Evaluation defaults
    eval_k_values: list[int] = field(default_factory=lambda: [1, 3, 5])

    def ensure_directories(self) -> None:
        """Create required project directories if they do not exist."""
        for directory in (
            self.documents_dir,
            self.synthetic_conflicts_dir,
            self.processed_dir,
            self.vector_store_dir,
            self.outputs_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
