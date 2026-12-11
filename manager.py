"""Automated Python setup, health-check, evaluation, and launch manager."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from config.settings import settings
from src.embeddings.embedding_model import EmbeddingModel
from src.evaluation.evaluation_runner import EvaluationRunner
from src.evaluation.generation_metrics import GenerationEvaluator
from src.generation.llm_generator import (
    LLMGenerator,
    check_ollama_available,
    list_ollama_models,
)
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import FaissVectorStore
from src.utils.file_utils import read_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_PACKAGES = [
    ("streamlit", "streamlit"),
    ("langchain", "langchain"),
    ("langchain_text_splitters", "langchain-text-splitters"),
    ("sentence_transformers", "sentence-transformers"),
    ("faiss", "faiss-cpu"),
    ("pypdf", "pypdf"),
    ("docx", "python-docx"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("plotly", "plotly"),
    ("dotenv", "python-dotenv"),
    ("requests", "requests"),
    ("pytest", "pytest"),
]


def ensure_project_directories() -> None:
    """Create all required project directories if missing."""
    settings.ensure_directories()
    logger.info("Verified all project directories.")


def check_python_dependencies(install_missing: bool = False) -> dict[str, Any]:
    """Check required Python packages and optionally install missing ones."""
    missing: list[str] = []
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pip_name)

    if missing and install_missing:
        logger.info("Installing missing packages: %s", missing)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        missing = []

    return {"ok": len(missing) == 0, "missing": missing}


def check_ollama_connectivity() -> dict[str, Any]:
    """Check Ollama server connectivity and installed models."""
    available = check_ollama_available(settings.ollama_base_url)
    models = list_ollama_models(settings.ollama_base_url) if available else []
    return {
        "available": available,
        "base_url": settings.ollama_base_url,
        "installed_models": models,
        "primary_model_ready": settings.ollama_model in models,
    }


def check_embedding_model_available() -> bool:
    """Verify embedding model loads cleanly (from local cache or hub)."""
    try:
        emb = EmbeddingModel()
        _ = emb.dimension
        return True
    except Exception as exc:
        logger.error("Embedding model check failed: %s", exc)
        return False


def ensure_vector_index(force_rebuild: bool = False) -> dict[str, Any]:
    """Reuse existing FAISS vector store if ready; rebuild only if missing or forced."""
    store = FaissVectorStore()
    if not force_rebuild and store.load():
        logger.info("Reusing existing FAISS index (%d chunks).", store.total_chunks)
        return {"rebuilt": False, "total_chunks": store.total_chunks}

    logger.info("Building FAISS vector index (force_rebuild=%s)...", force_rebuild)
    pipeline = IngestionPipeline()
    ingestion_res = pipeline.run(include_synthetic_conflicts=True, save_processed=True)

    emb = EmbeddingModel()
    vecs = emb.embed_texts([c.text for c in ingestion_res.chunks])
    store.build(ingestion_res.chunks, vecs)
    store.save()
    return {
        "rebuilt": True,
        "total_documents": len(ingestion_res.documents),
        "total_chunks": store.total_chunks,
    }


def run_unit_tests() -> int:
    """Execute pytest suite and return exit code."""
    proc = subprocess.run([sys.executable, "-m", "pytest", "-v"], cwd=str(settings.base_dir))
    return proc.returncode


def run_retrieval_eval(k_values: tuple[int, ...] = (1, 3, 5)) -> dict[str, Any]:
    """Run retrieval evaluation across specified K values."""
    store = FaissVectorStore()
    if not store.load():
        ensure_vector_index()
        store.load()
    retriever = Retriever(EmbeddingModel(), store)
    runner = EvaluationRunner(retriever=retriever)
    return runner.run_multi_k_retrieval_evaluation(k_values=k_values)


def run_generation_eval(k: int = 3, resume: bool = True) -> dict[str, Any]:
    """Run full RAG generation + failure attribution evaluation with checkpointing."""
    store = FaissVectorStore()
    if not store.load():
        ensure_vector_index()
        store.load()
    retriever = Retriever(EmbeddingModel(), store)
    ollama_up = check_ollama_available()
    runner = EvaluationRunner(
        retriever=retriever,
        generator=LLMGenerator(),
        generation_evaluator=GenerationEvaluator(use_llm_judge=ollama_up),
    )
    return runner.run_full_evaluation(k=k, save_outputs=True, resume=resume)


def generate_final_reports() -> dict[str, Path]:
    """Ensure all 5 final reports exist from the latest evaluation."""
    latest = read_json(settings.outputs_dir / "latest_evaluation.json", default=None)
    if not latest:
        latest = run_generation_eval(k=settings.top_k, resume=True)
    return EvaluationRunner.save_all_final_reports(latest)


def start_streamlit(port: int = 8501) -> subprocess.Popen[bytes]:
    """Launch Streamlit dashboard as a background process."""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(settings.base_dir / "app.py"),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    return subprocess.Popen(cmd, cwd=str(settings.base_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated RAG System Manager")
    parser.add_argument("--check", action="store_true", help="Run environment & index checks")
    parser.add_argument("--test", action="store_true", help="Run pytest unit tests")
    parser.add_argument("--eval-retrieval", action="store_true", help="Run retrieval evaluation (K=1,3,5)")
    parser.add_argument("--eval-full", action="store_true", help="Run full evaluation with checkpointing")
    parser.add_argument("--reports-only", action="store_true", help="Generate final 5 reports from latest run")
    parser.add_argument("--no-resume", action="store_true", help="Ignore checkpoint and run fresh")
    args = parser.parse_args()

    ensure_project_directories()
    if args.check:
        print("Dependencies:", check_python_dependencies())
        print("Ollama:", check_ollama_connectivity())
        print("Embedding model ready:", check_embedding_model_available())
        print("Vector index:", ensure_vector_index(force_rebuild=False))
    if args.test:
        sys.exit(run_unit_tests())
    if args.eval_retrieval:
        print(run_retrieval_eval())
    if args.eval_full:
        report = run_generation_eval(k=settings.top_k, resume=not args.no_resume)
        print("Retrieval summary:", report["retrieval_summary"])
        print("Generation summary:", report["generation_summary"])
        print("Failure summary:", report["failure_summary"])
    if args.reports_only:
        print("Generated reports:", {k: str(v) for k, v in generate_final_reports().items()})


if __name__ == "__main__":
    main()
