"""Structured logging setup for the RAG evaluation project."""

import logging
import sys
from pathlib import Path
from config.settings import settings


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Create or retrieve a configured logger with console and optional file handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    target_log = log_file or (settings.logs_dir / "rag_system.log")
    try:
        target_log.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_log, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Proceed with console logging if file logging cannot be initialized
        pass

    logger.propagate = False
    return logger
