"""File I/O and JSON/CSV serialization helpers."""

import json
from pathlib import Path
from typing import Any


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON from disk, returning `default` if the file does not exist."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write JSON data to disk, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def sanitize_doc_id(filename: str) -> str:
    """Create a clean, deterministic document ID from a filename."""
    stem = Path(filename).stem.lower()
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_-") or "document"
