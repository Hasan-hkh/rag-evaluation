"""Document loading module supporting PDF, TXT, and DOCX files with metadata."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from docx import Document as DocxDocument

from config.settings import settings
from src.utils.file_utils import read_json, sanitize_doc_id
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedDocument:
    """Represents a loaded document with extracted raw text and metadata."""

    doc_id: str
    title: str
    text: str
    file_path: str
    file_name: str
    file_type: str
    source_url: str = ""
    author_or_org: str = ""
    topic: str = ""
    is_synthetic: bool = False
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_type": self.file_type,
            "source_url": self.source_url,
            "author_or_org": self.author_or_org,
            "topic": self.topic,
            "is_synthetic": self.is_synthetic,
            "char_count": len(self.text),
            "extra_metadata": self.extra_metadata,
        }


class DocumentLoader:
    """Loads PDF, TXT, and DOCX documents from configured directories."""

    def __init__(self, supported_extensions: tuple[str, ...] | None = None) -> None:
        self.supported_extensions = supported_extensions or settings.supported_extensions

    def extract_text(self, file_path: Path) -> str:
        """Extract raw text from a PDF, TXT, or DOCX file."""
        ext = file_path.suffix.lower()
        if ext not in self.supported_extensions:
            raise ValueError(f"Unsupported file extension: {ext}")

        if ext == ".txt":
            return self._extract_txt(file_path)
        if ext == ".pdf":
            return self._extract_pdf(file_path)
        if ext == ".docx":
            return self._extract_docx(file_path)
        raise ValueError(f"Unhandled file extension: {ext}")

    def _extract_txt(self, file_path: Path) -> str:
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return file_path.read_bytes().decode("utf-8", errors="replace")

    def _extract_pdf(self, file_path: Path) -> str:
        reader = PdfReader(str(file_path))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(page_text)
            except Exception as exc:
                logger.warning("Failed to extract page %d from %s: %s", idx + 1, file_path.name, exc)
        return "\n\n".join(pages)

    def _extract_docx(self, file_path: Path) -> str:
        doc = DocxDocument(str(file_path))
        parts: list[str] = []
        for para in doc.paragraphs:
            if para.text and para.text.strip():
                parts.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n\n".join(parts)

    def load_file(
        self,
        file_path: Path,
        metadata_entry: dict[str, Any] | None = None,
        is_synthetic: bool = False,
    ) -> LoadedDocument | None:
        """Load a single file and attach metadata. Returns None if file is empty or unreadable."""
        if not file_path.exists() or not file_path.is_file():
            logger.warning("File does not exist: %s", file_path)
            return None

        if file_path.suffix.lower() not in self.supported_extensions:
            logger.debug("Skipping unsupported file: %s", file_path.name)
            return None

        try:
            text = self.extract_text(file_path)
        except Exception as exc:
            logger.error("Error extracting text from %s: %s", file_path.name, exc)
            return None

        meta = metadata_entry or {}
        doc_id = meta.get("doc_id") or sanitize_doc_id(file_path.name)
        title = meta.get("title") or file_path.stem.replace("_", " ").title()

        return LoadedDocument(
            doc_id=doc_id,
            title=title,
            text=text,
            file_path=str(file_path),
            file_name=file_path.name,
            file_type=file_path.suffix.lower().lstrip("."),
            source_url=meta.get("source_url", ""),
            author_or_org=meta.get("author_or_org", ""),
            topic=meta.get("topic", ""),
            is_synthetic=bool(meta.get("is_synthetic", is_synthetic)),
            extra_metadata={
                k: v
                for k, v in meta.items()
                if k not in {"doc_id", "title", "source_url", "author_or_org", "topic", "is_synthetic", "file_name"}
            },
        )

    def load_directory(
        self,
        directory: Path,
        metadata_path: Path | None = None,
        is_synthetic: bool = False,
    ) -> list[LoadedDocument]:
        """Load all supported documents from a directory using optional metadata.json."""
        if not directory.exists():
            logger.warning("Document directory does not exist: %s", directory)
            return []

        metadata_map: dict[str, dict[str, Any]] = {}
        if metadata_path and metadata_path.exists():
            raw_meta = read_json(metadata_path, default=[])
            if isinstance(raw_meta, list):
                for entry in raw_meta:
                    if isinstance(entry, dict) and entry.get("file_name"):
                        metadata_map[entry["file_name"]] = entry

        documents: list[LoadedDocument] = []
        for file_path in sorted(directory.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in self.supported_extensions:
                continue
            if file_path.name.lower() == "readme.md":
                continue

            entry = metadata_map.get(file_path.name)
            loaded = self.load_file(file_path, metadata_entry=entry, is_synthetic=is_synthetic)
            if loaded is not None:
                documents.append(loaded)

        logger.info("Loaded %d documents from %s", len(documents), directory)
        return documents
