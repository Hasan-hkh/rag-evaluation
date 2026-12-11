"""End-to-end document ingestion pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import settings
from src.ingestion.chunker import DocumentChunker, TextChunk
from src.ingestion.document_loader import DocumentLoader, LoadedDocument
from src.ingestion.text_cleaner import TextCleaner
from src.utils.file_utils import write_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    """Output of running the ingestion pipeline."""

    documents: list[LoadedDocument]
    chunks: list[TextChunk]
    chunk_counts_by_doc: dict[str, int]
    skipped_empty_docs: list[str]

    def summary(self) -> dict[str, Any]:
        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "chunk_counts_by_doc": self.chunk_counts_by_doc,
            "skipped_empty_docs": self.skipped_empty_docs,
        }


class IngestionPipeline:
    """Coordinates document loading, cleaning, chunking, and processed artifact export."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.loader = DocumentLoader()
        self.cleaner = TextCleaner()
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def run(
        self,
        documents_dir: Path | None = None,
        metadata_path: Path | None = None,
        include_synthetic_conflicts: bool = True,
        save_processed: bool = True,
    ) -> IngestionResult:
        """Load, clean, and chunk all documents in the collection."""
        docs_dir = documents_dir or settings.documents_dir
        meta_path = metadata_path or settings.document_metadata_path

        loaded_docs = self.loader.load_directory(
            docs_dir, metadata_path=meta_path, is_synthetic=False
        )

        if include_synthetic_conflicts and settings.synthetic_conflicts_dir.exists():
            synthetic_docs = self.loader.load_directory(
                settings.synthetic_conflicts_dir,
                metadata_path=settings.synthetic_metadata_path,
                is_synthetic=True,
            )
            loaded_docs.extend(synthetic_docs)

        all_chunks: list[TextChunk] = []
        valid_docs: list[LoadedDocument] = []
        chunk_counts: dict[str, int] = {}
        skipped_empty: list[str] = []

        for doc in loaded_docs:
            cleaned_text = self.cleaner.clean(doc.text)
            if not cleaned_text:
                logger.warning("Skipping empty document after cleaning: %s", doc.file_name)
                skipped_empty.append(doc.file_name)
                continue

            doc.text = cleaned_text
            doc_chunks = self.chunker.chunk_document(doc, cleaned_text=cleaned_text)
            if not doc_chunks:
                skipped_empty.append(doc.file_name)
                continue

            valid_docs.append(doc)
            all_chunks.extend(doc_chunks)
            chunk_counts[doc.doc_id] = len(doc_chunks)

        if save_processed:
            write_json(
                settings.processed_dir / "documents.json",
                [d.to_dict() for d in valid_docs],
            )
            write_json(
                settings.processed_dir / "chunks.json",
                [c.to_dict() for c in all_chunks],
            )

        logger.info(
            "Ingestion complete: %d documents, %d chunks (%d skipped empty)",
            len(valid_docs),
            len(all_chunks),
            len(skipped_empty),
        )
        return IngestionResult(
            documents=valid_docs,
            chunks=all_chunks,
            chunk_counts_by_doc=chunk_counts,
            skipped_empty_docs=skipped_empty,
        )
