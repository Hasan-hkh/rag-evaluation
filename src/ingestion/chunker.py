"""Document chunking module using LangChain RecursiveCharacterTextSplitter."""

from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from src.ingestion.document_loader import LoadedDocument


@dataclass
class TextChunk:
    """Represents a single chunk of text with provenance metadata."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    title: str
    source_url: str = ""
    file_name: str = ""
    file_type: str = ""
    is_synthetic: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "title": self.title,
            "source_url": self.source_url,
            "file_name": self.file_name,
            "file_type": self.file_type,
            "is_synthetic": self.is_synthetic,
            "char_count": len(self.text),
            "metadata": self.metadata,
        }


class DocumentChunker:
    """Splits cleaned documents into overlapping chunks with configurable size and overlap."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_document(self, document: LoadedDocument, cleaned_text: str | None = None) -> list[TextChunk]:
        """Split a single LoadedDocument into TextChunk objects."""
        content = cleaned_text if cleaned_text is not None else document.text
        if not content or not content.strip():
            return []

        raw_chunks = self._splitter.split_text(content)
        chunks: list[TextChunk] = []
        for idx, chunk_text in enumerate(raw_chunks):
            stripped = chunk_text.strip()
            if not stripped:
                continue
            chunks.append(
                TextChunk(
                    chunk_id=f"{document.doc_id}::chunk_{idx:04d}",
                    doc_id=document.doc_id,
                    chunk_index=idx,
                    text=stripped,
                    title=document.title,
                    source_url=document.source_url,
                    file_name=document.file_name,
                    file_type=document.file_type,
                    is_synthetic=document.is_synthetic,
                    metadata={
                        "author_or_org": document.author_or_org,
                        "topic": document.topic,
                    },
                )
            )
        return chunks

    def chunk_documents(self, documents: list[LoadedDocument]) -> list[TextChunk]:
        """Chunk a list of LoadedDocument objects."""
        all_chunks: list[TextChunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
