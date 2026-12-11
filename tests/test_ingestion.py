"""Unit tests for document loading, text cleaning, and chunking."""

from pathlib import Path
from docx import Document as DocxDocument
import pytest

from src.ingestion.chunker import DocumentChunker
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.text_cleaner import TextCleaner


def test_text_cleaner_normalizes_and_fixes_hyphenation():
    cleaner = TextCleaner()
    raw = "This is a hyphen-\nated word.\x00\r\n\r\n\r\nNext   line\t\there."
    cleaned = cleaner.clean(raw)
    assert "hyphenated" in cleaned
    assert "\x00" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Next line here." in cleaned


def test_text_cleaner_empty_input():
    cleaner = TextCleaner()
    assert cleaner.clean("") == ""
    assert cleaner.clean("   \n\t  ") == ""


def test_document_loader_txt_and_docx(tmp_path: Path):
    txt_file = tmp_path / "sample_notes.txt"
    txt_file.write_text("Python uses 4 spaces per indentation level.", encoding="utf-8")

    docx_file = tmp_path / "sample_doc.docx"
    doc = DocxDocument()
    doc.add_paragraph("Series and DataFrame are core pandas structures.")
    doc.save(str(docx_file))

    unsupported = tmp_path / "ignored.csv"
    unsupported.write_text("a,b\n1,2", encoding="utf-8")

    loader = DocumentLoader()
    docs = loader.load_directory(tmp_path)
    assert len(docs) == 2
    doc_ids = {d.doc_id for d in docs}
    assert "sample_notes" in doc_ids
    assert "sample_doc" in doc_ids


def test_document_loader_empty_file_skipped_in_pipeline(tmp_path: Path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n  ", encoding="utf-8")

    valid_file = tmp_path / "valid.txt"
    valid_file.write_text("PEP 20 is the Zen of Python.", encoding="utf-8")

    pipeline = IngestionPipeline(chunk_size=100, chunk_overlap=20)
    res = pipeline.run(
        documents_dir=tmp_path,
        include_synthetic_conflicts=False,
        save_processed=False,
    )
    assert len(res.documents) == 1
    assert res.documents[0].doc_id == "valid"
    assert "empty.txt" in res.skipped_empty_docs


def test_chunker_respects_size_and_overlap():
    chunker = DocumentChunker(chunk_size=120, chunk_overlap=20)
    loader = DocumentLoader()
    from src.ingestion.document_loader import LoadedDocument

    doc = LoadedDocument(
        doc_id="test_doc",
        title="Test Doc",
        text=" ".join(["sentence"] * 60),
        file_path="test_doc.txt",
        file_name="test_doc.txt",
        file_type="txt",
    )
    chunks = chunker.chunk_document(doc)
    assert len(chunks) > 1
    assert all(len(c.text) <= 120 for c in chunks)
    assert chunks[0].chunk_id == "test_doc::chunk_0000"
    assert chunks[0].doc_id == "test_doc"


def test_chunker_invalid_config():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0, chunk_overlap=0)
