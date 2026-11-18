import shutil
import pymupdf
import pytest
from docx import Document

from engineering_assistant.ingestion.extractor import extract_document
from engineering_assistant.ingestion.loader import (
    EmptyDocument, FileTooLarge, TooManyPages, UnsupportedFileType,
)


def make_pdf(path, pages):
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(str(path))
    pdf.close()
    return path


def test_valid_pdf_extracts_text(tmp_path):
    p = make_pdf(tmp_path / "a.pdf", ["Check coolant level before start"])
    doc = extract_document(p)
    assert doc.file_type == "pdf"
    assert "coolant" in doc.segments[0].text


def test_multipage_pdf_keeps_page_numbers(tmp_path):
    p = make_pdf(tmp_path / "a.pdf", ["page one", "page two", "page three"])
    doc = extract_document(p)
    assert [s.page_number for s in doc.segments] == [1, 2, 3]
    assert doc.num_pages == 3


def test_blank_page_does_not_shift_numbers(tmp_path):
    p = make_pdf(tmp_path / "a.pdf", ["first text", "", "third text"])
    doc = extract_document(p)
    assert [s.page_number for s in doc.segments] == [1, 3]
    assert doc.num_pages == 3
    assert doc.warnings


def test_scanned_pdf_is_rejected_not_silently_accepted(tmp_path):
    p = make_pdf(tmp_path / "scan.pdf", ["", ""])
    with pytest.raises(EmptyDocument):
        extract_document(p)


def test_valid_docx_extracts_headings_and_tables(tmp_path):
    d = Document()
    d.add_heading("Startup checks", level=1)
    d.add_paragraph("Verify coolant level.")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "Torque"
    t.cell(0, 1).text = "25 Nm"
    p = tmp_path / "sop.docx"
    d.save(str(p))
    doc = extract_document(p)
    assert doc.segments[0].section == "Startup checks"
    assert "coolant" in doc.segments[0].text
    assert "Torque | 25 Nm" in doc.segments[0].text


def test_markdown_sections(tmp_path):
    p = tmp_path / "n.md"
    p.write_text("# Title\nintro\n## Vibration\nCheck bearings\n")
    doc = extract_document(p)
    assert [s.section for s in doc.segments] == ["Title", "Vibration"]


def test_txt_file(tmp_path):
    p = tmp_path / "n.txt"
    p.write_text("Plain notes about lubrication.")
    assert "lubrication" in extract_document(p).segments[0].text


def test_empty_file_rejected(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_bytes(b"")
    with pytest.raises(EmptyDocument):
        extract_document(p)


@pytest.mark.parametrize("name", ["tool.exe", "shortcut.gdoc", "notes.ipynb"])
def test_unsupported_extension_rejected(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"hello")
    with pytest.raises(UnsupportedFileType):
        extract_document(p)


def test_fake_pdf_rejected(tmp_path):
    p = tmp_path / "fake.pdf"
    p.write_text("this is just text")
    with pytest.raises(UnsupportedFileType):
        extract_document(p)


def test_duplicate_detected_by_hash(tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["same content"])
    b = tmp_path / "b.pdf"
    shutil.copy(a, b)
    c = make_pdf(tmp_path / "c.pdf", ["different content"])
    da, db, dc = extract_document(a), extract_document(b), extract_document(c)
    assert da.content_hash == db.content_hash
    assert da.document_id == db.document_id
    assert da.content_hash != dc.content_hash


def test_file_too_large(tmp_path, monkeypatch):
    p = tmp_path / "n.txt"
    p.write_text("some text")
    monkeypatch.setattr("engineering_assistant.ingestion.loader.MAX_FILE_MB", 0)
    with pytest.raises(FileTooLarge):
        extract_document(p)


def test_too_many_pages(tmp_path, monkeypatch):
    p = make_pdf(tmp_path / "a.pdf", ["one", "two", "three"])
    monkeypatch.setattr("engineering_assistant.ingestion.extractor.MAX_PAGES", 2)
    with pytest.raises(TooManyPages):
        extract_document(p)
