"""Extract text + source metadata from PDF, DOCX, TXT and Markdown files."""
import re
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from engineering_assistant.config import MAX_PAGES
from engineering_assistant.schemas import ExtractedDocument, TextSegment
from engineering_assistant.utils.ids import make_document_id, sha256_file
from engineering_assistant.ingestion.loader import (
    EmptyDocument, ExtractionFailed, TooManyPages, validate_file,
)


def extract_pdf(path: Path):
    try:
        pdf = pymupdf.open(path)
    except Exception as e:
        raise ExtractionFailed(f"Cannot open PDF {path.name}: {e}") from e

    segments, empty_pages, warnings = [], [], []
    with pdf:
        if pdf.needs_pass:
            raise ExtractionFailed(f"{path.name} is password-protected")
        n = pdf.page_count
        if n > MAX_PAGES:
            raise TooManyPages(f"{path.name} has {n} pages (limit {MAX_PAGES})")
        for i, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if not text:
                empty_pages.append(i + 1)
                continue
            segments.append(TextSegment(
                page_number=i + 1,
                page_label=page.get_label() or None,
                text=text,
            ))

    if not segments:
        raise EmptyDocument(
            f"{path.name}: no extractable text. It may be a scanned PDF "
            "(OCR is not supported in the MVP).")
    if empty_pages:
        shown = empty_pages[:10]
        warnings.append(
            f"{len(empty_pages)} of {n} pages had no extractable text "
            f"(e.g. pages {shown}); they may be images or scans.")
    return segments, warnings, n


def extract_docx(path: Path):
    try:
        doc = DocxDocument(str(path))
    except Exception as e:
        raise ExtractionFailed(f"Cannot open DOCX {path.name}: {e}") from e

    segments, buf, section = [], [], None

    def flush():
        text = "\n".join(buf).strip()
        if text:
            segments.append(TextSegment(section=section, text=text))
        buf.clear()

    for block in doc.iter_inner_content():     # paragraphs and tables, in order
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style = block.style.name if block.style is not None else ""
            if style.startswith("Heading") or style == "Title":
                flush()
                section = text
            buf.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    buf.append(" | ".join(cells))
    flush()

    if not segments:
        raise EmptyDocument(f"{path.name}: no text found")
    return segments, [], None


def _read_text(path: Path, warnings: list):
    raw = path.read_text(encoding="utf-8", errors="replace")
    if "\ufffd" in raw:
        warnings.append("File is not clean UTF-8; some characters were replaced.")
    return raw


_HEADING = re.compile(r"^#{1,6}\s+(.*\S)\s*$")


def extract_markdown(path: Path):
    warnings = []
    raw = _read_text(path, warnings)
    segments, buf, section, in_code = [], [], None, False

    def flush():
        text = "\n".join(buf).strip()
        if text:
            segments.append(TextSegment(section=section, text=text))
        buf.clear()

    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            section = m.group(1)
        buf.append(line)
    flush()

    if not segments:
        raise EmptyDocument(f"{path.name}: no text found")
    return segments, warnings, None


def extract_txt(path: Path):
    warnings = []
    text = _read_text(path, warnings).strip()
    if not text:
        raise EmptyDocument(f"{path.name}: no text found")
    return [TextSegment(text=text)], warnings, None


_EXTRACTORS = {
    ".pdf": extract_pdf, ".docx": extract_docx,
    ".md": extract_markdown, ".txt": extract_txt,
}


def extract_document(path) -> ExtractedDocument:
    path = validate_file(path)
    content_hash = sha256_file(path)
    segments, warnings, num_pages = _EXTRACTORS[path.suffix.lower()](path)
    return ExtractedDocument(
        document_id=make_document_id(content_hash),
        file_name=path.name,
        file_type=path.suffix.lower().lstrip("."),
        content_hash=content_hash,
        num_pages=num_pages,
        segments=segments,
        warnings=warnings,
    )
