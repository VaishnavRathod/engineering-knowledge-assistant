"""Data shapes shared across the application."""
from typing import Optional
from pydantic import BaseModel, Field


class TextSegment(BaseModel):
    """A piece of extracted text plus where it came from."""
    page_number: Optional[int] = None   # physical PDF page, 1-based
    page_label: Optional[str] = None    # printed page label, if the PDF has one
    section: Optional[str] = None       # heading for DOCX / Markdown
    text: str


class ExtractedDocument(BaseModel):
    document_id: str
    file_name: str
    file_type: str
    content_hash: str
    num_pages: Optional[int] = None
    segments: list[TextSegment]
    warnings: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: Optional[int] = None
    page_label: Optional[str] = None
    section: Optional[str] = None
    text: str
    chunk_index: int
    token_count: int
    chunking_config: str      # e.g. "t200_o40"
