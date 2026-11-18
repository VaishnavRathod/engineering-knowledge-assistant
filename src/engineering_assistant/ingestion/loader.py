"""File validation and ingestion errors."""
from pathlib import Path

from engineering_assistant.config import ALLOWED_EXTENSIONS, MAX_FILE_MB


class IngestionError(Exception):
    """Base class for all ingestion problems."""

class UnsupportedFileType(IngestionError): ...
class FileTooLarge(IngestionError): ...
class EmptyDocument(IngestionError): ...
class TooManyPages(IngestionError): ...
class ExtractionFailed(IngestionError): ...


def validate_file(path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise IngestionError(f"Not a file: {path.name}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileType(
            f"'{ext}' is not supported. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    size = path.stat().st_size
    if size == 0:
        raise EmptyDocument(f"{path.name} is empty (0 bytes)")
    if size > MAX_FILE_MB * 1024 * 1024:
        raise FileTooLarge(f"{path.name} is larger than {MAX_FILE_MB} MB")

    # Cheap content check: the file must look like what its extension claims
    with open(path, "rb") as f:
        head = f.read(5)
    if ext == ".pdf" and not head.startswith(b"%PDF"):
        raise UnsupportedFileType(f"{path.name} has a .pdf extension but is not a PDF")
    if ext == ".docx" and not head.startswith(b"PK"):
        raise UnsupportedFileType(f"{path.name} has a .docx extension but is not a DOCX")
    return path
