"""Hashing and stable IDs."""
import hashlib
from pathlib import Path


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(block_size):
            h.update(block)
    return h.hexdigest()


def make_document_id(content_hash: str) -> str:
    """Same content -> same ID, so duplicates are easy to detect."""
    return "doc_" + content_hash[:12]
