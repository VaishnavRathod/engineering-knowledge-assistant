# Central settings. Values come from environment variables, with safe defaults.
import os
from pathlib import Path

CORPUS_DIR = Path(os.getenv(
    "CORPUS_DIR",
    "/content/drive/MyDrive/engineering-knowledge-assistant/data/corpus",
))
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "50"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "1000"))
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "200"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "40"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "eng_docs")
