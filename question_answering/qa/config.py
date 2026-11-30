import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
DATA_DIR = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "storage" / "chroma_db"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
CACHE_SIMILARITY_THRESHOLD = float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", "0.92"))
CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", "86400"))

NOT_FOUND_MESSAGE = "Not found in the provided annual reports."
