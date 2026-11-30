from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
DATA_DIR = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "storage" / "chroma_db"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
