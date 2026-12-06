"""
ResearchX Configuration Module.

Centralizes environment variables, folder paths, Gemini LLM settings,
Sentence-Transformer embedding parameters, and retrieval constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root (ResearchX/) and load .env secrets cleanly
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

# ---------------------------------------------------------------------------
# Directory Layout (3 main folders: app/, data/, tests/)
# ---------------------------------------------------------------------------
APP_DIR = BASE_DIR / "app"
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
VECTOR_STORE_DIR = BASE_DIR / os.getenv("VECTOR_STORE_DIR", "data/vector_store")
UPLOADS_DIR = BASE_DIR / os.getenv("UPLOADS_DIR", "data/uploads")
GENERATED_DIR = BASE_DIR / os.getenv("GENERATED_DIR", "data/generated")

for directory in [DATA_DIR, VECTOR_STORE_DIR, UPLOADS_DIR, GENERATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset, SQLite, Vector Store & Cache File Paths
# ---------------------------------------------------------------------------
DATASET_PATH = BASE_DIR / os.getenv("DATASET_PATH", "data/arxiv_dataset.csv")
DATABASE_PATH = BASE_DIR / os.getenv("DATABASE_PATH", "data/researchx.db")
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "arxiv_faiss.index"
FAISS_IDS_PATH = VECTOR_STORE_DIR / "arxiv_id_map.npy"
INDEX_MANIFEST_PATH = VECTOR_STORE_DIR / "index_manifest.json"
UPLOAD_REGISTRY_PATH = UPLOADS_DIR / "uploaded_papers_registry.json"
EVALUATION_CACHE_PATH = GENERATED_DIR / "evaluation_metrics.json"
DATASET_STATS_PATH = GENERATED_DIR / "dataset_evaluation.json"

# ---------------------------------------------------------------------------
# Google Gemini API Settings (Primary LLM)
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))

# ---------------------------------------------------------------------------
# Embedding, Chunking & Hybrid Retrieval Settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
EMBEDDING_DIM = 384
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
RRF_K = int(os.getenv("RRF_K", "60"))

# ---------------------------------------------------------------------------
# Server Binding Settings
# ---------------------------------------------------------------------------
HOST = os.getenv("HOST", "127.0.0.1").strip()
PORT = int(os.getenv("PORT", "8000"))


def validate_gemini_config() -> dict:
    """
    Validates Gemini configuration at startup without exposing secret keys.
    Returns a safe status dictionary for startup checks and /api/health.
    """
    has_key = bool(GEMINI_API_KEY and GEMINI_API_KEY != "YOUR_NEW_GEMINI_API_KEY")
    return {
        "provider": LLM_PROVIDER,
        "model": GEMINI_MODEL,
        "api_key_configured": has_key,
        "timeout_seconds": GEMINI_TIMEOUT_SECONDS,
        "max_retries": GEMINI_MAX_RETRIES,
    }
