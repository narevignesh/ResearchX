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
# Directory Layout (3 main folders: app/, data/, research_paper/)
# ---------------------------------------------------------------------------
APP_DIR = BASE_DIR / "app"
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"
REPORTS_DIR = APP_DIR / "reports"

DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
VECTOR_STORE_DIR = BASE_DIR / os.getenv("VECTOR_STORE_DIR", "data/vector_store")
UPLOADS_DIR = BASE_DIR / os.getenv("UPLOADS_DIR", "data/uploads")
GENERATED_DIR = BASE_DIR / os.getenv("GENERATED_DIR", "data/generated")

for directory in [REPORTS_DIR, DATA_DIR, VECTOR_STORE_DIR, UPLOADS_DIR, GENERATED_DIR]:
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
# LLM Provider Settings (Groq Primary -> Gemini 4 Hydrogen -> Gemini Fallback)
# ---------------------------------------------------------------------------
HYDROGEN_SUPPORTED_THINKING_LEVELS = ("low", "medium", "high", "xhigh")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
_raw_order = os.getenv("LLM_PROVIDER_ORDER", "groq,gemini_hydrogen,gemini").strip()
LLM_PROVIDER_ORDER = [
    p.strip().lower() for p in _raw_order.split(",") if p.strip()
] or ["groq", "gemini_hydrogen", "gemini"]

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b").strip()
GROQ_FREE_MODEL_POOL = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b")

GEMINI_HYDROGEN_API_KEY = os.getenv("GEMINI_HYDROGEN_API_KEY", "").strip()
GEMINI_HYDROGEN_MODEL = os.getenv("GEMINI_HYDROGEN_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
GEMINI_HYDROGEN_THINKING_LEVEL = os.getenv("GEMINI_HYDROGEN_THINKING_LEVEL", "high").strip().lower() or "high"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "2"))

# ---------------------------------------------------------------------------
# Embedding, Chunking & Hybrid Retrieval Settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
EMBEDDING_DIM = 384
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
RRF_K = int(os.getenv("RRF_K", "60"))
RETRIEVAL_POOL_SIZE = int(os.getenv("RETRIEVAL_POOL_SIZE", "100"))
# 0 = keep the legacy formula min(max(top_k*3+12, 30), RETRIEVAL_POOL_SIZE). Evidence-based Phase 1 dev/val
# selection adopts BM25=100 + Dense FAISS=150 candidates with Calibrated Bi-Encoder fusion (Cross-Encoder rejected on val).
RETRIEVAL_POOL_OVERRIDE = int(os.getenv("RETRIEVAL_POOL_OVERRIDE", "100"))
RETRIEVAL_DENSE_POOL_OVERRIDE = int(os.getenv("RETRIEVAL_DENSE_POOL_OVERRIDE", "150"))
RETRIEVAL_USE_CROSS_ENCODER = os.getenv("RETRIEVAL_USE_CROSS_ENCODER", "false").strip().lower() in {"1", "true", "yes"}
RETRIEVAL_CROSS_ENCODER_TOP_N = int(os.getenv("RETRIEVAL_CROSS_ENCODER_TOP_N", "25"))
RETRIEVAL_DEFAULT_FUSION_MODE = os.getenv("RETRIEVAL_DEFAULT_FUSION_MODE", "calibrated").strip().lower() or "calibrated"
# Wordpiece truncation length for search snippet encoding (160 covers title + ~480-char abstract) vs RAG chunks (96).
EMBEDDING_MAX_SEQ_LENGTH = int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH", "160"))
RAG_EMBEDDING_MAX_SEQ_LENGTH = int(os.getenv("RAG_EMBEDDING_MAX_SEQ_LENGTH", "96"))

# ---------------------------------------------------------------------------
# Server Binding Settings
# ---------------------------------------------------------------------------
HOST = os.getenv("HOST", "127.0.0.1").strip()
PORT = int(os.getenv("PORT", "8000"))


def validate_hydrogen_thinking_level(level: str, default: str = "high") -> str:
    """
    Validates a Gemini 4 Hydrogen `thinking_level` value.

    Args:
        level: Requested thinking depth (`low`, `medium`, `high`, or `xhigh`).
        default: Safe fallback level if `level` is empty.

    Returns:
        Normalized lowercase thinking level string.

    Raises:
        ValueError: If an unsupported level such as `minimal` is requested.
    """
    norm = (level or default).strip().lower()
    if norm not in HYDROGEN_SUPPORTED_THINKING_LEVELS:
        raise ValueError(
            f"Unsupported Gemini 4 Hydrogen thinking_level '{norm}'. "
            f"Supported levels: {', '.join(HYDROGEN_SUPPORTED_THINKING_LEVELS)}."
        )
    return norm


def _key_configured(value: str) -> bool:
    """Returns True when an API key string is present and not a template placeholder."""
    val = (value or "").strip()
    if not val:
        return False
    up = val.upper()
    return not (up.startswith("YOUR_") or "YOUR_NEW_" in up)


def validate_llm_config() -> dict:
    """
    Validates Groq (primary), Gemini 4 Hydrogen (secondary), and legacy Gemini (fallback)
    configuration safely without exposing secret keys.
    """
    groq_ok = _key_configured(GROQ_API_KEY)
    hydrogen_ok = _key_configured(GEMINI_HYDROGEN_API_KEY)
    gemini_ok = _key_configured(GEMINI_API_KEY)
    try:
        hydrogen_level = validate_hydrogen_thinking_level(GEMINI_HYDROGEN_THINKING_LEVEL)
        hydrogen_level_valid = True
    except ValueError:
        hydrogen_level = GEMINI_HYDROGEN_THINKING_LEVEL
        hydrogen_level_valid = False

    return {
        "primary_provider": LLM_PROVIDER_ORDER[0] if LLM_PROVIDER_ORDER else "groq",
        "secondary_provider": LLM_PROVIDER_ORDER[1] if len(LLM_PROVIDER_ORDER) > 1 else "gemini_hydrogen",
        "fallback_provider": LLM_PROVIDER_ORDER[2] if len(LLM_PROVIDER_ORDER) > 2 else "gemini",
        "configured_order": list(LLM_PROVIDER_ORDER),
        "groq_model": GROQ_MODEL,
        "groq_api_key_configured": groq_ok,
        "gemini_hydrogen_model": GEMINI_HYDROGEN_MODEL,
        "gemini_hydrogen_thinking_level": hydrogen_level,
        "gemini_hydrogen_thinking_level_valid": hydrogen_level_valid,
        "gemini_hydrogen_api_key_configured": hydrogen_ok,
        "gemini_model": GEMINI_MODEL,
        "gemini_api_key_configured": gemini_ok,
        "any_provider_configured": groq_ok or hydrogen_ok or gemini_ok,
        "timeout_seconds": GEMINI_TIMEOUT_SECONDS,
        "max_retries": GEMINI_MAX_RETRIES,
    }


def validate_gemini_config() -> dict:
    """Backward-compatible wrapper returning safe LLM provider configuration status."""
    cfg = validate_llm_config()
    cfg["provider"] = cfg["primary_provider"]
    cfg["model"] = cfg["groq_model"] if cfg["groq_api_key_configured"] else cfg["gemini_model"]
    cfg["api_key_configured"] = cfg["any_provider_configured"]
    return cfg
