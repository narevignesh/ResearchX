import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Application directories
DATASET_DIR = BASE_DIR / "dataset"
UPLOADS_DIR = BASE_DIR / "uploads"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
VECTOR_DIR = VECTOR_STORE_DIR
RESULTS_DIR = BASE_DIR / "results"

for directory in [DATASET_DIR, UPLOADS_DIR, VECTOR_STORE_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset file paths
DATASET_PATH = BASE_DIR / os.getenv("DATASET_PATH", "dataset/arxiv_dataset.csv")
CLEANED_DATASET_PATH = BASE_DIR / os.getenv("CLEANED_DATASET_PATH", "dataset/cleaned_dataset.csv")
INVALID_RECORDS_PATH = RESULTS_DIR / "invalid_records.csv"
DATASET_EVALUATION_JSON = RESULTS_DIR / "dataset_evaluation.json"

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'researchx.db'}")

# LLM & AI Providers
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-20b")

# Embedding & Vector Database
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss_index.bin"
METADATA_INDEX_PATH = VECTOR_STORE_DIR / "metadata.pkl"

# RAG & Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))

# Hybrid Retrieval Parameters
BM25_K1 = float(os.getenv("BM25_K1", "1.5"))
BM25_B = float(os.getenv("BM25_B", "0.75"))
RRF_K = int(os.getenv("RRF_K", "60"))

# Server Host & Port
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

