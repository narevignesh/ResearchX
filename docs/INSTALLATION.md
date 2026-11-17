# ResearchX Installation & Setup Guide

This guide provides step-by-step instructions for installing, configuring, and running ResearchX on Windows, macOS, and Linux.

---

## 1. Prerequisites

- **Python Version:** Python 3.11+ (recommended).
- **RAM:** Minimum 8 GB RAM (16 GB recommended for FAISS vector operations).
- **Disk Space:** ~5 GB available storage for datasets, SQLite FTS5 index, and FAISS vector index.
- **Operating System:** Windows 10/11, macOS Monterey+, or Ubuntu 20.04+.

---

## 2. Clone the Repository

```bash
git clone https://github.com/vignesh/ResearchX.git
cd ResearchX
```

---

## 3. Python Virtual Environment

Create and activate a virtual environment:

### On Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### On macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 4. Install Dependencies

Install all required Python libraries:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Core Libraries Installed:
- **FastAPI & Uvicorn:** High-performance asynchronous web framework and ASGI server.
- **PyMuPDF (`fitz`):** High-fidelity PDF extraction, font span analysis, and table detection.
- **Sentence-Transformers:** Semantic embeddings (`all-MiniLM-L6-v2`, 384-D).
- **FAISS (`faiss-cpu`):** Dense vector similarity search.
- **Rank-BM25:** Lexical BM25Okapi scoring.
- **ReportLab:** Publication-grade PDF generation with dynamic numbered canvas.
- **Pydantic:** Type validation and request schema enforcement.

---

## 5. Configuration & Environment Variables

Copy the example configuration file:

```bash
cp .env.example .env
```

Edit `.env` to configure your preferred LLM provider:

```ini
# Server Configuration
HOST=127.0.0.1
PORT=8000
DEBUG=False

# Primary LLM Provider (options: gemini, openai, groq, ollama, local)
LLM_PROVIDER=local

# Provider API Keys (leave blank if using local deterministic fallback)
GEMINI_API_KEY=
OPENAI_API_KEY=
GROQ_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434

# Active RAG Pipeline Method
ACTIVE_RAG_METHOD=advanced_combo
```

> **Note on Local Mode:** If no API keys are provided, ResearchX operates in full autonomous local fallback mode using built-in deterministic academic synthesizers, BM25Okapi, FAISS, and PyMuPDF.

---

## 6. Running ResearchX

Start the FastAPI application:

```bash
python main.py
```

Or using Uvicorn directly:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 7. Accessing the Web Application

Open your browser and navigate to:

- **Localhost:** [http://localhost:8000](http://localhost:8000)
- **Loopback IP:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive API Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

> **Important Windows Notice:** Do NOT navigate to `http://0.0.0.0:8000` in Google Chrome or Microsoft Edge on Windows. Windows does not support `0.0.0.0` as a client destination address and will return `ERR_ADDRESS_INVALID`. Always use `http://localhost:8000` or `http://127.0.0.1:8000`.

---

## 8. Verifying Installation

Run the automated test suite to verify all modules:

```bash
python tests/test_search_relevance.py
python tests/test_anti_contamination.py
python tests/test_summaries_and_chat.py
```
