# ResearchX — Simple System Architecture Guide

This guide explains the **ResearchX** architecture from end to end, detailing each layer, module, AI model, library, and why each design choice exists.

---

## 1. Visual System Stack & Flow Diagram

![ResearchX System Stack and End-to-End Flow](app/static/images/system_architecture_flow.png)

### End-to-End Architecture Flow

```mermaid
flowchart TD
    U["User Browser (4 Pages: Home, Search, Summary & Chat, Literature Review)"] -->|HTTP / JSON| API["FastAPI Web Server (app/main.py)"]

    API -->|"Workflow A: Search Topic"| RET["Hybrid Search (app/retrieval.py + app/dataset.py)"]
    RET -->|"SQLite FTS5 BM25 + MiniLM Candidate Rerank + RRF"| DB[("data/researchx.db")]

    API -->|"Workflow B: Upload PDF"| PDF["PDF Extractor & 4-Tier Dedup (app/pdf_processor.py)"]
    PDF -->|"PyMuPDF Page-by-Page Chunks"| RAG["Isolated Paper RAG (app/rag.py)"]

    API -->|"Generate Summary / Review / Export"| ANA["Analysis & Fact Checker (app/analysis.py)"]
    ANA -->|"Grounded Prompts"| AI["LLMProviderManager: Groq -> Gemini 4 Hydrogen -> Gemini Flash (app/ai_engine.py)"]
    RAG -->|"Grounded Q&A"| AI

    ANA -->|"PDF & Markdown Export"| OUT["ReportLab PDF / Markdown / SQLite Cache"]
    EVAL["Unified Evaluator (python -m app.evaluation)"] -.-> RET
    EVAL -.-> RAG
    EVAL -.-> ANA
    EVAL --> REP["app/reports/ (MD, JSON, CSV, PDF)"]
```

---

## 2. How ResearchX Works Step by Step

### Workflow A: Search by Topic
1. Users open **Home** (`/`), enter a topic (e.g., `plant disease detection`), and select **5, 10, or 20** papers.
2. `app/retrieval.py` runs a tiered **SQLite FTS5 BM25** cascade (`12.0` title weighting, `SCIENTIFIC_ACRONYMS` expansion, hyphen/prefix normalization, `pool_size <= 42`) across **287,421 normalized arXiv records**, applies domain disambiguation guards (`1.0` accuracy, filtering off-domain meanings like `power plant` or `plantar`), and encodes the query plus candidate snippets in a single CPU batch using `all-MiniLM-L6-v2` (384-D).
3. Both ranked lists merge via **Reciprocal Rank Fusion (`RRF_K = 60`)**, caching normalized queries for sub-millisecond repeat lookups.

### Workflow B: Upload PDF & Canonical Deduplication
1. Users upload a `.pdf` (up to 50 MB, verified `%PDF-` signature).
2. `app/pdf_processor.py` computes a SHA-256 hash, extracts reading-order text per page with PyMuPDF (`sort=True`), separates author names from affiliations, detects DOIs and arXiv IDs, and builds page-numbered 800-character chunks (150-character overlap).
3. Incoming uploads undergo **4-tier canonical deduplication** against `canonical_papers` and `paper_sources` in SQLite: **(1) Normalized DOI → (2) Normalized arXiv ID/version → (3) SHA-256 hash → (4) Normalized title similarity (`>= 0.90`) + author surname overlap**. Uploaded full text takes priority while excluding duplicates from related-paper recommendations.

### Grounded Individual RAG, Summarization & Literature Review
- **Isolated Single-Paper RAG (`app/rag.py`):** Every paper gets an isolated `DocumentVectorStore` (`FAISS IndexFlatIP` + `BM25Okapi`) validated by `paper_id` and `document_hash`. Mixing foreign chunks triggers `DocumentIsolationError`.
- **Source-Aware Summaries (`app/analysis.py`):** Renders Executive Summary + **15 structured academic sections** (`Paper Overview` through `Important Technical Terms`) with hierarchical long-paper compression in `pdf_fulltext` mode with page citations, while `abstract_only` mode suppresses methodology sections and blocks page numbers.
- **Selected-Paper Literature Review (`app/analysis.py`):** Deduplicates selected IDs, generates a **17-section academic literature survey** comparing studies across a **12-column Comparative Study Table**, separates surveys from primary experiments, avoids false cross-dataset rankings, and exports Markdown and Portrait/Landscape ReportLab PDF reports.

---

## 3. Three-Tier LLM Provider Orchestration (`app/ai_engine.py`)

All LLM calls share one centralized `LLMProviderManager` with configurable `LLM_PROVIDER_ORDER` (default: `groq,gemini_hydrogen,gemini`) while keeping internal model/provider details hidden from the visible web UI:

1. **Primary — Groq (`openai/gpt-oss-120b`):** Ultra-fast inference via Groq SDK with `reasoning_effort="low"` and minimum output token floors to prevent reasoning-token starvation on short outputs.
2. **Secondary — Google Gemini 4 Hydrogen (`gemini-4-hydrogen`):** Invoked via the official Google GenAI **Interactions API** (`client.interactions.create`), supporting configurable `thinking_level` (`low`, `medium`, `high`, `xhigh`; rejecting unsupported `minimal`), native JSON `response_format`, optional `previous_interaction_id`, and omitting unsupported sampling (`temperature`, `top_p`, `top_k`) or explicit caching fields.
3. **Final Fallback — Google Gemini Flash (`gemini-3.5-flash-lite`):** Large-window backup handling overflow (`413` / TPM limits) and upstream unavailability (`HttpRetryOptions(attempts=1)` disables hidden multi-minute SDK backoff loops).

Permanent auth/config errors (`401/403`, `404`, daily `429`, `INVALID_THINKING_LEVEL`) skip retries immediately and fail over cleanly with `[REDACTED]` secret scrubbing.

---

## 4. Unified Evaluation (`app/evaluation.py` → `app/reports/`)

Evaluation is consolidated inside a single module executable directly via `python -m app.evaluation` (or `--skip-live` offline) with no separate `evaluation/` or `tests/` folders:
- Uses strict read-only SQLite URI connections (`?mode=ro`) for dataset/integrity audits (`287,421` rows).
- Cleans up temporary synthetic upload records automatically after Category C testing.
- Generates `ResearchX_COMPLETE_EVALUATION_REPORT.md`, `ResearchX_COMPLETE_EVALUATION_RESULTS.json`, `ResearchX_COMPLETE_EVALUATION_RESULTS.csv`, and `ResearchX_Evaluation_Report.pdf` inside `app/reports/`.

---

## 5. Key Technologies & Libraries

| Library / Tool | Purpose in ResearchX |
| :--- | :--- |
| **`fastapi` + `uvicorn` + `pydantic`** | High-speed typed REST API, HTML page serving, file uploads, and schema validation |
| **`groq` + `google-genai >= 3.5.0`** | Unified Groq LPU completions, Gemini 4 Hydrogen Interactions API, and Gemini Flash fallback |
| **`sentence-transformers` + `faiss-cpu` + `rank-bm25`** | 384-D MiniLM embeddings (`all-MiniLM-L6-v2`), per-paper `IndexFlatIP`, and BM25 lexical scoring |
| **`sqlite3` (WAL + FTS5)** | Zero-server relational storage + Porter-stemmed BM25 index across 287,421 papers + JSON caches |
| **`pymupdf` (`fitz`) + `reportlab`** | Page-accurate PDF text/metadata extraction and dual Portrait/Landscape PDF report export |
| **`rouge-score` + `python-docx` + `matplotlib`** | Objective ROUGE overlap metrics, IEEE conference diagrams, and Word `.docx` paper generation |
