# ResearchX — System Architecture & Layer Guide

This guide explains **ResearchX** layer by layer, detailing how operational hybrid search and document ingestion power three independently evaluated AI analysis modules.

---

## 1. End-to-End Architecture Overview

```mermaid
flowchart TD
    U["User Browser (Home, Search, Summary & Chat, Literature Review)"] -->|"HTTP / JSON"| API["FastAPI Backend & REST API (app/main.py)"]

    API -->|"Topic Search & Related Discovery"| RET["Operational Hybrid Search Engine (app/retrieval.py)"]
    RET -->|"FTS5 BM25 (Pool=100) + FAISS Dense (Pool=150)"| DB[("SQLite WAL 287,421 Records + 384-D FAISS Index")]

    API -->|"PDF Upload & Text Extraction"| PDF["PyMuPDF Ingestion & 4-Tier Dedup (app/pdf_processor.py)"]
    PDF -->|"800-Char Page-Tagged Chunks"| CTX["Selected-Paper Context & Isolation Layer"]
    RET -->|"Selected Canonical Papers"| CTX

    CTX -->|"Per-Paper FAISS + BM25Okapi"| M1["Module 1: RAG Q&A (app/rag.py)"]
    CTX -->|"Representative Stratified Chunks"| M2["Module 2: Summarization (app/analysis.py)"]
    CTX -->|"Per-Study Evidence Digests"| M3["Module 3: Literature Review (app/analysis.py)"]

    M1 --> VER["Numeric, Page & Citation Verification"]
    M2 --> VER
    M3 --> VER
    VER --> OUT["Verified UI Output, SQLite Cache, Markdown & ReportLab PDF"]

    EVAL["Three-Module Evaluation (app/evaluation.py)"] -.-> M1
    EVAL -.-> M2
    EVAL -.-> M3
    EVAL --> REP["app/reports/RESEARCHX_THREE_MODULE_EVALUATION_*"]
```

---

## 2. Layered Technical Architecture

1. **Frontend Layer (`app/templates/`, `app/static/`):** Bootstrap 5 HTML5 pages paired with Vanilla JavaScript (`app/static/js/app.js`) storing selected paper IDs in `sessionStorage` cleanly across Home (`/`), Search (`/search`), Summary & Chat (`/summary`), and Literature Review (`/literature`), without exposing backend provider internals.
2. **Backend & API Layer (`app/main.py`):** FastAPI + Uvicorn ASGI server normalizing all REST responses into `{success, data, error}` JSON envelopes with request validation, inline PDF serving (`/api/pdf/{id}`), and Markdown/PDF downloads.
3. **Data & Catalogue Layer (`app/database.py`, `app/dataset.py`):** SQLite 3 in Write-Ahead Logging (WAL) mode holding `287,421` normalized arXiv rows across `147` categories, Porter-stemmed `papers_fts` virtual table, canonical tables (`canonical_papers`, `paper_sources`), and JSON summary/review caches (`summary_cache`, `literature_cache`).
4. **Document-Processing Layer (`app/pdf_processor.py`):** PyMuPDF (`sort=True`) extracts reading-order text page by page, isolates author lists from affiliations, detects DOIs and arXiv IDs, computes SHA-256 hashes, creates `800`-character overlapping chunks (`150`-char overlap), and deduplicates against SQLite across 4 priority tiers (`DOI -> arXiv ID -> SHA-256 -> Title + Surname`).
5. **Operational Embedding & Retrieval Layer (`app/retrieval.py`):** Uses `all-MiniLM-L6-v2` (384-D) across both SQLite FTS5 BM25 (`pool=100`, `12.0` title weighting, acronym expansion, domain disambiguation guards) and a complete `287,421`-vector FAISS `IndexFlatIP` (`pool=150`) combined via calibrated score fusion and O(1) vector reconstruction. *(Preserved intact as operational runtime infrastructure; excluded from active evaluation benchmark scoring.)*
6. **RAG Layer (`app/rag.py`):** Constructs isolated per-paper `DocumentVectorStore` instances (`FAISS IndexFlatIP` at `RAG_EMBEDDING_MAX_SEQ_LENGTH=96` + stopword-filtered `BM25Okapi` fused via RRF), enforces `paper_id` + `document_hash` guards (`DocumentIsolationError`), aligns quotes to claimed page numbers, and refuses unanswerable questions without fabrication.
7. **Summarization Layer (`app/analysis.py`):** Produces 17-part structured summaries in Full-Paper mode via page-stratified chunk selection (`_select_representative_chunks`) plus conditional band compression (`_build_hierarchical_context` when `len(all_chunks) > 28` and raw text exceeds `1.5x` character budget), while `abstract_only` mode suppresses ungrounded methodology and blocks page citations.
8. **Literature Review Layer (`app/analysis.py`):** Generates honest `Selected-Paper Literature Review` syntheses with `17` academic sections, a `12`-column Comparative Study Table, strict survey vs. primary experiment separation, and ReportLab PDF + Markdown exports.
9. **Evaluation Layer (`app/evaluation.py`):** Executes the **Three-Module Evaluation Framework** covering **RAG Question Answering** (`Faithfulness`, `Citation Accuracy`), **Scientific Paper Summarization** (`Factual Accuracy`), and **Multi-Paper Literature Review** (`Faithfulness`, `Citation Accuracy`, `Factual Accuracy`).

---

## 3. Core Technology Stack

| Component | Technologies Verified in Code |
| :--- | :--- |
| **Web / API** | Python 3.11, FastAPI, Uvicorn, Pydantic |
| **Storage / Search** | SQLite 3 (WAL + FTS5), `faiss-cpu` (`IndexFlatIP`), `rank-bm25` (`BM25Okapi`) |
| **Embeddings & NLP** | `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch (CPU), NumPy |
| **PDF & Exports** | `pymupdf` (`fitz`), `reportlab` (Portrait/Landscape PDF), `python-docx`, `matplotlib` |
| **LLM Providers** | Centralized `LLMProviderManager` (`groq`, Google `genai` Gemini 4 Hydrogen / Gemini Flash fallback) |
| **Frontend** | HTML5, CSS3, Bootstrap 5, Vanilla JavaScript (`sessionStorage`) |
