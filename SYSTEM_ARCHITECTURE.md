# ResearchX — Simple System Architecture Guide

Welcome to the plain-English architecture guide for **ResearchX**. This document explains how the entire system works from end to end, what every folder and file does, which AI models, tools, and libraries are used, and **why** each piece exists.

---

## 1. Visual System Stack & Flow Diagram

![ResearchX System Stack and End-to-End Flow](app/static/images/system_architecture_flow.png)

### Simple End-to-End Data Flow (Mermaid)

```mermaid
flowchart TD
    U["User Browser (4 Pages: Home, Search, Summary & Chat, Literature Review)"] -->|HTTP / JSON| API["FastAPI Web Server (app/main.py)"]

    API -->|"Workflow A: Search Topic"| RET["Hybrid Search (app/retrieval.py + app/dataset.py)"]
    RET -->|"SQLite FTS5 BM25 + FAISS MiniLM Vectors + RRF"| DB[("data/researchx.db & data/vector_store/")]

    API -->|"Workflow B: Upload PDF"| PDF["PDF Extractor (app/pdf_processor.py)"]
    PDF -->|"PyMuPDF Page-by-Page Chunks"| RAG["Isolated Paper RAG (app/rag.py)"]

    API -->|"Generate Summary / Review / Export"| ANA["Analysis & Fact Checker (app/analysis.py)"]
    ANA -->|"Grounded Prompts"| AI["Google Gemini Client (app/ai_engine.py)"]
    RAG -->|"Grounded Q&A"| AI

    ANA -->|"PDF & Markdown Export"| OUT["ReportLab PDF / Markdown / SQLite Cache"]
    CLI["Standalone Verification (app/evaluation.py & tests/)"] -.-> RET
    CLI -.-> RAG
    CLI -.-> ANA
```

---

## 2. How ResearchX Works Step by Step (In Simple Words)

ResearchX supports **two main user workflows** across four clean web pages (`Home`, `Search`, `Summary & Chat`, and `Literature Review`):

### Workflow A: Search by Topic
1. You open **Home** (`/`), type a topic (for example, `plant disease detection`), and choose how many papers to retrieve (`5`, `10`, or `20`).
2. `app/main.py` sends your topic to **Hybrid Search** (`app/retrieval.py`), which runs two searches in parallel across **287,421 indexed research papers**:
   - **Keyword Search (SQLite FTS5 BM25)** matches exact words and scientific phrases.
   - **Meaning Search (MiniLM Embeddings + FAISS)** finds conceptually similar papers even when exact words differ.
3. Both ranked lists are combined using **Reciprocal Rank Fusion (RRF)**, filtered against off-topic matches, and ranked on the **Search** page (`/search`).
4. You select the papers you want and move to **Summary & Chat** (`/summary`) or **Literature Review** (`/literature`).

### Workflow B: Upload PDF
1. On **Home**, you drag and drop a research PDF (up to 50 MB).
2. `app/pdf_processor.py` reads the PDF page-by-page using **PyMuPDF**, tracks every chunk with a SHA-256 `document_hash` and `page_number`, and stores it isolated in `data/uploads/`.
3. `app/retrieval.py` also finds similar papers from the database while keeping your uploaded PDF first on the **Search** page.

### Grounded AI Summary, Isolated Chat & Literature Review
- **Canonical Deduplication on Upload (`app/pdf_processor.py` + `app/database.py`)**:
  - When you upload a PDF, ResearchX extracts clean **separated** fields (`title`, `authors`, `affiliations`, `publication_year`, `publication_date`, `doi`, `arxiv_id`, `abstract`) and checks for existing matches in priority order: **(1) Normalized DOI -> (2) Normalized arXiv ID (version-aware) -> (3) Exact SHA-256 document hash -> (4) Normalized title + author surname overlap**.
  - Matches merge into one canonical record (`canonical_papers` + `paper_sources` tables in SQLite), keeping both the uploaded PDF (`upload_...`) and catalog metadata references while removing duplicate entries from Related Research Papers.
- **Source-Aware Summaries (`app/analysis.py`)**:
  - If the full PDF text exists, ResearchX builds a **Full-Paper Summary (PDF Text Verified)** covering early, middle, and late pages (including tables and confusion matrices) with verified page citations.
  - If only metadata and abstract exist (or PDF text extraction failed), it generates an **Abstract-Based Summary (Full PDF Unavailable)** with zero invented methodology or page citations.
- **Per-Paper Isolated Chat (`app/rag.py`)**:
  - Each paper gets its own isolated in-memory vector store (`DocumentVectorStore`) tagged by canonical `paper_id`, `document_hash`, `chunk_id`, `page_number`, and `source_type`. Answering a question about Paper A can **never** leak chunks from Paper B.
- **Selected-Paper Literature Review (`app/analysis.py`)**:
  - Synthesizes ONLY the unique canonical papers you selected into a structured academic review featuring a **12-column Comparative Study Table** (`Paper`, `Year`, `Study Type`, `Research Task`, `Dataset`, `Dataset Size`, `Classes`, `Models`, `Experimental Setup`, `Metrics`, `Main Results`, `Limitations`), exports clean **Markdown** and **ReportLab PDF** reports, and separates primary experiments from secondary surveys.

---

## 2A. RAG Workflow Used in ResearchX (Step-by-Step)

ResearchX uses a **Single-Paper Isolated Hybrid RAG (Retrieval-Augmented Generation)** architecture inside [`app/pdf_processor.py`](file:///c:/Users/vigne/Desktop/ResearchX/app/pdf_processor.py), [`app/rag.py`](file:///c:/Users/vigne/Desktop/ResearchX/app/rag.py), [`app/ai_engine.py`](file:///c:/Users/vigne/Desktop/ResearchX/app/ai_engine.py), and [`app/analysis.py`](file:///c:/Users/vigne/Desktop/ResearchX/app/analysis.py):

```mermaid
flowchart LR
    P["1. Selected Canonical Paper ID"] --> SRC{"2. Source Resolution"}
    SRC -->|"Uploaded PDF Ready"| PDF["Extract Pages (PyMuPDF sort=True)"]
    SRC -->|"arXiv PDF Cached / Downloaded"| PDF
    SRC -->|"PDF Unavailable"| ABS["Abstract-Only Chunk (page_number = None)"]

    PDF --> CHUNK["3. Provenance-Tagged Chunks (800 chars, 150 overlap)"]
    ABS --> CHUNK
    CHUNK --> STORE["4. Isolated DocumentVectorStore (FAISS IndexFlatIP + BM25Okapi)"]

    Q["User Question / Summary Prompt"] --> RET["5. Per-Paper Hybrid RRF Retrieval + Isolation Guard"]
    STORE --> RET
    RET -->|"Only Chunks Matching canonical paper_id + hash"| LLM["6. Google Gemini Prompt Generation"]
    LLM --> VER["7. Fact & Citation Verification Guard (Max 1 Auto-Regen)"]
    VER --> RESP["8. Grounded Answer / Summary with Validated Page Citations"]
```

1. **Canonical ID & Source Resolution (`DocumentVectorStore.ensure_paper_indexed`)**: Maps any alias (`upload_...`, `1604.03169v1`, `1604.03169v2`) to one canonical paper ID. Prioritizes the user's extracted uploaded PDF if available, then local/downloaded arXiv PDF, and cleanly falls back to `abstract_only` (`page_number = None`) if full text is unavailable or extraction failed.
2. **Page-Grounded Chunking (`PDFProcessor._split_into_chunks`)**: Splits text into sentence-aware overlapping chunks (`CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 150`) and attaches 5 mandatory provenance fields (`paper_id`, `document_hash`, `chunk_id`, `page_number`, `source_type`).
3. **Isolated Dual Indexing (`_build_store_from_chunks`)**: Encodes chunks via `all-MiniLM-L6-v2` into a per-paper `FAISS IndexFlatIP` and a per-paper `BM25Okapi` lexical index. No two papers ever share chunks inside the same store.
4. **Hybrid RRF Retrieval & Anti-Contamination Check (`retrieve_for_paper`)**: Merges dense FAISS similarity ranks and BM25 ranks with Reciprocal Rank Fusion (`RRF_K = 60`), then validates that every retrieved chunk matches the exact target `paper_id` and `document_hash` (`DocumentIsolationError` aborts immediately on any mismatch).
5. **Grounded Gemini Generation & Verification (`_verify_and_correct_chat_answer` / `_verify_and_correct_summary`)**: Checks that all cited page numbers exist inside retrieved chunks, blocks any page citations when `source_mode == "abstract_only"`, flags ungrounded percentages/decimals or foreign arXiv IDs absent from the source text, and performs up to one targeted regeneration if any issue is found.

---

## 3. Project Folders & What Every File Does

ResearchX is intentionally kept simple with **3 main folders** (`app/`, `data/`, `tests/`) plus 5 clean root files.

### Root Files

| File | What It Does |
| :--- | :--- |
| `main.py` | Simple convenience launcher so running `python main.py` starts the FastAPI Uvicorn server from the project root. |
| `requirements.txt` | Lists all 15 Python packages needed to run the web app, search index, PDF extractor, AI client, PDF exporter, and automated tests. |
| `README.md` | Project overview, quick-start instructions, API endpoint reference, and environment setup. |
| `RESEARCHX_EVALUATION.md` | Latest verified evaluation metrics report (dataset integrity, BM25 vs. Hybrid precision, runtime latency, and pytest summary). |
| `SYSTEM_ARCHITECTURE.md` | This simple system architecture, file map, model, tool, and library explanation guide. |

### Folder 1: `app/` (Application Code, Templates & UI Assets)

#### Core Python Backend Modules

| File | Role in Plain English | Key Classes / Responsibilities |
| :--- | :--- | :--- |
| `app/__init__.py` | Marks `app/` as a Python package. | Package initialization. |
| `app/config.py` | Central settings hub. Reads `.env` API keys and sets folder paths, chunk sizes (`800` chars / `150` overlap), RRF constant (`60`), and model names. | `validate_gemini_config()`, path constants (`DATA_DIR`, `UPLOADS_DIR`, etc.). |
| `app/database.py` | Connects to SQLite (`data/researchx.db`), initializes tables, and provides safe commit/rollback database sessions. | `db_session()`, `init_database()` (`papers`, `papers_fts`, `index_metadata`, `summary_cache`, `literature_cache`, `evaluation_cache`). |
| `app/dataset.py` | Cleans and ingests the arXiv CSV dataset into SQLite + FTS5 and builds/loads the FAISS semantic vector index safely. | `dataset_manager`, `clean_arxiv_id()`, `is_valid_arxiv_id()`, `parse_publication_date()`. |
| `app/retrieval.py` | Performs fast Hybrid Search across 287,421 papers combining FTS5 BM25 keywords, `all-MiniLM-L6-v2` embeddings, RRF fusion, and intent filtering. | `retrieval_engine`, `embedding_service`, `KeywordExtractor`. |
| `app/pdf_processor.py` | Handles PDF uploads (up to 50 MB), downloads arXiv PDFs on demand with thread safety, extracts page-numbered text, and chunks text for RAG. | `pdf_processor`, `uploaded_paper_registry`, `download_arxiv_pdf()`. |
| `app/rag.py` | Implements strictly isolated per-paper vector storage (`DocumentVectorStore`), source verification guards (`DocumentIsolationError`), and per-paper Q&A plus general chat mode. | `DocumentVectorStore`, `RAGEngine` (`rag_engine`). |
| `app/ai_engine.py` | Official Google Gemini SDK wrapper with startup validation, timeouts, exponential backoff retries, strict JSON repair, and zero fake fallbacks. | `GeminiEngine` (`ai_engine`), `GeminiAPIError`. |
| `app/analysis.py` | Generates source-aware individual summaries (`pdf_fulltext` vs. `abstract_only`), fact/number verification, Selected-Paper Literature Reviews, 12-column Comparative Study Tables, and Markdown/PDF exports. | `AnalysisService` (`analysis_service`), `_select_representative_chunks()`, `_detect_survey_paper()`. |
| `app/evaluation.py` | Standalone CLI evaluator (`python -m app.evaluation --export-pdf`) that audits dataset counts, retrieval precision, RAG isolation, and test status into an honest PDF report. | `EvaluationService` (`evaluation_service`). |
| `app/main.py` | FastAPI web server: serves the 4 HTML pages, mounts `/static`, validates startup readiness, and exposes clean JSON endpoints (`/api/search`, `/api/upload`, `/api/pdf/{id}`, `/api/summary/individual`, `/api/chat`, `/api/literature-review`, `/api/literature-review/pdf`, `/api/literature-review/markdown`, `/api/health`). | FastAPI `app`, `run_server()`, `ok()`, `err()`. |

#### Frontend HTML Pages (`app/templates/`) & Static Assets (`app/static/`)

| File | What It Does |
| :--- | :--- |
| `app/templates/index.html` | **Home Page**: Clean landing page with Workflow A (Topic Search + 5/10/20 selector) and Workflow B (Drag & Drop PDF Upload + similar paper count). |
| `app/templates/search.html` | **Search Results Page**: Displays matched papers with relevance score, match reason, authors, year, arXiv/PDF links, expandable abstract, and checkboxes to select papers. |
| `app/templates/summary.html` | **Summary & Chat Page**: Paper selector, source availability badge (`Abstract-Based Summary` vs. `Full-Paper Summary`), Executive Summary + dynamically numbered sections, Markdown export, and side-by-side per-paper isolated chat + General Assistant toggle. |
| `app/templates/literature.html` | **Literature Review Page**: Sticky Table of Contents, Review Type badge, Executive Summary, structured study cards, full 12-column Comparative Study Table, Print, Markdown, and PDF download buttons. |
| `app/static/css/style.css` | Custom blue-and-navy Bootstrap 5 theme, responsive mobile layouts, wrapped 12-column table styling, and clean `@media print` rules. |
| `app/static/js/app.js` | Frontend controller managing `sessionStorage` selection persistence across all 4 pages, API requests, summary/review rendering, chat history per paper, and Markdown downloads. |
| `app/static/images/system_architecture_flow.png` | High-resolution visual system stack & data-flow diagram rendered for ResearchX documentation. |

### Folder 2: `data/` (Datasets, Database, Vectors, PDFs & Exports)

| Path | What It Stores |
| :--- | :--- |
| `data/arxiv_dataset.csv` | Raw Kaggle arXiv publication CSV dataset ingested during setup. |
| `data/researchx.db` | SQLite database containing all 287,421 normalized `papers`, `papers_fts` (BM25 full-text index), `canonical_papers`, `paper_sources`, `summary_cache`, `literature_cache`, and `evaluation_cache`. |
| `data/vector_store/` | `arxiv_faiss.index` (FAISS vector index), `arxiv_id_map.npy` (paper ID lookup map), and `index_manifest.json` (index version metadata). |
| `data/uploads/` | Cached arXiv PDFs (`<id>.pdf`), user-uploaded PDFs, and `uploaded_papers_registry.json`. |
| `data/generated/` | Generated evaluation metrics JSON files (`dataset_evaluation.json`, `evaluation_metrics.json`, `retrieval_benchmark.json`) and exported Literature Review / Evaluation PDFs. |

### Folder 3: `tests/` (Automated Pytest Verification Suite)

| File | What It Tests |
| :--- | :--- |
| `tests/conftest.py` | Ensures the project root is on Python's `sys.path` when running pytest. |
| `tests/test_search.py` | Dataset integrity (`287,421` papers), arXiv ID/date normalization, 5/10/20 retrieval counts, blood-cancer & plant-disease precision, and benchmark evaluation. |
| `tests/test_rag.py` | PDF upload indexing isolation, per-paper chunk separation, `DocumentIsolationError` contamination guard, SHA-256 hash verification, fabricated number/page rejection, abstract-only page citation blocking, and literature review verifier checks. |
| `tests/test_chat.py` | Strict single-paper chat validation (rejects empty/multi-paper collection queries), invalid/missing API key error safety, live Q&A isolation, and ungrounded number catching. |
| `tests/test_deduplication.py` | End-to-end verification of canonical deduplication (DOI, arXiv ID + versions, SHA-256 hash, title+author similarity), separate authors vs. affiliations, Search sections/counts, PDF accessibility, RAG isolation, and failed-extraction handling. |
| `tests/test_application.py` | All 4 routes active & removed routes (`404`), no internal tech names leaked onto UI, Topic & Upload workflows, dynamic sequential section numbering, Mohanty abstract-only vs. full-PDF checks, 5-paper Literature Review factual accuracy + 12-column table + Webpage/Markdown/PDF parity, and CLI Evaluation PDF export. |

---

## 4. What AI Models Are Used & Why

| Model Name | Where Configured & Used | Role | Why This Model Was Chosen |
| :--- | :--- | :--- | :--- |
| **`gemini-3.5-flash-lite`** *(configurable via `GEMINI_MODEL` in `.env`)* | `app/config.py`, `app/ai_engine.py`, `app/analysis.py`, `app/rag.py` | Primary Large Language Model (LLM) for summarization, Q&A, literature review synthesis, and factual verification. | Fast low-latency response time, native structured JSON output mode (`response_mime_type="application/json"`), strong reading comprehension across long multi-page academic PDFs and tables, and generous context window. |
| **`sentence-transformers/all-MiniLM-L6-v2`** *(loaded as `all-MiniLM-L6-v2`)* | `app/config.py`, `app/dataset.py`, `app/retrieval.py`, `app/rag.py` | Lightweight dense text embedding model producing 384-dimensional unit-normalized vectors (`EMBEDDING_DIM = 384`). | Small footprint (~80 MB), fast CPU inference, high semantic similarity accuracy for scientific abstracts and PDF chunks, enabling offline vector indexing across 287,421 papers without per-token API cost. |

---

## 5. What Tools & Services Are Used & Why

| Tool / Technology | Layer | Why It Is Used in ResearchX |
| :--- | :--- | :--- |
| **Google Gemini Developer API** | Cloud AI Service | Powers structured academic reading comprehension, grounded per-paper chat, and peer-review verification passes cleanly via one SDK. |
| **SQLite 3 + FTS5 Extension** | Local Database & Keyword Search | Zero-setup embedded relational database holding 287,421 papers, Porter-stemmed BM25 full-text search (`papers_fts`), and summary/review caches in one portable file (`data/researchx.db`). |
| **FAISS (`IndexFlatIP`)** | Vector Search Engine | Performs millisecond exact inner-product (cosine) similarity lookups over 287,421 normalized MiniLM abstract vectors and per-paper PDF chunk embeddings. |
| **Reciprocal Rank Fusion (RRF)** | Hybrid Ranking Algorithm | Combines FTS5 keyword rank and FAISS semantic rank (`1 / (60 + rank)`) cleanly so exact keyword matches and conceptual semantic matches reinforce each other. |
| **arXiv Public PDF Endpoint** | Academic Source Fetcher | Fetches full paper PDFs on demand (`https://arxiv.org/pdf/<id>.pdf`) when clicking **Original/PDF** or generating full-paper summaries. |
| **Bootstrap 5 & Bootstrap Icons** | Frontend UI Framework | Delivers responsive mobile, tablet, and desktop layouts cleanly using clean HTML/CSS/JS with zero Node/React build step. |

---

## 6. What Python Libraries Are Used & Why

Every dependency from `requirements.txt` (plus Python built-ins) and why it exists:

| Library | Category | Why ResearchX Uses It |
| :--- | :--- | :--- |
| **`fastapi`** | Web Framework | Builds fast, cleanly typed REST API routes, serves Jinja/HTML templates, handles file uploads, and generates automatic validation errors. |
| **`uvicorn`** | ASGI Web Server | Runs the FastAPI web app smoothly on `http://127.0.0.1:8000` (and supports live reload during development). |
| **`pydantic`** | Data Validation | Validates incoming JSON payloads (`/api/search`, `/api/chat`, `/api/summary/individual`, `/api/literature-review`) strictly before backend processing. |
| **`python-multipart`** | Upload Parsing | Required by FastAPI to parse `multipart/form-data` PDF file uploads on `/api/upload`. |
| **`python-dotenv`** | Config / Secrets | Loads `GEMINI_API_KEY`, `GEMINI_MODEL`, and path variables safely from `.env` at startup without hardcoding secrets. |
| **`google-genai`** | Official LLM SDK | Connects Python cleanly to Google Gemini (`client.models.generate_content`) with typed timeouts, retries, and JSON response schemas. |
| **`sentence-transformers`** | Dense Embeddings | Runs `all-MiniLM-L6-v2` (backed by PyTorch) to encode queries, abstracts, and PDF chunks into 384-D semantic vectors. |
| **`faiss-cpu`** | Vector Indexing | Stores and searches dense semantic vectors at high speed on standard CPU machines without needing GPU hardware or external vector DB servers. |
| **`rank-bm25`** | Lexical Ranking | Lightweight BM25 scoring support paired with SQLite FTS5 / retrieval scoring utilities. |
| **`pymupdf` (`fitz`)** | PDF Engine | Reads uploaded and downloaded research PDFs page-by-page quickly and accurately, preserving page numbers for grounded citations (and used in tests to inspect generated PDFs). |
| **`numpy`** | Numerical Arrays | Stores vector embeddings cleanly as float32 matrices (`arxiv_id_map.npy`) and computes dot-product cosine similarity scores in milliseconds. |
| **`requests`** | HTTP Client | Downloads public arXiv PDFs cleanly with timeouts, headers, and streaming disk writes into `data/uploads/`. |
| **`reportlab`** | PDF Generation | Renders print-ready Literature Review PDFs (including Portrait narrative pages and Landscape 12-column Comparative Study Table pages) and Evaluation PDF reports. |
| **`rouge-score`** | Text Evaluation | Computes objective overlap scores in the standalone CLI evaluation harness (`app/evaluation.py`). |
| **`pytest`** | Testing Framework | Executes the complete end-to-end automated test suite (`tests/`) verifying retrieval, isolation, verification guards, UI routes, and report exports. |
| **Python Standard Library** (`sqlite3`, `concurrent.futures`, `hashlib`, `json`, `re`, `threading`, `pathlib`) | Core Runtime | Powers embedded SQLite persistence, parallel paper summarization (`ThreadPoolExecutor`), SHA-256 PDF deduplication/cache keys, thread-safe PDF downloads, and regex verification guards with zero extra dependencies. |

---

## 7. Quick Start Commands

```powershell
# 1. Start the ResearchX web server
python main.py

# 2. Run the full automated test suite
python -m pytest tests/ -v

# 3. Export the standalone CLI evaluation PDF report
python -m app.evaluation --export-pdf
```
