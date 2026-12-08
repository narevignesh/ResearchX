# ResearchX — Autonomous Scientific Literature Analysis Assistant

ResearchX is a FastAPI, SQLite FTS5, and Sentence-Transformer (`all-MiniLM-L6-v2`) scientific literature assistant built over **287,421 normalized Kaggle arXiv records**. It uses a centralized **3-tier LLM orchestration chain** (**Groq primary** `openai/gpt-oss-120b` → **Google Gemini 4 Hydrogen secondary** `gemini-4-hydrogen` via the official Interactions API → **Google Gemini Flash fallback** `gemini-3.5-flash-lite`) while keeping internal model/provider/failover details strictly out of the visible web UI.

---

## 1. Core Features & Workflows

- **Workflow A — Search by Topic:** Tiered SQLite FTS5 BM25 cascade (`12.0` title weight, `SCIENTIFIC_ACRONYMS` expansion, hyphen/prefix normalization) + bounded candidate semantic reranking (`all-MiniLM-L6-v2`, `<= 42` candidates) + Reciprocal Rank Fusion (`RRF_K=60`) across **287,421 papers**, supporting **5 (default), 10, or 20** results, domain disambiguation guards (`1.0` accuracy), and sub-millisecond warm cache lookups.
- **Workflow B — Upload a Research PDF:** Extracts reading-order text page-by-page with PyMuPDF (`sort=True`), separates author names from institutional affiliations, computes SHA-256 document hashes, runs **4-tier canonical deduplication** (DOI → arXiv ID/version → SHA-256 → normalized title + author surname), prioritizes uploaded full text, and retrieves related non-duplicate catalog papers.
- **Source-Aware Individual Summaries (`app/analysis.py`):** Renders an Executive Summary plus **15 structured academic sections** (`Paper Overview` through `Important Technical Terms`) with hierarchical long-paper context compression when full PDF text is available, blocks methodology/page citations cleanly in `abstract_only` mode, and runs deterministic numeric + citation auditing.
- **Strict Selected-Paper RAG Chat (`app/rag.py`):** Maintains isolated per-paper FAISS (`IndexFlatIP`) + `BM25Okapi` stores tagged with `paper_id` and `document_hash`, raising `DocumentIsolationError` on cross-paper contamination and rejecting multi-paper mixing in `individual` mode.
- **Selected-Paper Literature Review (`app/analysis.py`):** Synthesizes user-selected unique papers into a **17-section academic literature survey** featuring a **12-column Comparative Study Table**, separates primary studies from surveys, labels scope honestly as `Selected-Paper Literature Review`, and exports Markdown and ReportLab PDF reports.
- **3-Tier LLM Failover (`app/ai_engine.py`):** Routes requests through Groq → Gemini 4 Hydrogen (`client.interactions.create`, configurable `thinking_level` in `low`/`medium`/`high`/`xhigh`) → Gemini Flash with structured error classification, zero retries on auth/quota errors, and secret redaction.
- **Single Unified Evaluation Module (`app/evaluation.py`):** Evaluates Categories **A–H** via `python -m app.evaluation` using read-only SQLite audits (`?mode=ro`) and exports consolidated reports into `app/reports/`.

---

## 2. Project Folder Structure

```text
ResearchX/
├── app/
│   ├── main.py              # FastAPI server, 4 HTML routes & REST API
│   ├── ai_engine.py         # 3-tier LLMProviderManager (Groq -> Hydrogen -> Gemini Flash)
│   ├── config.py            # Environment config, paths, Hydrogen thinking level & limits
│   ├── database.py          # SQLite WAL + FTS5 + canonical/cache schema
│   ├── dataset.py           # Kaggle CSV ingestion, ID/date normalization & stats
│   ├── retrieval.py         # FTS5 BM25 + MiniLM pool rerank + RRF + domain guards
│   ├── pdf_processor.py     # PyMuPDF extraction, metadata split & 4-tier dedup
│   ├── rag.py               # Per-paper isolated vector store & verification chat
│   ├── analysis.py          # Summaries, 12-col literature review & MD/PDF exporters
│   ├── evaluation.py        # Unified Categories A–H evaluator (`python -m app.evaluation`)
│   ├── templates/           # 4 HTML UI pages (index, search, summary, literature)
│   ├── static/              # Stylesheets, JS state controller & architecture diagram
│   └── reports/             # Consolidated Markdown, JSON, CSV & PDF evaluation outputs
├── data/
│   ├── arxiv_dataset.csv    # Raw 287,421-row Kaggle arXiv dataset (gitignored)
│   ├── researchx.db         # SQLite DB + FTS5 + caches (gitignored)
│   ├── vector_store/        # Optional full-corpus FAISS manifest directory
│   ├── uploads/             # Uploaded & cached PDFs + upload registry JSON
│   └── generated/           # Curated retrieval benchmark & dataset stats JSONs
├── research_paper/
│   ├── ResearchX_IEEE_Conference_Paper.docx  # 6-page IEEE-style Word paper
│   ├── figures/             # Technical architecture & pipeline diagrams
│   ├── generate_figures.py  # Diagram generator script
│   └── build_ieee_paper.py  # Reproducible Word paper builder reading app/reports/ JSON
├── .env                     # Local API keys & runtime overrides (gitignored)
├── .env.example             # Safe configuration template including Gemini 4 Hydrogen keys
├── main.py                  # Root Uvicorn server launcher
├── requirements.txt         # Runtime Python dependencies
├── README.md                # Project guide & complete file-by-file reference
├── SYSTEM_ARCHITECTURE.md   # Plain-English layered architecture & RAG/failover walkthrough
└── RESEARCHX_EVALUATION.md  # Summary of latest consolidated evaluation results
```

---

## 3. Complete File-by-File Reference (What It Is, Why Used, Output Produced)

| File / Path | What It Is | Why It Is Used | Output / Artifact Produced |
| :--- | :--- | :--- | :--- |
| `main.py` | Root Python entry script | Provides a one-command launcher (`python main.py`) delegating to `app.main:run_server` | Starts local FastAPI/Uvicorn ASGI server on `HOST:PORT` (`127.0.0.1:8000`) |
| `requirements.txt` | Dependency manifest | Pins required runtime packages (`fastapi`, `google-genai>=3.5.0`, `groq`, `pymupdf`, `reportlab`, `sentence-transformers`, `python-docx`, etc.) | Reproducible Python environment via `pip install -r requirements.txt` |
| `.env.example` | Configuration template | Documents safe defaults for Groq, Gemini 4 Hydrogen (`gemini-4-hydrogen`, `thinking_level=high`), Gemini Flash, and storage paths without secrets | Template copied by users to create `.env` |
| `.env` | Local secret & env config | Supplies real `GROQ_API_KEY`, `GEMINI_HYDROGEN_API_KEY`, `GEMINI_API_KEY`, and runtime options locally (never committed) | Loaded in-memory at startup by `app/config.py` |
| `app/__init__.py` | Python package marker | Marks `app/` as an importable package for `python -m app.evaluation` and `uvicorn app.main:app` | Enables package-relative imports across `app.*` |
| `app/config.py` | Central settings module | Validates provider keys/thinking levels (`low`/`medium`/`high`/`xhigh`), creates runtime folders, and stores chunk/RRF constants | Exposes `validate_llm_config()`, paths (`REPORTS_DIR`, `DATA_DIR`), and provider config |
| `app/database.py` | SQLite & FTS5 schema layer | Initializes WAL-mode tables (`papers`, `papers_fts`, `canonical_papers`, `paper_sources`, `summary_cache`, `literature_cache`) safely | Creates/maintains `data/researchx.db` schema and yields transactional `db_session()` connections |
| `app/dataset.py` | Dataset ingestion & normalization | Streams raw arXiv CSV into SQLite, cleans arXiv/DOI IDs, parses dates, and computes catalog statistics | Populated `papers` + `papers_fts` tables, `data/generated/dataset_evaluation.json`, and corpus stats |
| `app/retrieval.py` | Hybrid retrieval engine | Executes tiered SQLite FTS5 BM25 search, acronym expansion, domain disambiguation guards, `all-MiniLM-L6-v2` pool reranking, RRF fusion, and upload-aware caching | Ranked non-duplicate paper list with relevance scores, match reasons, and sub-ms cached hits |
| `app/pdf_processor.py` | PDF parser & canonical dedup | Extracts page-grounded text via PyMuPDF, splits author names vs. affiliations, detects DOI/arXiv IDs, hashes PDFs, and runs 4-tier canonical dedup | Page-tagged chunks, SHA-256 hashes, canonical SQLite rows, and `uploaded_papers_registry.json` |
| `app/ai_engine.py` | 3-tier LLM provider manager | Centralizes Groq primary (`openai/gpt-oss-120b`), Gemini 4 Hydrogen (`client.interactions.create`), and Gemini Flash fallback with error classification & secret redaction | Generated text/JSON responses plus internal backend telemetry (`get_observability_stats()`) |
| `app/rag.py` | Document-isolated RAG engine | Builds per-paper `FAISS IndexFlatIP` + `BM25Okapi` stores, blocks cross-paper leaks (`DocumentIsolationError`), and verifies chat claims/pages | Grounded single-paper Q&A JSON with verified quotes & page numbers, or General AI Tutor answers |
| `app/analysis.py` | Summary & review synthesis engine | Produces source-aware individual summaries (15 structured academic sections + hierarchical compression) and 17-section Selected-Paper Literature Reviews with 12-column tables | Structured JSON cached in SQLite plus formatted Markdown and ReportLab PDF downloads |
| `app/evaluation.py` | Unified evaluation module (Cat. A–H) | Replaces scattered scripts; audits DB integrity read-only, retrieval metrics, PDF/dedup, summaries, RAG, reviews, and 3-tier providers | `ResearchX_COMPLETE_EVALUATION_REPORT.md`, `.json`, `.csv`, and PDF in `app/reports/` |
| `app/main.py` | FastAPI application & router | Serves the 4 HTML templates, static assets, `/api/health`, `/api/providers/status`, and search/upload/summary/chat/export endpoints | HTTP HTML responses and normalized `{success, data/error}` JSON REST payloads |
| `app/templates/index.html` | Home page template | Presents Topic Search (5/10/20 count) and Research PDF Upload entry workflows cleanly | Rendered `/` landing page |
| `app/templates/search.html` | Search results template | Displays retrieved papers, relevance indicators, expandable abstracts, and multi-paper checkboxes | Rendered `/search` selection page |
| `app/templates/summary.html` | Summary & chat template | Shows source-mode badges, dynamically numbered summary sections, and isolated paper chat vs. General Assistant tabs | Rendered `/summary` workspace |
| `app/templates/literature.html` | Literature review template | Displays Table of Contents, Executive Summary, study cards, 12-column comparison table, and export buttons | Rendered `/literature` review page |
| `app/static/css/style.css` | Custom stylesheet | Themes Bootstrap 5 views with responsive layouts, print styles, and scrollable wide tables | Styled web UI across desktop and mobile |
| `app/static/js/app.js` | Frontend JS controller | Manages `sessionStorage` selections across all 4 pages, REST calls, DOM rendering, Markdown downloads, and keeps provider internals hidden | Interactive client-side SPA-like workflow behavior |
| `app/static/images/system_architecture_flow.png` | Architecture PNG | Visualizes the 4-layer ResearchX architecture for documentation and manuscript reference | Embedded diagram in documentation |
| `app/reports/*` | Unified evaluation outputs | Stores the single canonical evaluation report (`ResearchX_COMPLETE_EVALUATION_REPORT.md`), machine-readable JSON/CSV, and PDF summary | Audit trail generated by `python -m app.evaluation` |
| `data/arxiv_dataset.csv` | Raw Kaggle CSV | Source dataset of 287,421 scientific papers for initial ingestion | Read by `app/dataset.py` during setup |
| `data/researchx.db` | Embedded SQLite database | Stores full 287k corpus, FTS5 index, canonical links, and summary/review caches in one portable WAL file | Persistent runtime knowledge & cache store |
| `data/uploads/` | PDF storage directory | Holds user-uploaded PDFs, downloaded arXiv PDFs, and `uploaded_papers_registry.json` | Backing PDF files for PyMuPDF extraction & `/api/pdf/{id}` |
| `data/generated/retrieval_benchmark.json` | Retrieval ground-truth file | Curated topic queries paired with database-verified relevant arXiv IDs | Read by `app/evaluation.py` Category B |
| `data/generated/dataset_evaluation.json` | Cached dataset audit | Stores snapshot counts of unique papers, FTS5 records, and top categories | Quick summary reference read/updated by `dataset.py` |
| `data/vector_store/` | Optional FAISS directory | Stores `index_manifest.json` (and optional full-corpus index if built) | Checked at startup by `retrieval.py` (`faiss_ready`) |
| `research_paper/figures/*` | IEEE diagrams (`fig1`–`fig6`) | High-DPI matplotlib diagrams depicting architecture, retrieval, PDF dedup, RAG, 3-tier failover, and evaluation | Embedded in conference paper & docs |
| `research_paper/generate_figures.py` | Diagram generator | Programmatically draws clean non-overlapping diagrams into `research_paper/figures/` | Outputs updated PNG figures + `system_architecture_flow.png` |
| `research_paper/build_ieee_paper.py` | IEEE Word paper builder | Reads `app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json` to format an A4 2-column 6-page `.docx` | Generates `ResearchX_IEEE_Conference_Paper.docx` |
| `research_paper/ResearchX_IEEE_Conference_Paper.docx` | Final conference manuscript | Editable IEEE-formatted 6-page paper for Mohan Babu University Batch 17 | Final deliverable Word manuscript |
| `SYSTEM_ARCHITECTURE.md` | Architecture guide | Plain-English explanation of workflows, modules, AI models, and libraries | Developer & student onboarding guide |
| `RESEARCHX_EVALUATION.md` | Evaluation summary doc | Highlights latest verified evaluation metrics, provider telemetry, and honest limitations | Quick reference paired with `app/reports/` |

---

## 4. Windows PowerShell Installation & Run Commands

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and configure GROQ_API_KEY, GEMINI_HYDROGEN_API_KEY (optional Tier 2), and GEMINI_API_KEY (Tier 3)
python main.py
```

Open **[http://localhost:8000](http://localhost:8000)** (or **[http://127.0.0.1:8000](http://127.0.0.1:8000)**).

---

## 5. Unified Evaluation Commands (`app/evaluation.py`)

```powershell
# Full evaluation (Categories A–H, read-only SQLite + live/cached LLM checks)
python -m app.evaluation

# Offline-only evaluation (skips live external API calls)
python -m app.evaluation --skip-live
```

Outputs are written cleanly inside [`app/reports/`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md):
- [`app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv)
- [`app/reports/ResearchX_Evaluation_Report.pdf`](app/reports/ResearchX_Evaluation_Report.pdf)

---

## 6. REST API Overview

- `GET /api/health` — Backend health, dataset readiness & safe 3-tier provider startup status (no secrets)
- `GET /api/providers/status` — Configured order (`groq -> gemini_hydrogen -> gemini`) & telemetry summary
- `POST /api/search` — Hybrid BM25 + MiniLM candidate reranking + RRF search (`top_k`: 5/10/20)
- `POST /api/upload` — Upload PDF, extract page chunks, run 4-tier canonical dedup & retrieve similar papers
- `GET /api/pdf/{paper_id}` — Serve local uploaded PDF or cached/arXiv PDF inline
- `POST /api/summary/individual` — Generate/fetch verified source-aware individual summary
- `POST /api/chat` — Isolated Selected-Paper Chat (`individual`) or General AI Assistant (`general`)
- `POST /api/literature-review` — Synthesize comparative Selected-Paper Literature Review across unique IDs
- `GET /api/literature-review/pdf` & `/markdown` — Export comparative review as ReportLab PDF or Markdown
