# ResearchX — Autonomous Scientific Literature Analysis Assistant

ResearchX is a FastAPI, SQLite FTS5, and Sentence-Transformer (`all-MiniLM-L6-v2`) scientific literature assistant built over **287,421 normalized Kaggle arXiv records**. It uses a centralized **3-tier LLM orchestration chain** (**Groq primary** `openai/gpt-oss-20b` with automatic cooldown-aware free-tier rotation across `qwen/qwen3.8-27b` and `openai/gpt-oss-120b` → **Google Gemini 4 Hydrogen secondary** `gemini-4-hydrogen` via the official Interactions API → **Google Gemini Flash fallback** `gemini-3.5-flash-lite`) while keeping internal model/provider/failover details strictly out of the visible web UI.

---

## 1. Core Features & Workflows

- **Workflow A — Search by Topic:** Domain-anchor tiered SQLite FTS5 BM25 cascade (`12.0` title weight, `SCIENTIFIC_ACRONYMS` expansion, hyphen compound de-joining, framing-word filtering) + bounded candidate semantic reranking (`all-MiniLM-L6-v2`, `max_seq_length=96`, default pool `<= 42` tunable via `RETRIEVAL_POOL_OVERRIDE`) + **Weighted Hybrid Fusion** (`0.42 cosine + 0.24 RRF + 0.14 BM25 + 0.20 concept`, plus title floors and `0.45` cutoff; not pure RRF) across **287,421 papers**, supporting **5 (default), 10, or 20** results, domain disambiguation guards, and sub-millisecond warm cache lookups. No full-corpus FAISS index is used; vector indexing is per-paper inside `app/rag.py`.
- **Workflow B — Upload a Research PDF:** Extracts reading-order text page-by-page with PyMuPDF (`sort=True`), separates author names from institutional affiliations, computes SHA-256 document hashes, runs **4-tier canonical deduplication** (DOI → arXiv ID/version → SHA-256 → normalized title + author surname), prioritizes uploaded full text, and retrieves related non-duplicate catalog papers.
- **Source-Aware Individual Summaries (`app/analysis.py`):** Renders **17 structured academic components** (`Paper Information`, `Executive Summary`, 14 dynamically numbered body sections from `Research Background` to `Important Technical Terms`, and `Supporting Citations`) using single-pass budget-bounded evidence selection across PDF pages (`_select_representative_chunks`) plus auxiliary section notes only when chunks exceed `28` and raw chars exceed `1.5x` budget; blocks methodology/page citations in `abstract_only` mode; and runs claim-level + numeric verification.
- **Strict Selected-Paper RAG Chat (`app/rag.py`):** Maintains isolated per-paper FAISS (`IndexFlatIP`) + stopword-filtered `BM25Okapi` stores (800-char chunks / 150-char overlap, full-document RRF rank coverage up to 250 chunks) tagged with `paper_id` and `document_hash`, raising `DocumentIsolationError` on cross-paper contamination and rejecting multi-paper mixing in `individual` mode.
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
│   ├── static/              # Stylesheets and JS state controller
│   └── reports/             # Consolidated Markdown, JSON, CSV & PDF evaluation outputs
├── data/
│   ├── arxiv_dataset.csv    # Raw 287,421-row Kaggle arXiv dataset (gitignored)
│   ├── researchx.db         # SQLite DB + FTS5 + caches (gitignored)
│   ├── vector_store/        # Empty/manifest placeholder (no full-corpus FAISS index built; RAG uses per-paper FAISS)
│   ├── uploads/             # Uploaded & cached PDFs + upload registry JSON
│   └── generated/           # 138-query retrieval benchmark, 100-QA RAG benchmark & splits JSONs
├── docs/
│   └── HUMAN_JUDGING_WORKFLOW.md # Two-annotator relevance scale & Cohen's kappa workflow
├── research_paper/
│   ├── ResearchX_IEEE_Conference_Paper_Final.docx  # 7-page text-only IEEE-style Word paper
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
| `app/ai_engine.py` | 3-tier LLM provider manager | Centralizes Groq primary (`openai/gpt-oss-20b` with fast free-tier rotation across `qwen/qwen3.8-27b` and `openai/gpt-oss-120b`), Gemini 4 Hydrogen (`client.interactions.create`), and Gemini Flash fallback with error classification & secret redaction | Generated text/JSON responses plus internal backend telemetry (`get_observability_stats()`) |
| `app/rag.py` | Document-isolated RAG engine | Builds per-paper `FAISS IndexFlatIP` + `BM25Okapi` stores, blocks cross-paper leaks (`DocumentIsolationError`), and verifies chat claims/pages | Grounded single-paper Q&A JSON with verified quotes & page numbers, or General AI Tutor answers |
| `app/analysis.py` | Summary & review synthesis engine | Produces source-aware individual summaries (17 structured parts + claim verification) and 17-section Selected-Paper Literature Reviews with 12-column tables | Structured JSON cached in SQLite plus formatted Markdown and ReportLab PDF downloads |
| `app/evaluation.py` | Unified evaluation module (Cat. A–H) | Replaces scattered scripts; audits DB integrity read-only, retrieval metrics, PDF/dedup, 100-pt summary/review rubrics, RAG, and providers | `ResearchX_COMPLETE_EVALUATION_REPORT.md`, `.json`, `.csv`, and PDF in `app/reports/` |
| `app/main.py` | FastAPI application & router | Serves the 4 HTML templates, static assets, `/api/health`, `/api/providers/status`, and search/upload/summary/chat/export endpoints | HTTP HTML responses and normalized `{success, data/error}` JSON REST payloads |
| `app/templates/index.html` | Home page template | Presents Topic Search (5/10/20 count) and Research PDF Upload entry workflows cleanly | Rendered `/` landing page |
| `app/templates/search.html` | Search results template | Displays retrieved papers, relevance indicators, expandable abstracts, and multi-paper checkboxes | Rendered `/search` selection page |
| `app/templates/summary.html` | Summary & chat template | Shows source-mode badges, dynamically numbered summary sections, and isolated paper chat vs. General Assistant tabs | Rendered `/summary` workspace |
| `app/templates/literature.html` | Literature review template | Displays Table of Contents, Executive Summary, study cards, 12-column comparison table, and export buttons | Rendered `/literature` review page |
| `app/static/css/style.css` | Custom stylesheet | Themes Bootstrap 5 views with responsive layouts, print styles, and scrollable wide tables | Styled web UI across desktop and mobile |
| `app/static/js/app.js` | Frontend JS controller | Manages `sessionStorage` selections across all 4 pages, REST calls, DOM rendering, Markdown downloads, and keeps provider internals hidden | Interactive client-side SPA-like workflow behavior |
| `app/reports/*` | Unified evaluation outputs | Stores the canonical evaluation report (`ResearchX_COMPLETE_EVALUATION_REPORT.md`), machine-readable JSON/CSV, and PDF summary | Audit trail generated by `python -m app.evaluation` |
| `data/arxiv_dataset.csv` | Raw Kaggle CSV | Source dataset of 287,421 scientific papers for initial ingestion | Read by `app/dataset.py` during setup |
| `data/researchx.db` | Embedded SQLite database | Stores full 287k corpus, FTS5 index, canonical links, and summary/review caches in one portable WAL file | Persistent runtime knowledge & cache store |
| `data/uploads/` | PDF storage directory | Holds user-uploaded PDFs, downloaded arXiv PDFs, and `uploaded_papers_registry.json` | Backing PDF files for PyMuPDF extraction & `/api/pdf/{id}` |
| `data/generated/retrieval_benchmark.json` | 4-domain retrieval benchmark | `138` DB-verified queries (`Medicine`, `Biology`, `Physics`, `CS/AI`) with graded labels and leak-free splits | Read by `app/evaluation.py` Category B |
| `data/generated/rag_qa_benchmark_100.json` | 12-PDF RAG QA benchmark | `100` full-text-verified QA pairs (`88` answerable + `12` unanswerable) across 12 real uploaded PDFs | Read by `app/evaluation.py` Category E (`multi_paper_rag_100`) |
| `docs/HUMAN_JUDGING_WORKFLOW.md` | Relevance judging protocol | Defines `0/1/2` judging guidelines, blinded pooling, and Cohen's $\kappa$ adjudication (`--score-annotators`) | Guides multi-annotator benchmark verification |
| `data/generated/dataset_evaluation.json` | Cached dataset audit | Stores snapshot counts of unique papers, FTS5 records, and top categories | Quick summary reference read/updated by `dataset.py` |
| `research_paper/build_ieee_paper.py` | IEEE Word paper builder | Reads `app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json` to format an A4 2-column 7-page `.docx` | Generates `ResearchX_IEEE_Conference_Paper_Final.docx` |
| `research_paper/ResearchX_IEEE_Conference_Paper_Final.docx` | Final conference manuscript | Editable 7-page text-only IEEE conference paper | Final deliverable Word manuscript |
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
# Offline framework & regression unit tests (23 tests, no DB or network required)
python -m pytest tests/test_eval_framework.py -v

# Full evaluation across all 138 benchmark queries (Categories A–H, read-only SQLite + live checks)
python -m app.evaluation

# Offline-only evaluation (skips live external LLM API calls)
python -m app.evaluation --skip-llm --no-pdf

# Benchmark audit, leak-free grouped splits (dev=83 / val=28 / test=27) & kappa scoring
python -m app.evaluation --validate-benchmark
python -m app.evaluation --write-splits
python -m app.evaluation --score-annotators data/generated/judging_pool_blinded.csv

# Development-only one-factor retrieval sweep & blinded pooled judging export (never touches test)
python -m app.evaluation --sweep --split dev
python -m app.evaluation --export-judging-pool --split dev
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
