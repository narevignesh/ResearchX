# ResearchX — AI-Based Research Assistant for Scientific Literature Analysis

ResearchX is a modular FastAPI, SQLite FTS5, Sentence-Transformer (`all-MiniLM-L6-v2`), and FAISS literature-analysis application built over **287,421 normalized arXiv records**. It enables students and researchers to discover scientific papers, upload PDFs without duplicate catalog entries, generate structured source-grounded summaries, conduct isolated single-paper RAG question answering, synthesize multi-paper Selected-Paper Literature Reviews, and evaluate analytical reliability across **three evaluation modules**.

---

## 1. Application Overview & Core Capabilities

1. **Scientific Paper Search (`app/retrieval.py`):** Dual-path operational discovery combining a tiered **SQLite FTS5 BM25** cascade (`pool=100`, `12.0` title weight, `SCIENTIFIC_ACRONYMS` expansion, hyphen normalization, and domain disambiguation guards) with a **287,421-vector Full-Corpus FAISS `IndexFlatIP`** index (`pool=150`, `all-MiniLM-L6-v2` 384-D normalized vectors) fused via calibrated scoring and in-memory query caching (`5`, `10`, or `20` results).
2. **Paper Catalogue (`app/dataset.py`, `app/database.py`):** Portable SQLite WAL database (`data/researchx.db`) holding `287,421` normalized metadata records across `147` categories synced with `papers_fts` plus `canonical_papers` and `paper_sources` linkage tables.
3. **PDF Upload & Text Extraction (`app/pdf_processor.py`):** Validates `.pdf` uploads (`<=50 MB`, `%PDF-` signature), computes SHA-256 hashes, extracts reading-order page text via PyMuPDF (`sort=True`), separates author names from affiliations, extracts DOIs/arXiv IDs, and segments documents into overlapping `800`-character page-tagged chunks (`150`-char overlap).
4. **4-Tier Canonical Duplicate Detection (`app/pdf_processor.py`):** Resolves incoming uploads against catalog records in priority order: **(1) Normalized DOI -> (2) Version-stripped arXiv ID -> (3) SHA-256 digest -> (4) Title similarity >= 0.90 + author surname**, prioritizing uploaded full text while excluding duplicates from related-paper recommendations.
5. **Individual Paper Summarization (`app/analysis.py`):** Generates **17 structured components** in Full-Paper mode via budget-bounded page stratification, enforces metric separation (defining F1 as harmonic mean distinct from accuracy), enforces explicit `abstract_only` mode when PDF full text is unavailable (suppressing ungrounded methodology and blocking page numbers), and runs numeric/claim verification.
6. **Selected-Paper RAG Question Answering (`app/rag.py`):** Builds an isolated `DocumentVectorStore` per paper (`FAISS IndexFlatIP` + stopword-filtered `BM25Okapi` over full paper chunks up to `250`, fused with RRF), enforces strict `paper_id` + `document_hash` isolation via `DocumentIsolationError`, verifies cited quotes against claimed page text, and abstains cleanly on unanswerable queries.
7. **Multi-Paper Literature Review & Comparison (`app/analysis.py`):** Synthesizes user-selected unique papers into a **Selected-Paper Literature Review** spanning **17 academic sections**, a **12-column Comparative Study Table**, explicit separation between primary experiments and secondary survey figures, and Markdown plus ReportLab Portrait/Landscape PDF exports.
8. **Centralized LLM Orchestration (`app/ai_engine.py`):** Shared `LLMProviderManager` routing across Groq (`openai/gpt-oss-20b` + free-tier fallback pool), Google Gemini 4 Hydrogen (`Interactions API`), and Gemini Flash fallback while keeping internal provider routing out of the web UI.
9. **Three-Module Evaluation Framework (`app/evaluation.py`):** Evaluates strictly ResearchX's three analytical modules (**RAG Question Answering**, **Scientific Paper Summarization**, **Multi-Paper Literature Review**) across **Faithfulness**, **Citation Accuracy**, and **Factual Accuracy**, writing reports inside `app/reports/`.

---

## 2. Project Folder Structure

```text
ResearchX/
├── app/
│   ├── main.py              # FastAPI application, 4 HTML templates & typed REST endpoints
│   ├── config.py            # Environment settings, paths, RAG chunk/RRF parameters & LLM config
│   ├── database.py          # SQLite WAL, FTS5 virtual table, canonical & cache schemas
│   ├── dataset.py           # Kaggle CSV ingestion, ID/date cleaning & full-corpus FAISS verifier
│   ├── retrieval.py         # Operational FTS5 BM25 + 287k FAISS dense search & calibrated fusion
│   ├── pdf_processor.py     # PyMuPDF text/metadata extraction, chunking & 4-tier dedup
│   ├── ai_engine.py         # Centralized LLMProviderManager (Groq -> Hydrogen -> Gemini Flash)
│   ├── rag.py               # Per-paper isolated vector store & grounded single-paper Q&A
│   ├── analysis.py          # 17-part summaries, 12-col literature reviews & MD/PDF exporters
│   ├── evaluation.py        # Three-Module Evaluation Framework (RAG, Summary, Literature Review)
│   ├── templates/           # 4 Bootstrap 5 HTML templates (index, search, summary, literature)
│   ├── static/              # CSS theme & JavaScript workflow state controller
│   └── reports/             # Strictly 3 active Three-Module evaluation reports
├── data/
│   ├── arxiv_dataset.csv    # Raw 287,421-row Kaggle arXiv dataset (gitignored)
│   ├── researchx.db         # SQLite DB + FTS5 + summary/review caches (gitignored)
│   └── vector_store/        # Verified 287,421-vector full-corpus FAISS IndexFlatIP + IDs (gitignored)
│   # (data/uploads/ and data/generated/ are auto-created on demand for uploaded PDFs & review exports)
├── research_paper/
│   ├── generate_figures.py  # Vector/300-DPI generator for IEEE Figure 1 & Figure 2
│   ├── build_ieee_paper.py  # Reproducible IEEE conference paper builder (.docx & .pdf)
│   ├── fig1_system_architecture.{png,pdf,svg}
│   ├── fig2_workflow_evaluation.{png,pdf,svg}
│   ├── ResearchX_IEEE_Conference_Paper_Final.docx
│   └── ResearchX_IEEE_Conference_Paper_Final.pdf
├── main.py                  # Uvicorn entry launcher
├── requirements.txt         # Runtime Python dependencies
├── README.md                # Complete project documentation
├── SYSTEM_ARCHITECTURE.md   # Architecture, data flow & evaluation boundary guide
└── RESEARCHX_EVALUATION.md  # Active Three-Module evaluation metrics & error summary
```

---

## 3. Windows PowerShell Installation & Run Commands

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and configure GROQ_API_KEY, GEMINI_HYDROGEN_API_KEY (optional), GEMINI_API_KEY
python main.py
```

Open **[http://localhost:8000](http://localhost:8000)** (or **[http://127.0.0.1:8000](http://127.0.0.1:8000)**).

---

## 4. Three-Module Evaluation & Verification Commands

```powershell
# Run live Three-Module evaluation (RAG, Summarization, Literature Review only)
python -m app.evaluation

# Run offline corpus, FAISS completeness, isolation & provider configuration checks
python -m app.evaluation --skip-llm

# Build/verify operational 287,421-paper FAISS index
python -m app.dataset --build-faiss
```

Latest Live Three-Module Evaluation (`2026-12-11 21:46:23`, `live_three_module_run`):
- **Module 1 — RAG Question Answering (`24` Qs / `12` PDFs):** Faithfulness **`0.8952`** (`94/105`), Citation Accuracy **`0.9459`** (`35/37`), Isolation `True`, Abstention `12/12`.
- **Module 2 — Scientific Paper Summarization (`10` PDFs):** Factual Accuracy **`0.9322`** (`344/369`), Abstract-Only Guard `True`.
- **Module 3 — Multi-Paper Literature Review (`2` reviews / `10` PDFs):** Faithfulness **`0.9806`** (`101/103`), Citation Accuracy **`0.9726`** (`71/73`), Factual Accuracy **`0.9223`** (`95/103`).

Active Three-Module outputs in [`app/reports/`](app/reports/RESEARCHX_THREE_MODULE_EVALUATION_REPORT.md):
- [`app/reports/RESEARCHX_THREE_MODULE_EVALUATION_REPORT.md`](app/reports/RESEARCHX_THREE_MODULE_EVALUATION_REPORT.md)
- [`app/reports/RESEARCHX_THREE_MODULE_EVALUATION_RESULTS.json`](app/reports/RESEARCHX_THREE_MODULE_EVALUATION_RESULTS.json)
- [`app/reports/RESEARCHX_THREE_MODULE_ERROR_ANALYSIS.md`](app/reports/RESEARCHX_THREE_MODULE_ERROR_ANALYSIS.md)

---

## 5. REST API Overview

- `GET /api/health` — System health, dataset readiness & safe provider status
- `GET /api/providers/status` — Configured LLM provider telemetry summary
- `POST /api/search` — Operational hybrid BM25 + FAISS dense search (`top_k`: 5/10/20)
- `POST /api/upload` — Upload PDF, extract page chunks, run 4-tier canonical dedup & find related papers
- `GET /api/pdf/{paper_id}` — Serve local uploaded or cached PDF inline
- `POST /api/summary/individual` — Generate/fetch verified source-aware 17-part individual summary
- `POST /api/chat` — Isolated Selected-Paper RAG Chat (`individual`) or General Assistant (`general`)
- `POST /api/literature-review` — Synthesize comparative Selected-Paper Literature Review across unique IDs
- `GET /api/literature-review/pdf` & `/markdown` — Export comparative review as ReportLab PDF or Markdown
