# ResearchX — Autonomous Scientific Literature Analysis Assistant

ResearchX is a FastAPI + Google Gemini + Sentence-Transformers academic research platform built over the **287,421-paper Kaggle arXiv dataset**. It implements two explicit selection-preserving research workflows (Topic Search and Research PDF Upload), hybrid BM25 + semantic retrieval, isolated single-paper RAG with answer & summary verification, dynamic individual academic summaries (omitting unsupported sections), multi-paper systematic literature reviews, and a standalone CLI evaluation PDF generator.

---

## 1. Core Features & Workflows

- **Workflow A — Search by Topic:** Search across 287,421 indexed records choosing **5 (default), 10, or 20 papers**, review match reasons and relevance scores, select/deselect papers, inspect individual summaries and isolated chat, and generate a multi-paper Literature Review using the exact selected papers.
- **Workflow B — Upload a Research PDF:** Upload a `.pdf` file, extract full reading-order text and concepts via PyMuPDF into an isolated document store, keep the **Original Uploaded PDF** strictly first in results alongside **5 (default), 10, or 20 similar dataset papers**, select/deselect studies, and carry selections cleanly across Summary & Chat and Literature Review.
- **Individual Academic Summaries + Verification (`app/analysis.py`):** Generates an Executive Summary plus up to 18 dynamically numbered body sections (20 total possible with Paper Information and Executive Summary), automatically omits unsupported sections without leaving empty placeholders or numbering gaps, and verifies claims, model names, datasets, metrics, and citations against extracted chunks with controlled regeneration.
- **Strict Selected-Paper Chat + Separate General AI Mode (`app/rag.py`):** Filters retrieval strictly by `paper_id` and `document_hash`, aborts on cross-paper contamination (`DocumentIsolationError`), verifies generated chat answers against retrieved evidence chunks, and offers **General AI Assistant** as an explicitly selected separate mode.
- **Systematic Literature Review (`app/analysis.py`):** Synthesizes only the user's selected papers (including uploaded PDFs), separates Author-Reported Limitations, Evidence-Supported Limitations, and AI-Inferred Research Opportunities cleanly, renders wrapped comparison tables, omits empty sections with dynamic numbering, and exports Markdown + PDF with page numbers.
- **Standalone CLI Evaluation (`app/evaluation.py`):** Exports `data/generated/ResearchX_Evaluation_Report.pdf` via CLI without adding Evaluation clutter to the 4-page web UI.

---

## 2. Project Structure

```text
ResearchX/
├── app/
│   ├── main.py              # FastAPI server, 4 HTML routes & unified JSON REST API
│   ├── config.py            # Environment, paths, Gemini & retrieval settings
│   ├── database.py          # SQLite + FTS5 + summary/literature caches
│   ├── dataset.py           # Kaggle CSV ingestion & batched FAISS index builder
│   ├── retrieval.py         # Sentence-Transformers + BM25 + RRF + domain validation
│   ├── pdf_processor.py     # PyMuPDF extraction, hash cache & upload registry
│   ├── ai_engine.py         # Official google-genai SDK wrapper + startup checks
│   ├── rag.py               # Document-isolated RAG, chat verification & modes
│   ├── analysis.py          # Individual summaries, verification & literature review
│   ├── evaluation.py        # Standalone CLI evaluation & PDF report builder
│   ├── templates/           # 4 pages: index.html, search.html, summary.html, literature.html
│   └── static/              # Responsive CSS & workflow-preserving JS controller
├── data/
│   ├── arxiv_dataset.csv    # Complete 287,421-row Kaggle arXiv CSV (gitignored)
│   ├── researchx.db         # SQLite DB + FTS5 + summary/review caches (gitignored)
│   ├── vector_store/        # Optional FAISS index manifest
│   ├── uploads/             # Uploaded & cached arXiv PDFs (gitignored)
│   └── generated/           # Benchmark datasets & CLI evaluation PDF outputs
├── tests/
│   ├── test_search.py
│   ├── test_rag.py
│   ├── test_chat.py
│   └── test_application.py
├── .env
├── .env.example
├── .gitignore
├── main.py                  # Root launcher (`python main.py`)
├── requirements.txt
├── README.md
└── RESEARCHX_EVALUATION.md
```

---

## 3. Windows PowerShell Installation & Run Commands

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
python main.py
```

Open **[http://localhost:8000](http://localhost:8000)** (or **[http://127.0.0.1:8000](http://127.0.0.1:8000)**).

---

## 4. Automated Testing & Standalone CLI Evaluation

```powershell
python -m pytest tests/ -v
python -m app.evaluation --export-pdf
```

The CLI evaluation command exports [`data/generated/ResearchX_Evaluation_Report.pdf`](data/generated/ResearchX_Evaluation_Report.pdf) and [`data/generated/evaluation_metrics.json`](data/generated/evaluation_metrics.json).

---

## 5. REST API Overview

- `GET /api/health` — Gemini configuration/model check & dataset counts
- `POST /api/search` — Hybrid BM25 + Sentence-Transformer search (`top_k`: 5/10/20)
- `POST /api/upload` — Upload PDF, isolate index, extract concepts & retrieve similar papers
- `GET /api/pdf/{paper_id}` — Stream local uploaded or cached arXiv PDF
- `POST /api/summary/individual` — Generate/fetch verified individual summary
- `POST /api/chat` — Isolated Selected-Paper Chat (`individual`) or General AI Assistant (`general`)
- `POST /api/literature-review` — Generate verified systematic literature review across selected papers
- `GET /api/literature-review/pdf` & `/markdown` — Export literature review
