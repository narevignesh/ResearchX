# ResearchX Archive Directory

This directory contains retired prototype scripts preserved for historical reference and auditability.

## Archived Files

### 1. `generate_dataset.py`
- **Original Purpose:** Early mock dataset generator used before the full Kaggle arXiv dataset was downloaded and indexed.
- **Reason for Retirement:** Superseded by the complete 287,421-record Kaggle arXiv dataset managed via SQLite FTS5 database (`dataset/researchx_papers.db`) and FAISS index (`vector_store/arxiv_faiss.index`).
- **Date Archived:** November 2026

### 2. `test_researchx.py`
- **Original Purpose:** Legacy unit tests designed for the early synthetic CSV prototypes (`cleaned_dataset.csv`, `invalid_records.csv`).
- **Reason for Retirement:** Replaced by modern, production-grade test suites in `tests/`:
  - `tests/test_search_relevance.py` (Validates BM25 + FAISS hybrid retrieval & relevance ranking)
  - `tests/test_anti_contamination.py` (Verifies dataset hygiene and zero data contamination)
  - `tests/test_summaries_and_chat.py` (Verifies 19-section summaries, executive syntheses, and chatbot modes)
  - `tests/test_pdf_upload_workflow.py` (Validates end-to-end PDF analysis, metadata extraction, and chunk indexing)
- **Date Archived:** November 2026
