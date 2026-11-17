# ResearchX Changelog

All notable changes, architectural corrections, and feature enhancements to ResearchX are documented in this file.

---

## [2.2.0] - November 2026 - Major System Upgrade & Comprehensive Audit

### Added
- **Workflow A (Uploaded PDF Direct Analysis):** User-uploaded research papers are now directly parsed using PyMuPDF (`fitz`), registered in `UploadedPaperRegistry`, indexed into isolated `DocumentChunkStore` indices, summarized in 19 standardized sections, and grounded in chatbot interactions without being replaced by arXiv topic searches.
- **Page 1 Font-Size Span Analysis:** Introspects span font sizes to accurately isolate titles, author lists, and abstracts, completely eliminating arXiv header stamp interference.
- **Table and Caption Extraction:** Integrates `page.find_tables()` and regex caption matching for tables and figures.
- **Continuous Normalized Relevance Scoring:** Replaced discrete score plateaus (`0.98`, `0.95`, `0.92`, `0.88`, `0.85`) with a continuous mathematical formulation:
  $$\text{Relevance} = 0.45 \cdot S_{rrf} + 0.30 \cdot C_{title} + 0.15 \cdot C_{abstract} + \text{Bonus} - \text{Penalty}$$
- **Deduplication Engine:** Normalizes arXiv IDs and titles to prevent duplicated records in search results.
- **19 Standardized Sections for Combined Summaries:** Complete cross-paper synthesis with a Markdown comparison table comparing Document IDs, Models, Datasets, and Advantages.
- **7 Canonical Chapters for Systematic Literature Review:** Restructured literature review into 7 chapters with IEEE/APA bibliographical formatting and publication-grade ReportLab PDF export.
- **Four Distinct Chatbot Modes:** Explicit support for `auto`, `individual`, `collection`, and `general` educational explanations.
- **FastAPI Endpoints:** Added `POST /api/upload/analyze-pdf`, `GET /api/upload/papers`, `GET /api/upload/paper/{paper_id}`, and enhanced `POST /api/search/upload-pdf` with workflow modes.
- **Comprehensive Canonical Documentation:** Created 10 specialized technical guides in `docs/` covering architecture, installation, search, PDF extraction, RAG, providers, API, and tests.
- **Archive Directory:** Archived obsolete prototype files (`generate_dataset.py`, `test_researchx.py`) with full documentation.

### Fixed
- **CRITICAL Defect:** Fixed uploaded PDFs being discarded and redirected to generic arXiv topic searches.
- **Chatbot Method Signature Bug:** Fixed `ResearchAnalysisService.answer_question()` `TypeError` when called with empty paper lists.
- **Summary Section Duplication:** Fixed frontend regex to cleanly strip Section 1 Executive Summary from body to avoid repeating with executive summary highlight card.
- **Windows Address Resolution:** Added clear console notices warning that `0.0.0.0:8000` causes `ERR_ADDRESS_INVALID` on Windows, guiding users to `http://localhost:8000` or `http://127.0.0.1:8000`.

---

## [2.1.0] - November 2026 - RAG Optimization & Comparative Evaluation

### Added
- Implementation and comparative evaluation of top 4 RAG architectures:
  1. Advanced Combo RAG (Winner: 93.3% accuracy, 96.4% faithfulness, 198.4 ms latency)
  2. Parent-Child RAG
  3. Hybrid + Cross-Encoder Reranking RAG
  4. Naive FAISS RAG (Baseline)
- Corrective RAG (CRAG) confidence evaluator and missing-evidence abortion.
- 50-question empirical scientific benchmark evaluation harness.
