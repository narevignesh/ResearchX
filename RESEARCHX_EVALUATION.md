# ResearchX System Evaluation & Verification Report

**Evaluation Timestamp:** 2026-12-06 21:18:20  
**LLM Provider & Model:** Google Gemini API (`google-genai` SDK, `models/gemini-3.5-flash-lite`, Status: `READY`)  
**Embedding Model:** Pretrained `all-MiniLM-L6-v2` (`sentence-transformers`)  
**Primary Dataset:** Complete Kaggle arXiv Scientific Research Papers Dataset (`data/arxiv_dataset.csv`)  
**PDF Report Output:** [`data/generated/ResearchX_Evaluation_Report.pdf`](data/generated/ResearchX_Evaluation_Report.pdf)

---

## A. Dataset & Index Quality (Measured)

| Metric | Measured Value |
| :--- | :--- |
| Original CSV Rows (`data/arxiv_dataset.csv`) | 287,421 |
| Unique Papers in SQLite (`data/researchx.db`) | 287,421 |
| SQLite FTS5 BM25 Indexed Records (`papers_fts`) | 287,421 |
| Missing Titles / Missing Abstracts | 0 / 0 |
| Distinct arXiv Categories | 147 (`cs.LG`: 80,452; `cs.CV`: 71,106; `cs.CL`: 37,251; `cs.AI`: 28,726) |
| Full-Corpus FAISS Vectors | 0 (build via `python -m app.dataset --build-faiss`; live candidate reranking active) |

---

## B. Retrieval Quality (25 DB-Verified Benchmark Queries)

Executed via `python -m app.evaluation --export-pdf`:

| Method | Precision@5 | Precision@10 | Recall@5 | MRR | NDCG@10 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQLite FTS5 BM25 Baseline** | 0.2627 | 0.2400 | 0.3933 | 0.5200 | 0.4088 | 185.42 ms |
| **Hybrid (BM25 + `all-MiniLM-L6-v2` + RRF + Domain Guards)** | 0.2627 | 0.2400 | 0.3933 | **0.5600** | **0.4305** | 369.46 ms |
| **Full-Corpus FAISS Semantic Only** | Not Evaluated | — | — | — | — | Full FAISS index not built on disk |

- **Domain Guard Checks:** `plant disease detection` (5 returned, 0 off-domain hits, Passed) and `blood cancer detection using deep learning` (5 returned, 0 off-domain hits, Passed).

---

## C–F. Verification, Summaries, Chat/RAG, Literature Review & Latency

| Area | Measured Result |
| :--- | :--- |
| **Individual Summary (`2508.17216v1`, `pdf_fulltext`)** | 17 sections rendered (1 empty section suppressed, sequential numbering verified), single-paragraph Executive Summary, `verification_status: verified`, `citation_checks_passed: true`, 13,942.9 ms cold / 740.9 ms cached |
| **ROUGE-L Summary Benchmark** | Not Evaluated (`summary_benchmark.json` IDs do not match indexed DB subset) |
| **RAG & Selected-Paper Chat** | Chunk isolation verified (`true`), General mode answered (`2,516.1 ms`), Selected-paper mode verified with citations (`chat_verification_status: verified`), external `qa_benchmark.json` Not Evaluated |
| **Literature Review (`blood cancer detection`, 4 papers)** | 18 sections rendered (2 empty sections suppressed, dynamic sequential numbering valid), `verification_status: verified`, 4 comparison table rows, 18,277 bytes Markdown, valid ReportLab PDF exported |
| **System Performance** | Cold hybrid search `818.93 ms`, warm cached search `0.40 ms` |

---

## G. Automated Test Suite Results

Executed via `python -m pytest tests/ -v`:

| Test File | Tests | Result | Scope Verified |
| :--- | :---: | :---: | :--- |
| `tests/test_search.py` | 7 | **7 Passed** | 287,421 DB integrity, 5/10/20 topic counts, domain precision, non-padding, benchmark & missing-benchmark `Not Evaluated` |
| `tests/test_rag.py` | 5 | **5 Passed** | Upload PDF extraction & isolation, cross-paper isolation, `DocumentIsolationError`, hash guard & cache invalidation, summary number/citation verification |
| `tests/test_chat.py` | 5 | **5 Passed** | Strict mode enforcement (`individual`/`general`), invalid/missing keys, live selected-paper + general chat, chat verification, contamination abort |
| `tests/test_application.py` | 4 | **4 Passed** | 4 UI routes + zero internal leaks/chips, 404 on removed routes (`/evaluation`, `/api/summary/combined`), 5/10/20 workflows + PDF streaming (`1604.03169v2`), E2E upload workflow, literature review MD/PDF parity, CLI PDF export |
| **Total** | **21** | **21 Passed** | **0 Failed, 0 Skipped (`140.99s` in evaluation run)** |
