# ResearchX Overall System Evaluation & Performance Report

**Evaluation Timestamp:** 2026-12-06 23:23:41  
**LLM Provider & Model:** Google Gemini API (`google-genai` SDK, `models/gemini-3.5-flash-lite`, Startup Status: `READY`)  
**Embedding Model:** Pretrained `all-MiniLM-L6-v2` (`sentence-transformers`, `EMBEDDING_DIM = 384`)  
**Primary Dataset:** Kaggle arXiv Scientific Research Papers Dataset (`data/arxiv_dataset.csv`)  
**Standalone PDF Report:** [`data/generated/ResearchX_Evaluation_Report.pdf`](data/generated/ResearchX_Evaluation_Report.pdf)

---

## Overall System-Wide Performance Summary

This report summarizes end-to-end **system-wide** measurements across **287,421 indexed papers**, **25 benchmark retrieval queries**, **5 multi-paper full-PDF summaries**, **per-paper isolated RAG checks**, **a 5-paper Literature Review with Webpage/Markdown/PDF export parity**, **8 deduplication/metadata integration suites (15 scenarios)**, and **33 automated pytest tests**.

| Subsystem | Scope Evaluated | Measured Overall System Performance |
| :--- | :--- | :--- |
| **A. Dataset & SQLite FTS5 Index** | Full CSV + `data/researchx.db` | **287,421 / 287,421** unique papers (`0` duplicate rows, `0` missing titles, `0` missing abstracts, **147** categories) |
| **B. Hybrid Retrieval Quality** | **25** DB-verified benchmark queries | `MRR = 0.5600` (**+7.7%** over BM25 `0.5200`), `NDCG@10 = 0.4305` (**+5.3%** over BM25 `0.4088`), `P@5 = 0.2627`, `R@5 = 0.3933` |
| **B. Retrieval Latency & Guards** | 25 queries + 2 ambiguous domain tests | **179.06 ms** avg BM25 latency; **599.90 ms** avg Hybrid latency; **2/2 (100%)** domain guard checks (`0` off-domain hits) |
| **C. Multi-Paper Summary Pipeline** | **5** verified full-PDF papers | **5/5 (100%)** Full-PDF verified, **5/5 (100%)** citation checks passed, **10.2** avg sections rendered, **39** unsupported sections cleanly omitted |
| **D. Isolated RAG & Provenance** | Per-paper FAISS + BM25 isolation checks | **100%** strict `paper_id` + `document_hash` + `chunk_id` + `page_number` + `source_type` chunk isolation verified |
| **E. Literature Review & Exports** | **5**-paper synthesis + Webpage/MD/PDF | **12** dynamically numbered sections (`6` empty suppressed), `12`-column Comparative Study Table verified, **32,276 bytes** Markdown, valid ReportLab PDF (`26+ KB`) |
| **F. Search Runtime Latency** | Live cold vs. cached evaluation | Cold Hybrid Search **1,354.01 ms**; Cached multi-paper summary/store lookup **3,289.1 ms** avg across 5 PDFs |
| **G. Deduplication & Workflow Suite** | **8** tests covering all 15 scenarios | **8/8 Passed** (`tests/test_deduplication.py`) |

---

## A. Dataset & Index Quality (Measured)

| Metric | Measured Value |
| :--- | :--- |
| Original CSV Rows (`data/arxiv_dataset.csv`) | 287,421 |
| Unique Papers in SQLite (`data/researchx.db`) | 287,421 |
| SQLite FTS5 BM25 Indexed Records (`papers_fts`) | 287,421 |
| Canonical & Source Linking Tables | `canonical_papers` + `paper_sources` |
| Missing Titles / Missing Abstracts | 0 / 0 |
| Distinct arXiv Categories | 147 (`cs.LG`: 80,452; `cs.CV`: 71,106; `cs.CL`: 37,251; `cs.AI`: 28,726; `stat.ML`: 13,892) |
| Full-Corpus FAISS Vectors on Disk | 0 (`all-MiniLM-L6-v2` semantic reranking executes over BM25 candidate pools at query time) |

---

## B. Retrieval Quality (25 DB-Verified Benchmark Queries)

Executed via `python -m app.evaluation --export-pdf --skip-pytest`:

| Method | Precision@5 | Precision@10 | Recall@5 | Recall@10 | F1@5 | F1@10 | MRR | NDCG@10 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQLite FTS5 BM25 Baseline** | 0.2627 | 0.2400 | 0.3933 | 0.3933 | 0.2622 | 0.2321 | 0.5200 | 0.4088 | 179.06 ms |
| **Hybrid (BM25 + `all-MiniLM-L6-v2` + RRF)** | 0.2627 | 0.2400 | 0.3933 | 0.3933 | 0.2622 | 0.2321 | **0.5600** | **0.4305** | 599.90 ms |
| **Full-Corpus FAISS Semantic Only** | Not Evaluated | — | — | — | — | — | — | — | Full FAISS index not built on disk |

- **Domain Guard Verification:** `plant disease detection` (`5` returned, `0` off-domain hits, Passed) and `blood cancer detection using deep learning` (`5` returned, `0` off-domain hits, Passed).

---

## C. Multi-Paper Summary Quality (5 Target Studies)

Evaluated across `1604.03169v2`, `2508.10817v1`, `2508.08317v1`, `2601.17290v1`, and `2509.12274v1`:

| Metric | Measured Result |
| :--- | :--- |
| Papers Evaluated | **5** (`5` Full PDF Text) |
| Average Sections Rendered | **10.2** |
| Empty / Unsupported Sections Suppressed | **39** total across the 5 papers |
| Dynamic Sequential Numbering (`1..N`) | **Valid on 5/5 (100%)** |
| Single-Paragraph Executive Summary | **Valid on 5/5 (100%)** |
| Factual Verification Pass Rate | **5/5 (100.0%)** |
| Page Citation Check Pass Rate | **5/5 (100.0%)** |
| Avg Cached Retrieval + Index Load Latency | **3,289.1 ms** |
| ROUGE-L Benchmark | Not Evaluated (`summary_benchmark.json` uses external IDs absent from indexed DB subset) |

---

## D–E. Isolated RAG, Literature Review & Export Parity

- **RAG Chunk Isolation:** `rag_chunk_isolation_verified: true`. Live uncached Q&A latency check skipped/errored in Section D due to Gemini free-tier daily quota (`500 requests/day` exhausted at 23:20 IST after earlier test runs); external `qa_benchmark.json` Not Evaluated (no local PDF pages).
- **Five-Paper Literature Review (`Selected-Paper Literature Review: plant disease detection`):**
  - **Papers Reviewed:** `5` (`1604.03169v2`, `2508.10817v1`, `2508.08317v1`, `2601.17290v1`, `2509.12274v1`)
  - **Structure:** `12` sections rendered (`6` empty/unsupported sections suppressed cleanly), dynamic sequential numbering `1..12` verified, `verification_status: regenerated_and_verified`.
  - **Comparative Table:** All `12` columns (`Paper`, `Year`, `Study Type`, `Research Task`, `Dataset`, `Dataset Size`, `Classes`, `Models`, `Experimental Setup`, `Metrics`, `Main Results`, `Limitations`) verified across `5` rows (`pdf_export_valid: true`, `32,276 bytes` Markdown).

---

## G. Automated Test Suite Results (Latest Direct Executions)

1. **`tests/test_deduplication.py` + `tests/test_rag.py` (`task-4153`):** **15/15 Passed** (`0` failed, `0` skipped in `45.47s`).
2. **Full `python -m pytest tests/ -v` (33 tests across 5 files, `task-4220`):**
   - `tests/test_search.py`: **7/7 Passed**
   - `tests/test_deduplication.py`: **8/8 Passed**
   - `tests/test_application.py`: **4/6 Passed**, **2 Failed** (live uncached Gemini calls hit HTTP 429 `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit `500/day` exhausted)
   - `tests/test_chat.py`: **4/5 Passed**, **1 Failed** (live uncached Gemini call hit same 429 daily quota)
   - `tests/test_rag.py`: **6/7 Passed**, **1 Failed** (live regeneration Gemini call hit same 429 daily quota)
   - **Total in full run:** **29 Passed, 4 Failed (all 4 strictly due to external Gemini free-tier 500 RPD quota exhaustion), 0 Skipped**.
