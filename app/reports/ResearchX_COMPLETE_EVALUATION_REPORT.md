# ResearchX Complete Evaluation Report

- **Evaluation Timestamp:** 2026-12-08 22:52:18
- **Git Commit:** `b96d6a0`
- **Total Runtime:** `365.08 s`
- **Environment:** Python `3.11.9` on `Windows-10-10.0.26300-SP0` | Embeddings: `all-MiniLM-L6-v2`
- **Provider Architecture:** Primary `groq` (`openai/gpt-oss-120b`) -> Secondary `gemini_hydrogen` (`gemini-4-hydrogen`, `thinking_level=high`) -> Fallback `gemini` (`gemini-3.5-flash-lite`)

---

## 1. Executive Summary (Measured vs Qualitative Assessment)

| Category | Scope / Sample Size | Status | Measured Headline |
| :--- | :--- | :---: | :--- |
| A. Dataset Integrity | Read-only 287,421 SQLite rows | `PASSED` | 287,421 unique, 0 duplicates, FTS5 consistent=True |
| B. Retrieval Quality | n=25 DB queries | `PASSED` | Hybrid MRR=0.6, nDCG@10=0.4705, Warm=0.92ms |
| C. PDF & Canonical Dedup | Synthetic PDF + 1604.03169v2 | `PASSED` | Page, author, DOI, arXiv, SHA-256 & provenance checks |
| D. Individual Summaries | 5 target studies + abs guard | `FAILED` | 3/5 passed |
| E. RAG & Selected-Paper Chat | n=7 QA (`QA_01`..`QA_07`) | `PASSED` | Local=7/7; Live=6/7 (PARTIALLY_EVALUATED) |
| F. Literature Review & Exports | 5 canonical papers + exports | `PASSED` | 16 sections, 12-col table=True |
| G. 3-Tier LLM Provider Matrix | n=12 fault cases + live check | `PASSED` | 12/12 offline checks passed |
| H. End-to-End Workflow | 14-step workflow | `PARTIALLY_EVALUATED` | Automated local + live/cached stages |

## 2. Dataset Evaluation (Category A)

- **SQLite `quick_check`:** `ok` | **Unique Papers:** `287,421` | **Duplicates:** `0` | **Missing Titles / Abstracts:** `0 / 0`
- **FTS5 Sync:** `287,421` (`consistent=True`) | **Categories:** `147` | **Full FAISS Vectors:** `0`

## 3. Retrieval Evaluation (Category B)

| Method | Precision@5 | Recall@10 | MRR | nDCG@10 | Dup Rate | Avg ms (P95) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SQLite FTS5 BM25 | 0.12 | 0.4333 | 0.5033 | 0.4117 | 0.0 | 93.87 (376.12) | `PASSED` |
| Semantic Rerank (Pool) | 0.12 | 0.4333 | 0.5133 | 0.4233 | 0.0 | 715.66 (1118.93) | `PASSED` |
| Hybrid RRF | 0.1253 | 0.4333 | 0.6 | 0.4705 | 0.0 | 1590.76 (2262.42) | `PASSED` |

- **Domain Disambiguation Accuracy:** `1.0` | **Cold Search:** `1542.75 ms` | **Warm Cached Search:** `0.92 ms`
- **How to Read These Retrieval Metrics:** `Precision@5` measures the fraction of top-5 returned papers that are relevant, `Recall@10` measures the fraction of ground-truth relevant papers found inside top-10, `MRR` measures how close the first relevant paper is to Rank 1, and `nDCG@10` weights relevant hits higher when they appear near the top. Because `Semantic Rerank` and `Hybrid RRF` operate over the bounded SQLite FTS5 BM25 candidate pool (`<= 42` candidates), measured `MRR` moves from `0.5033` -> `0.5133` -> `0.6` and `nDCG@10` moves from `0.4117` -> `0.4233` -> `0.4705`.

## 4. PDF Extraction & Canonical Deduplication (Category C)

- **Status:** `PASSED` | **Scope:** 1 synthetic 2-page PDF + canonical catalog 1604.03169v2
- **Verified Checks:** `{"pdf_extraction_success": true, "page_count_extracted": true, "author_affiliation_separated": true, "doi_detected": true, "arxiv_id_detected": true, "sha256_hash_valid": true, "chunk_provenance_valid": true, "canonical_exclusion_prevents_dup_in_search": true}`

## 5. Individual Summary Evaluation (Category D)

- **Status:** `FAILED` | **Avg 100-Pt Rubric:** `87.5/100` | **Abstract-Only Guard:** `True`
- *Qualitative Note:* Summary generation success does not imply 100% factual completeness; fact_coverage_ratio and hallucination_flags report observed verification signals.

| Paper ID | Status | Source Mode | Sections | Fact Coverage | Rubric (/100) | Citations | ROUGE-1 / ROUGE-L (vs Abstract) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1604.03169v2` | `PASSED` | pdf_fulltext | 14 | 1.0 | 100.0 | 3 | 0.3223 / 0.1782 |
| `2508.10817v1` | `PASSED` | pdf_fulltext | 14 | 0.6 | 90.0 | 2 | 0.2408 / 0.1353 |
| `2508.08317v1` | `FAILED` | pdf_fulltext | 14 | 0.0 | 75.0 | 1 | 0.367 / 0.2304 |
| `2601.17290v1` | `FAILED` | pdf_fulltext | 14 | 0.4 | 85.0 | 2 | 0.3069 / 0.1888 |
| `2509.12274v1` | `PASSED` | pdf_fulltext | 14 | 0.5 | 87.5 | 4 | 0.2801 / 0.1332 |

## 6. RAG & Selected-Paper Chat Evaluation (Category E)

- **Cross-Paper Isolation & Foreign ID Rejection:** `True`
- **Offline Local Grounding (`QA_01`..`QA_07`):** `7/7` (`PASSED`)
- **Live Selected-Paper Q&A (`QA_01`..`QA_07`):** `6/7` (`PARTIALLY_EVALUATED`), Avg Latency: `13324.78 ms`, Unanswerable Refused: `True`

## 7. Multi-Paper Literature Review Evaluation (Category F)

- **Status:** `PASSED` | **100-Pt Rubric:** `92.0/100` | **Review Type:** `Selected-Paper Literature Review` (labeled honest Selected-Paper Literature Review rather than systematic PRISMA review) | **Sections:** `16` | **12-Col Table Complete:** `True` | **MD Bytes:** `28047` | **PDF Export:** `True`

## 8. LLM Provider Architecture Evaluation (Category G)

- **3-Tier Offline Fault Matrix (`groq -> gemini_hydrogen -> gemini`):** `12/12` (`PASSED`)
- **Live Provider Readiness:** `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY.`

## 9. End-to-End Evaluation (Category H)

- **1-4. Topic Search, Discovery, Hybrid Ranking & Deduplication** [AUTOMATED_LOCAL]: `PASSED`
- **5-6. PDF Upload, PyMuPDF Extraction & Canonical Resolution** [AUTOMATED_LOCAL]: `PASSED`
- **7. Individual Paper Summary Generation** [LIVE_OR_CACHED]: `FAILED`
- **8-10. Selected-Paper Chat, RAG Retrieval & Citation Verification** [AUTOMATED_LOCAL+LIVE]: `PARTIALLY_EVALUATED`
- **11-14. Multi-Paper Selection, Literature Review, Comparison & Exports** [LIVE_OR_CACHED+AUTOMATED]: `PASSED`

## 10. Performance, Failed & Incomplete Items

- **Failed Categories:** `D_summary`
- **Incomplete / Non-Evaluated Items:**
  - H_end_to_end (PARTIALLY_EVALUATED)

## 11. Known Limitations & Final Assessment

- Full-corpus 287,421-paper FAISS vector index is not built on disk; semantic reranking operates over candidate pools (`<= 42`) from SQLite FTS5.
- Live LLM evaluation completeness depends on configured API keys (specifically `GEMINI_HYDROGEN_API_KEY` when set) and upstream provider rate/quota limits.
- Per-summary token usage is not persisted inside existing SQLite summary cache entries (`NA`).
- **Final Consolidated Assessment:** `PARTIALLY_EVALUATED`.