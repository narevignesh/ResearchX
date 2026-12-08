# ResearchX Complete Evaluation Report

- **Evaluation Timestamp:** 2026-12-08 09:43:08
- **Git Commit:** `e66f8ef`
- **Total Runtime:** `199.36 s`
- **Environment:** Python `3.11.9` on `Windows-10-10.0.26300-SP0` | Embeddings: `all-MiniLM-L6-v2`
- **Provider Architecture:** Primary `groq` (`openai/gpt-oss-120b`) -> Secondary `gemini_hydrogen` (`gemini-4-hydrogen`, `thinking_level=high`) -> Fallback `gemini` (`gemini-3.5-flash-lite`)

---

## 1. Executive Summary (Measured vs Qualitative Assessment)

| Category | Scope / Sample Size | Status | Measured Headline |
| :--- | :--- | :---: | :--- |
| A. Dataset Integrity | Read-only 287,421 SQLite rows | `PASSED` | 287,421 unique, 0 duplicates, FTS5 consistent=True |
| B. Retrieval Quality | n=25 DB queries | `PASSED` | Hybrid MRR=0.56, nDCG@10=0.4305, Warm=0.47ms |
| C. PDF & Canonical Dedup | Synthetic PDF + 1604.03169v2 | `PASSED` | Page, author, DOI, arXiv, SHA-256 & provenance checks |
| D. Individual Summaries | 5 target studies + abs guard | `PASSED` | 5/5 passed |
| E. RAG & Selected-Paper Chat | n=7 QA (`QA_01`..`QA_07`) | `PASSED` | Local=7/7; Live=7/7 (PASSED) |
| F. Literature Review & Exports | 5 canonical papers + exports | `PASSED` | 18 sections, 12-col table=True |
| G. 3-Tier LLM Provider Matrix | n=12 fault cases + live check | `PASSED` | 12/12 offline checks passed |
| H. End-to-End Workflow | 14-step workflow | `PASSED` | Automated local + live/cached stages |

## 2. Dataset Evaluation (Category A)

- **SQLite `quick_check`:** `ok` | **Unique Papers:** `287,421` | **Duplicates:** `0` | **Missing Titles / Abstracts:** `0 / 0`
- **FTS5 Sync:** `287,421` (`consistent=True`) | **Categories:** `147` | **Full FAISS Vectors:** `0`

## 3. Retrieval Evaluation (Category B)

| Method | Precision@5 | Precision@10 | Recall@5 | Recall@10 | F1@5 | MRR | nDCG@10 | Avg ms (P50 / P95) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SQLite FTS5 BM25 | 0.2627 | 0.24 | 0.3933 | 0.3933 | 0.2622 | 0.52 | 0.4088 | 250.36 (174.85 / 431.92) | `PASSED` |
| Semantic Rerank (<=42 Pool) | 0.2627 | 0.24 | 0.3933 | 0.3933 | 0.2622 | 0.54 | 0.4157 | 359.01 (191.93 / 875.38) | `PASSED` |
| Hybrid RRF | 0.2627 | 0.24 | 0.3933 | 0.3933 | 0.2622 | 0.56 | 0.4305 | 652.88 (287.49 / 1841.53) | `PASSED` |

- **Domain Disambiguation Accuracy:** `1.0` | **Cold Search:** `1140.38 ms` | **Warm Cached Search:** `0.47 ms`
- **How to Read These Retrieval Metrics:** `P@k` (Precision) measures the fraction of top-k returned papers that are relevant, `R@k` (Recall) measures the fraction of ground-truth relevant papers found inside top-k, `MRR` measures how close the first relevant paper is to Rank 1, and `nDCG@10` weights relevant hits higher when they appear near the top. Because `Semantic Rerank` and `Hybrid RRF` operate over the bounded SQLite FTS5 BM25 candidate pool (`<= 42` candidates), set-level `P@5` and `R@5` remain constant while `MRR` (`0.52 -> 0.54 -> 0.56`) and `nDCG@10` (`0.4088 -> 0.4157 -> 0.4305`) improve monotonically by pushing true positives closer to Rank 1.

## 4. PDF Extraction & Canonical Deduplication (Category C)

- **Status:** `PASSED` | **Scope:** 1 synthetic 2-page PDF + canonical catalog 1604.03169v2
- **Verified Checks:** `{"pdf_extraction_success": true, "page_count_extracted": true, "author_affiliation_separated": true, "doi_detected": true, "arxiv_id_detected": true, "sha256_hash_valid": true, "chunk_provenance_valid": true, "canonical_exclusion_prevents_dup_in_search": true}`

## 5. Individual Summary Evaluation (Category D)

- **Status:** `PASSED` | **Abstract-Only Guard:** `True` | **Token Usage:** `NOT_EVALUATED (not stored per cached summary)`
- *Qualitative Note:* Summary generation success does not imply 100% factual completeness; fact_coverage_ratio and hallucination_flags report observed verification signals.

| Paper ID | Status | Source Mode | Sections | Fact Coverage | Citations | ROUGE-1 / ROUGE-L (vs Abstract) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1604.03169v2` | `PASSED` | pdf_fulltext | 17 | 1.0 | 3 | 0.2166 / 0.1297 |
| `2508.10817v1` | `PASSED` | pdf_fulltext | 17 | 1.0 | 3 | 0.1281 / 0.0759 |
| `2508.08317v1` | `PASSED` | pdf_fulltext | 17 | 1.0 | 3 | 0.1819 / 0.1161 |
| `2601.17290v1` | `PASSED` | pdf_fulltext | 17 | 0.8 | 2 | 0.2548 / 0.1508 |
| `2509.12274v1` | `PASSED` | pdf_fulltext | 7 | 0.75 | 1 | 0.2 / 0.0941 |

## 6. RAG & Selected-Paper Chat Evaluation (Category E)

- **Cross-Paper Isolation & Foreign ID Rejection:** `True`
- **Offline Local Grounding (`QA_01`..`QA_07`):** `7/7` (`PASSED`)
- **Live Selected-Paper Q&A (`QA_01`..`QA_07`):** `7/7` (`PASSED`), Avg Latency: `4479.44 ms`, Unanswerable Refused: `True`

## 7. Multi-Paper Literature Review Evaluation (Category F)

- **Status:** `PASSED` | **Review Type:** `Selected-Paper Literature Review` (qualitative accuracy: labeled honest Selected-Paper Literature Review rather than systematic PRISMA review) | **Sections:** `18` | **12-Col Table Complete:** `True` | **MD Bytes:** `35011` | **PDF Export:** `True`

## 8. LLM Provider Architecture Evaluation (Category G)

- **3-Tier Offline Fault Matrix (`groq -> gemini_hydrogen -> gemini`):** `12/12` (`PASSED`)
- **Live Provider Readiness:** `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY.`

## 9. End-to-End Evaluation (Category H)

- **1-4. Topic Search, Discovery, Hybrid Ranking & Deduplication** [AUTOMATED_LOCAL]: `PASSED`
- **5-6. PDF Upload, PyMuPDF Extraction & Canonical Resolution** [AUTOMATED_LOCAL]: `PASSED`
- **7. Individual Paper Summary Generation** [LIVE_OR_CACHED]: `PASSED`
- **8-10. Selected-Paper Chat, RAG Retrieval & Citation Verification** [AUTOMATED_LOCAL+LIVE]: `PASSED`
- **11-14. Multi-Paper Selection, Literature Review, Comparison & Exports** [LIVE_OR_CACHED+AUTOMATED]: `PASSED`

## 10. Performance, Failed & Incomplete Items

- **Failed Categories:** `None`
- **Incomplete / Non-Evaluated Items:**

## 11. Known Limitations & Final Assessment

- Full-corpus 287,421-paper FAISS vector index is not built on disk; semantic reranking operates over candidate pools (`<= 42`) from SQLite FTS5.
- Live LLM evaluation completeness depends on configured API keys (specifically `GEMINI_HYDROGEN_API_KEY` when set) and upstream provider rate/quota limits.
- Per-summary token usage is not persisted inside existing SQLite summary cache entries (`NOT_EVALUATED`).
- **Final Consolidated Assessment:** `PASSED`.