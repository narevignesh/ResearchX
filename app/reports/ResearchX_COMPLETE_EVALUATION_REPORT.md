# ResearchX Complete Evaluation Report

- **Evaluation Timestamp:** 2026-12-09 21:46:17
- **Git Commit:** `fca6081` (working tree dirty: `True`)
- **Run Config:** `{"embedding_model": "all-MiniLM-L6-v2", "embedding_max_seq_length_search": 96, "embedding_max_seq_length_rag": 96, "chunk_size": 800, "chunk_overlap": 150, "rrf_k": 60, "retrieval_pool_size": 42, "retrieval_pool_override": 0}`
- **Library Versions:** `{"sentence-transformers": "6.2.0", "torch": "2.15.0", "faiss-cpu": "1.15.1", "rank-bm25": "0.2.2", "numpy": "2.4.6", "pymupdf": "2.1", "rouge-score": "0.1.2", "fastapi": "0.162.0"}`
- **Fixed-Input Hashes:** `{"retrieval_benchmark.json": "621276e00f590eeb95fd4c11b59f0f1acec974e72d590d7e483df1da6b97b988", "rag_qa_benchmark_100.json": "7cdcc97af5ed6899ba4889acea38a5c248b7830b0ae25e0e31d2018530d8bd8d", "FIVE_TARGET_PAPERS": "5ed13b8875497a8f06875bfbb1d42aa95697c395360472f1f0eb0a3e56966c4f", "RAG_QA_BENCHMARK": "2600942a0dab23d87f0e363110686f8ccc64e1ab1c9b325779949b8fb94bea18", "SEARCH_DOMAIN_QUERIES": "a776ceec758c7c9f9003708c24b733c0c7f4ee0e7535b90377eecdc20c1a6cc2"}`
- **Total Runtime:** `658.16 s`
- **Environment:** Python `3.11.9` on `Windows-10-10.0.26300-SP0` | Embeddings: `all-MiniLM-L6-v2`
- **Provider Architecture:** Primary `groq` (`openai/gpt-oss-120b`) -> Secondary `gemini_hydrogen` (`gemini-4-hydrogen`, `thinking_level=high`) -> Fallback `gemini` (`gemini-3.5-flash-lite`)

---

## 1. Executive Summary (Measured vs Qualitative Assessment)

| Category | Scope / Sample Size | Verdict | Measured Headline |
| :--- | :--- | :---: | :--- |
| A. Dataset Integrity | Read-only 287,421 SQLite rows | `PASS` | 287,421 unique, 0 duplicates, FTS5 consistent=True |
| B. Retrieval Quality | n=138 DB queries | `FAIL` | Weighted Hybrid MRR=0.4195, nDCG@10=0.3086, Warm=0.38ms |
| C. PDF & Canonical Dedup | Synthetic PDF + 1604.03169v2 | `PASS` | Page, author, DOI, arXiv, SHA-256 & provenance checks |
| D. Individual Summaries | 5 target studies + abs guard | `FAIL` | 4/5 passed |
| E. RAG & Selected-Paper Chat | n=7 core + n=100 (12 PDFs) | `FAIL` | Local7=6/7; 100-QA=80/88 (0.9091); Live7=5/7 |
| F. Literature Review & Exports | 5 canonical papers + exports | `PASS` | 16 sections, 12-col table=True, cited=5/5 |
| G. Mocked Provider Fault Matrix (Offline Only) | n=12 offline fault cases | `PASS` | 12/12 offline checks passed (live readiness checked separately) |
| H. End-to-End Workflow | 14-step workflow | `PARTIAL` | Automated local + live/cached stages |

## 2. Dataset Evaluation (Category A)

- **SQLite `quick_check`:** `ok` | **Unique Papers:** `287,421` | **Duplicates:** `0` | **Missing Titles / Abstracts:** `0 / 0`
- **FTS5 Sync:** `287,421` (`consistent=True`) | **Categories:** `147` | **Full FAISS Vectors:** `0`

## 3. Retrieval Evaluation (Category B)

- **Category status:** `FAILED` — Hybrid does not meet the stated quality goals.
- **Scope:** ALL queries (development run, not a held-out result) | **Queries:** 138 | **BM25 pool:** 42 | **Pool recall (upper bound for all methods):** `0.4258`
- **Label coverage:** `{"queries_in_benchmark_file": 138, "queries_with_labels_in_db": 138, "queries_evaluated": 138, "queries_dropped_no_labels_in_db": [], "query_cap_applied": null, "labels_total": 608, "labels_present_in_db": 608, "label_db_coverage": 1.0}`
- **Benchmark audit:** `{"queries": 138, "meets_min_queries": true, "domains": {"Medicine & Clinical Imaging": 30, "Biology & Quantitative Genomics": 30, "Physics & Quantum Information": 30, "Computer Science / AI": 48}, "meets_min_domains": true, "duplicate_queries": 0, "mean_relevant_per_query": 4.406, "queries_with_graded_labels": 138, "queries_with_two_independent_annotators": 0, "label_provenance": "unverified_provenance", "p@5_ceiling_estimate": 0.8812, "file_sha256": "621276e00f590eeb95fd4c11b59f0f1acec974e72d590d7e483df1da6b97b988"}`
- **Hybrid vs BM25 per query (MRR):** `{"queries_hybrid_better_mrr": 45, "queries_hybrid_worse_mrr": 12, "queries_equal_mrr": 81}`

| Method | P@5 (label ceiling) | P@10 | R@5 | R@10 | MRR | nDCG@10 | Dup | Avg / P50 / P95 ms | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SQLite FTS5 BM25 | 0.1406 (0.8812) | 0.1043 | 0.1989 | 0.2711 | 0.3369 | 0.2459 | 0.0 | 123.83 / 82.03 / 358.23 | `MEASURED` |
| Semantic Rerank (Pool) | 0.1681 (0.8812) | 0.1232 | 0.2292 | 0.3184 | 0.3921 | 0.293 | 0.0 | 997.73 / 944.42 / 1757.37 | `MEASURED` |
| Weighted Hybrid (Cosine+BM25+RRF) | 0.1725 (0.8812) | 0.1261 | 0.2333 | 0.3242 | 0.4195 | 0.3086 | 0.0 | 2135.27 / 2271.76 / 2893.1 | `MEASURED` |

- **Domain Disambiguation Accuracy:** `1.0` | **Cold Search:** `1978.61 ms` | **Warm Cached Search:** `0.38 ms`
- **How to Read These Retrieval Metrics:** `Precision@5` divides top-5 hits by 5 (TREC standard). `Recall@10` measures the fraction of ground-truth relevant papers found inside top-10, `MRR` measures how close the first relevant paper is to Rank 1, and `nDCG@10` weights relevant hits higher near the top. Because `Semantic Rerank` and `Weighted Hybrid` (`0.42 cosine + 0.24 RRF + 0.14 BM25 + 0.20 concept`, not pure RRF) operate over the bounded SQLite FTS5 BM25 candidate pool (`<= 42` candidates), measured `MRR` moves from `0.3369` -> `0.3921` -> `0.4195` and `nDCG@10` moves from `0.2459` -> `0.293` -> `0.3086`.

## 4. PDF Extraction & Canonical Deduplication (Category C)

- **Status:** `PASSED` | **Scope:** 1 synthetic 2-page PDF + canonical catalog 1604.03169v2
- **Verified Checks:** `{"pdf_extraction_success": true, "page_count_extracted": true, "author_affiliation_separated": true, "doi_detected": true, "arxiv_id_detected": true, "sha256_hash_valid": true, "chunk_provenance_valid": true, "canonical_exclusion_prevents_dup_in_search": true}`

## 5. Individual Summary Evaluation (Category D)

- **Status:** `FAILED` | **Avg 100-Pt Rubric:** `87.5/100` | **Abstract-Only Guard:** `True`
- *Qualitative Note:* Summary generation success does not imply 100% factual completeness; fact_coverage_ratio and hallucination_flags report observed verification signals.

| Paper ID | Status | Source Mode | Sections | Fact Coverage | Rubric (/100) | Citations | ROUGE-1 / ROUGE-L (vs Abstract) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1604.03169v2` | `PASSED` | pdf_fulltext | 14 | 1.0 | 100.0 | 3 | 0.3223 / 0.1782 |
| `2508.10817v1` | `PASSED` | pdf_fulltext | 10 | 0.8 | 87.0 | 1 | 0.2896 / 0.1616 |
| `2508.08317v1` | `FAILED` | pdf_fulltext | 14 | 0.0 | 68.0 | 4 | 0.2424 / 0.12 |
| `2601.17290v1` | `PASSED` | pdf_fulltext | 13 | 1.0 | 95.0 | 4 | 0.2798 / 0.1664 |
| `2509.12274v1` | `PASSED` | pdf_fulltext | 14 | 0.5 | 87.5 | 4 | 0.2801 / 0.1332 |

- **Unseen Cross-Domain Generalization Check (`2/2` passed):**
  - `2506.05167v2` (`PASSED`): sections=14, fact_coverage=0.6, citations=1 (valid=True)
  - `1906.09020v2` (`PASSED`): sections=13, fact_coverage=0.8, citations=3 (valid=True)

## 6. RAG & Selected-Paper Chat Evaluation (Category E)

- **Cross-Paper Isolation & Foreign ID Rejection:** `True`
- **Offline Local Grounding (`QA_01`..`QA_07`):** `6/7` (`FAILED`)
- **Multi-Paper 100-QA / 12-PDF Benchmark:** `ans=80/88` (`0.9091`), Page-Provenance Hit Rate=`0.9205`, Unanswerable Isolation=`12/12`, Isolation & Valid Pages=`100/100` (`PASSED`)
- **Live Selected-Paper Q&A (`QA_01`..`QA_07`):** `5/7` (`FAILED`), Avg Latency: `4232.68 ms`, Unanswerable Refused: `True`

## 7. Multi-Paper Literature Review Evaluation (Category F)

- **Status:** `PASSED` | **100-Pt Rubric:** `92.0/100` | **Review Type:** `Selected-Paper Literature Review` (labeled honest Selected-Paper Literature Review rather than systematic PRISMA review) | **Sections:** `16` | **12-Col Table Complete:** `True` | **MD Bytes:** `28047` | **PDF Export:** `True`

## 8. LLM Provider Architecture Evaluation (Category G)

- **3-Tier Offline Fault Matrix (`groq -> gemini_hydrogen -> gemini`):** `12/12` (`PASSED`)
- **Live Provider Readiness:** `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY.`

## 9. End-to-End Evaluation (Category H)

- **1-4. Topic Search, Discovery, Hybrid Ranking & Deduplication** [AUTOMATED_LOCAL]: `FAILED`
- **5-6. PDF Upload, PyMuPDF Extraction & Canonical Resolution** [AUTOMATED_LOCAL]: `PASSED`
- **7. Individual Paper Summary Generation** [LIVE_OR_CACHED]: `FAILED`
- **8-10. Selected-Paper Chat, RAG Retrieval & Citation Verification** [AUTOMATED_LOCAL+LIVE]: `FAILED`
- **11-14. Multi-Paper Selection, Literature Review, Comparison & Exports** [LIVE_OR_CACHED+AUTOMATED]: `PASSED`

## 10. Performance, Failed & Incomplete Items

- **Failed Categories:** `B_retrieval, D_summary, E_rag_chat`
- **Incomplete / Non-Run Items:**
  - H_end_to_end (PARTIAL)

## 11. Known Limitations & Final Verdict

- No full-corpus 287,421-paper FAISS index is built on disk; semantic reranking runs over SQLite FTS5 BM25 candidate pools and RAG uses per-paper FAISS indexes.
- Hybrid search blends weighted cosine similarity, RRF, BM25, and concept coverage (`0.42 / 0.24 / 0.14 / 0.20`), not pure RRF.
- Live LLM evaluation depends on configured API keys and upstream provider quotas.
- **Global Verdict:** `PARTIAL (WITH FAILURES)` (never `PASS` unless every category A–G passes).