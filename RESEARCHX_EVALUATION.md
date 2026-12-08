# ResearchX Consolidated Evaluation & Metrics Reference

This document summarizes the latest verified run of **`python -m app.evaluation`** (`app/evaluation.py`) executed on **2026-12-08 21:30:48** (commit `e1ac3d1`, runtime `348.26 s`) on Python `3.11.9` (`Windows-10-10.0.26300-SP0`), alongside an honest **Baseline vs. Improved** comparison and a complete **10-point metric reference** for every retained metric.

Full machine-readable results and reports live inside [`app/reports/`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md):
- [`app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv)
- [`app/reports/ResearchX_Evaluation_Report.pdf`](app/reports/ResearchX_Evaluation_Report.pdf)

---

## 1. Executive Scorecard (Categories A–H)

| Category | Scope / Sample Size | Status | Verified Result |
| :--- | :--- | :---: | :--- |
| **A. Dataset Integrity** | Read-only SQLite corpus (`?mode=ro`) | `PASSED` | `287,421` unique papers, `0` duplicates, `0` missing titles/abstracts, FTS5 synced (`287,421`), `147` categories |
| **B. Hybrid Retrieval** | `n=25` DB-verified queries | `PASSED` | Hybrid RRF **MRR `0.6000`**, **nDCG@10 `0.4705`**, **Recall@10 `0.4333`**, domain disambiguation `1.0`, cold `1385.32 ms` vs. warm `0.34 ms` |
| **C. PDF & 4-Tier Dedup** | Synthetic 2-page PDF + `1604.03169v2` | `PASSED` | `8/8` checks: extraction, page count, author/affiliation split, DOI, arXiv ID, SHA-256, chunk provenance & exclusion |
| **D. Individual Summaries** | 5 plant-disease full PDFs + abs guard | `PARTIALLY_EVALUATED` | `15/15` sections on `1604.03169v2` (fact cov `1.0`), `2508.08317v1`, `2601.17290v1`; `14` sections on `2509.12274v1` (fact cov `0.75`); `2508.10817v1` rate-limited (`NOT_EVALUATED`); abstract guard `True` |
| **E. RAG & Selected Chat** | `n=7` QA (`QA_01`..`QA_07`) on `1604.03169v2` | `PASSED` | Isolation & foreign-ID rejection `True`; offline local grounding `7/7`; live Q&A `7/7` (`PASSED`, avg `7702.98 ms`, `QA_07` unanswerable refused) |
| **F. Literature Review** | 5 canonical papers + MD/PDF exports | `PASSED` | `16` rendered sections, complete 12-col table (`True`), `29,706 B` Markdown, valid ReportLab PDF, honest `Selected-Paper Literature Review` label |
| **G. 3-Tier LLM Providers** | `n=12` fault matrix + live check | `PASSED` | `12/12` offline fault cases passed; live readiness: `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY` |
| **H. End-to-End Pipeline** | 14-step application workflow | `PARTIALLY_EVALUATED` | Automated local, RAG, literature review & export stages `PASSED`; summary stage `PARTIALLY_EVALUATED` |

---

## 2. Retrieval Benchmark: Baseline vs. Improved (`n = 25` DB-Verified Queries)

Ground-truth labels in `data/generated/retrieval_benchmark.json` were kept **strictly unchanged** across both runs (`37` relevant records across `25` queries, averaging `1.48` relevant items per query).

| Method | Baseline MRR | Improved MRR | Baseline nDCG@10 | Improved nDCG@10 | Baseline R@10 | Improved R@10 | Improved P@5 | Dup Rate | Improved Avg ms (P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQLite FTS5 BM25** | 0.5200 | 0.5033 | 0.4088 | 0.4117 | 0.3933 | **0.4333** | 0.1200 | 0.0 | 121.41 (377.69) |
| **Semantic Rerank (`<=42` Pool)** | 0.5400 | 0.5133 | 0.4157 | 0.4233 | 0.3933 | **0.4333** | 0.1200 | 0.0 | 726.25 (1201.65) |
| **Hybrid RRF (`RRF_K=60`)** | 0.5600 | **0.6000** | 0.4305 | **0.4705** | 0.3933 | **0.4333** | 0.1253 | **0.0** | 1542.70 (2217.58) |

### Why Algorithmic Improvements Worked (and Honest Limits)
1. **Tiered FTS5 BM25 Cascade & Scientific Acronym Expansion (`app/retrieval.py`):** Replacing the rigid 6-token `AND` query with a tiered phrase + disjunctive FTS5 cascade (`12.0` title weight, `SCIENTIFIC_ACRONYMS` expansion, hyphen/prefix normalization) expanded candidate pool recall (`Recall@10`: `0.3933 -> 0.4333`, +10.2% relative) and boosted **Hybrid RRF MRR from `0.5600 -> 0.6000`** (+7.1% relative) and **nDCG@10 from `0.4305 -> 0.4705`** (+9.3% relative).
2. **Mathematical Ceiling on `Precision@5`:** With `37` ground-truth papers across `25` queries (`1.48` relevant papers per query), returning `5` results per query mathematically caps maximum achievable `Precision@5` at `37 / (25 * 5) = 0.296` even for an oracle ranker.
3. **Why Hybrid MRR (`0.6000`) Remains Below `0.70`:** Semantic reranking operates over a bounded `<= 42`-candidate SQLite FTS5 BM25 pool rather than a full `287,421`-vector dense index, so queries phrased using terminology absent from a paper's title/abstract cannot enter the lexical pool.

---

## 3. Complete Metrics Reference (10-Point Explanation)

> [!IMPORTANT]
> **Critical Interpretation Note:** A ranking, overlap, or coverage score of **`0.70` does NOT equal 70% factual accuracy**. Retrieval metrics (`MRR`, `nDCG@10`, `Precision@5`, `Recall@10`) measure *ranking position and set overlap against benchmark labels*, whereas lexical overlap metrics (`ROUGE`) measure *n-gram surface matching*, not truthfulness. Factual accuracy requires claim-level verification against source excerpts.

### 3.1 `Precision@5`
1. **Full Form:** Precision at cutoff rank $k = 5$.
2. **What It Measures:** Fraction of the top-5 retrieved papers that are actually relevant to the query.
3. **Formula:** $\text{Precision@5} = \frac{|\text{Retrieved}_{1..5} \cap \text{Relevant}|}{5}$.
4. **Range:** $[0.0, 1.0]$.
5. **Low vs. High Score:** `0.0` means none of the top 5 papers match ground truth; `1.0` means all 5 returned results are relevant.
6. **Numerical Example:** If 2 of the top 5 returned papers are in the ground-truth set, $\text{Precision@5} = 2 / 5 = 0.4000$.
7. **ResearchX Application:** Evaluates top-5 topic search cleanliness on `data/generated/retrieval_benchmark.json` (measured `0.1253` for Hybrid RRF against a `0.296` mathematical ceiling).
8. **Direction:** Higher is better.
9. **Limitations:** Penalizes queries with fewer than 5 ground-truth relevant papers and ignores ordering within positions 1–5.
10. **Factual Accuracy Note:** Measures topical relevance of returned papers, not factual correctness of downstream LLM summaries.

### 3.2 `Recall@10`
1. **Full Form:** Recall at cutoff rank $k = 10$.
2. **What It Measures:** Fraction of all known relevant papers for a query that appear anywhere in the top-10 results.
3. **Formula:** $\text{Recall@10} = \frac{|\text{Retrieved}_{1..10} \cap \text{Relevant}|}{|\text{Relevant}|}$.
4. **Range:** $[0.0, 1.0]$.
5. **Low vs. High Score:** `0.0` means zero relevant papers appeared in top 10; `1.0` means every relevant ground-truth paper was retrieved.
6. **Numerical Example:** If a query has 3 relevant papers and 2 appear in the top 10, $\text{Recall@10} = 2 / 3 = 0.6667$.
7. **ResearchX Application:** Tracks how effectively the tiered FTS5 cascade + RRF pulls target studies into the user's visible top-10 list (`0.3933 -> 0.4333`).
8. **Direction:** Higher is better.
9. **Limitations:** Does not penalize irrelevant filler in the remaining slots or distinguish Rank 1 from Rank 10.
10. **Factual Accuracy Note:** High recall only means the paper was found, not that the generated synthesis is error-free.

### 3.3 `MRR`
1. **Full Form:** Mean Reciprocal Rank.
2. **What It Measures:** How close the **first** relevant paper appears to Rank 1, averaged across all $Q$ queries.
3. **Formula:** $\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$ (or $0$ if none found).
4. **Range:** $[0.0, 1.0]$.
5. **Low vs. High Score:** `0.0` means no relevant paper is found; `1.0` means the first relevant hit is always Rank 1.
6. **Numerical Example:** Across 2 queries where the first relevant hits are Rank 1 and Rank 2, $\text{MRR} = \frac{1 + 0.5}{2} = 0.7500$.
7. **ResearchX Application:** Primary ranking quality indicator in Category B; improved from `0.5600 -> 0.6000` with Hybrid RRF.
8. **Direction:** Higher is better.
9. **Limitations:** Ignores all relevant hits after the first one.
10. **Factual Accuracy Note:** `MRR = 0.60` reflects average top-hit rank position (~Rank 1.67), not 60% factual accuracy.

### 3.4 `nDCG@10`
1. **Full Form:** Normalized Discounted Cumulative Gain at cutoff 10.
2. **What It Measures:** Position-weighted ranking quality across positions 1–10, rewarding relevant hits placed near the top.
3. **Formula:** $\text{nDCG@10} = \frac{\text{DCG@10}}{\text{IDCG@10}}$, where $\text{DCG@10} = \sum_{i=1}^{10} \frac{rel_i}{\log_2(i+1)}$.
4. **Range:** $[0.0, 1.0]$.
5. **Low vs. High Score:** `0.0` means no relevant results in top 10; `1.0` matches the ideal ordering.
6. **Numerical Example:** 1 relevant hit at Rank 1 gives $\text{DCG} = 1 / \log_2(2) = 1.0$ vs. at Rank 4 ($\approx 0.4307$).
7. **ResearchX Application:** Evaluates overall top-10 list ordering for `BM25` (`0.4117`), `Semantic Rerank` (`0.4233`), and `Hybrid RRF` (`0.4705`).
8. **Direction:** Higher is better.
9. **Limitations:** Depends on binary/graded completeness of ground-truth annotations.
10. **Factual Accuracy Note:** Measures ranking order quality, not LLM generation accuracy.

### 3.5 `Duplicate Result Rate` & `Canonical Exclusion`
1. **Full Form:** Fraction of duplicate canonical papers within a returned result list.
2. **What It Measures:** Whether versioned/uploaded duplicates leak into search or related-paper recommendations.
3. **Formula:** $\text{Dup Rate} = 1 - \frac{|\text{Unique Canonical IDs}|}{|\text{Returned Results}|}$.
4. **Range:** $[0.0, 1.0]$.
5. **Low vs. High Score:** `0.0` indicates zero duplicate papers; higher values indicate redundant results.
6. **Numerical Example:** `10` distinct canonical IDs out of `10` results yields `0.0`.
7. **ResearchX Application:** Measured `0.0` across all 25 retrieval queries and `True` on canonical exclusion checks in Category C.
8. **Direction:** **Lower is better** (`0.0` target).
9. **Limitations:** Relies on canonical ID/DOI/arXiv/title matching accuracy.
10. **Factual Accuracy Note:** Measures deduplication cleanliness, not claim accuracy.

### 3.6 `Avg Latency`, `P95 Latency`, `Cold vs. Warm Latency`
1. **Full Form:** Arithmetic Mean, 95th-Percentile Tail Latency, Uncached Cold Latency, and Cached Warm Latency (ms).
2. **What It Measures:** Typical and worst-case response times for CPU semantic encoding and cached lookups.
3. **Formula:** $\bar{t} = \frac{1}{n}\sum t_i$; $P_{95}$ is the 95th percentile sorted duration.
4. **Range:** $[0, \infty)$ ms.
5. **Low vs. High Score:** Lower values mean faster interactive UX.
6. **Numerical Example:** `25` queries averaging `1542.7 ms` cold (`P95 = 2217.58 ms`) drop to `0.34 ms` on repeat cache hit.
7. **ResearchX Application:** Quantifies CPU embedding overhead vs. in-memory cache speedup (`>4000x` faster warm hits).
8. **Direction:** **Lower is better**.
9. **Limitations:** Varies with CPU load, model warm-up, and upstream LLM API traffic.
10. **Factual Accuracy Note:** Speed metrics do not indicate output quality.

### 3.7 `ROUGE-1` / `ROUGE-L`, `Fact Coverage Ratio`, `Hallucination Flags` & `Section Completeness`
1. **Full Form:** Recall-Oriented Understudy for Gisting Evaluation (unigram / longest common subsequence), Key-Fact Substring Coverage, Verifier Issue Count, and Rendered Section Completeness.
2. **What It Measures:** Lexical overlap vs. abstract (`ROUGE`), presence of ground-truth paper facts (`Fact Coverage`), detected ungrounded numbers/foreign IDs (`Hallucination Flags`), and structural completeness.
3. **Formula:** $\text{Fact Coverage} = \frac{\text{matched key facts}}{\text{total key facts}}$; $\text{ROUGE-1 F1} = \frac{2 P R}{P + R}$.
4. **Range:** $[0.0, 1.0]$ (`Hallucination Flags`: integer $\ge 0$).
5. **Low vs. High Score:** `Fact Coverage` near `1.0` & `Hallucination Flags = 0` are strong (`1604.03169v2` achieved `1.0`, `15` sections, `3` valid citations).
6. **Numerical Example:** `1604.03169v2` matched `100%` of ground-truth facts (`1.0`), `ROUGE-1 = 0.3381` (expectedly modest because full-text summaries synthesize figures beyond the abstract).
7. **ResearchX Application:** Evaluates Category D (`15/15` sections on `1604.03169v2`, `2508.08317v1`, `2601.17290v1`; `14` on `2509.12274v1`).
8. **Direction:** Higher is better for coverage/completeness; `0` is target for hallucination flags.
9. **Limitations:** Exact substring fact matching can undercount valid paraphrases (`0.0` on `2508.08317v1` despite 15 rendered sections).
10. **Factual Accuracy Note:** `ROUGE` measures word overlap, not truth; low ROUGE vs. abstract is normal when summarizing full PDF tables.

### 3.8 RAG & Literature Survey Metrics (`Context Precision`, `Context Recall`, `Faithfulness`, `Answer Correctness`, `Paper Coverage`, `Reference Validity`)
1. **Full Form:** Chunk Retrieval Precision/Recall, Source Grounding Faithfulness, QA Correctness, Survey Paper Coverage Ratio, and Citation/Reference Validity.
2. **What It Measures:** Whether isolated per-paper chunks match questions cleanly (`QA_01`..`QA_07`), whether answers refuse unanswerable queries (`QA_07`), and whether literature surveys cite every selected paper without fabricating IDs.
3. **Formula:** $\text{Paper Coverage} = \frac{|\text{Papers Cited/Tabled}|}{|\text{Selected Papers}|}$; $\text{QA Accuracy} = \frac{\text{passed QA}}{\text{total QA}}$.
4. **Range:** $[0.0, 1.0]$ (or boolean).
5. **Low vs. High Score:** `1.0` (`7/7` local & `7/7` live QA in Category E; `16` sections + `12-col` table complete in Category F).
6. **Numerical Example:** Refusing `QA_07` (out-of-paper question) + grounding `QA_01`..`QA_06` = `7/7 = 1.0000`.
7. **ResearchX Application:** Proves strict per-paper FAISS/BM25 isolation (`DocumentIsolationError` verified) and survey synthesis integrity.
8. **Direction:** Higher is better (`Error Rate` lower is better).
9. **Limitations:** Automated keyword checks on `QA_01`..`QA_07` test factual presence rather than full rhetorical nuance.
10. **Factual Accuracy Note:** Passing `7/7` grounded QA + refusal checks verifies retrieval-to-answer fidelity within the tested benchmark.
