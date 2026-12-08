# ResearchX Consolidated Evaluation & Metrics Reference

This document summarizes the latest verified run of **`python -m app.evaluation`** (`app/evaluation.py`) executed on **2026-12-08 22:52:18** (commit `b96d6a0`, runtime `365.08 s`) on Python `3.11.9` (`Windows-10-10.0.26300-SP0`), alongside an honest **Baseline vs. Improved** comparison, **100-point academic rubrics**, and a complete **Metric Definitions & Distinctions Reference**.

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
| **B. Hybrid Retrieval** | `n=25` DB-verified queries | `PASSED` | Hybrid RRF **MRR `0.6000`**, **nDCG@10 `0.4705`**, **Recall@10 `0.4333`**, domain disambiguation `1.0`, cold `1542.75 ms` vs. warm `0.92 ms` |
| **C. PDF & 4-Tier Dedup** | Synthetic 2-page PDF + `1604.03169v2` | `PASSED` | `8/8` checks: extraction, page count, author/affiliation split, DOI, arXiv ID, SHA-256, chunk provenance & exclusion |
| **D. Individual Summaries** | 5 plant-disease full PDFs + abs guard | `FAILED` *(3/5 fact cov >= 0.5)* | Avg **100-Pt Rubric: `87.5/100`** (`1604.03169v2` **`100.0`**, `2508.10817v1` **`90.0`**, `2509.12274v1` **`87.5`**, `2601.17290v1` **`85.0`**, `2508.08317v1` **`75.0`**); 14/14 body sections on all 5; abstract guard `True` |
| **E. RAG & Selected Chat** | `n=7` QA (`QA_01`..`QA_07`) on `1604.03169v2` | `PASSED` | Isolation & foreign-ID rejection `True`; offline local grounding `7/7`; live Q&A `6/7` (`PARTIALLY_EVALUATED`, avg `13324.78 ms`, `QA_07` unanswerable refused `True`) |
| **F. Literature Review** | 5 canonical papers + MD/PDF exports | `PASSED` | **100-Pt Rubric: `92.0/100`**, `16` rendered sections, complete 12-col table (`True`), `28,047 B` Markdown, valid ReportLab PDF, honest `Selected-Paper Literature Review` label |
| **G. 3-Tier LLM Providers** | `n=12` fault matrix + live check | `PASSED` | `12/12` offline fault cases passed; live readiness: `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY` |
| **H. End-to-End Pipeline** | 14-step application workflow | `PARTIALLY_EVALUATED` | Automated local, RAG, literature review & export stages `PASSED`; summary fact-cov stage `FAILED` (`3/5` >= 0.5) |

---

## 2. 100-Point Academic Rubrics (Categories D & F)

### 2.1 Individual Summary 100-Point Rubric (`Avg = 87.5/100`)
| Criterion | Max Points | Basis of Scoring (No Reward for Raw Length or Unverified Citations) |
| :--- | :---: | :--- |
| Factual correctness | `25` | Token-overlap + exact key-fact coverage against verified paper ground truth (`1604.03169v2 = 1.0`, `2508.10817v1 = 0.6`, `2509.12274v1 = 0.5`) |
| Source grounding | `20` | Claim-level semantic & numeric verification ratio (`claim_support_ratio`) without failed verification status |
| Methodology coverage | `15` | Presence of Methodology, Models/Architectures, Dataset, Experimental Setup, and Workflow |
| Results & numerical accuracy | `15` | Quantitative results populated with `0` ungrounded numeric/ID hallucination flags |
| Limitations & future work | `10` | Author-reported limitations & evidence-supported scope notes + future directions |
| Citation accuracy | `10` | Valid 1-based page citations weighted by `claim_support_ratio` |
| Readability & structure | `5` | Structured executive summary + full section organization (`14/14` body sections rendered) |

- **Honest Failure Analysis:** `2508.08317v1` (60-page survey) scored `75.0/100` (`fact_cov = 0.0` against specific author-number substrings in `FIVE_TARGET_PAPERS`), and `2601.17290v1` scored `85.0/100` (`fact_cov = 0.4`), placing both under the `fact_cov >= 0.5` binary pass bar despite strong structural coverage.

### 2.2 Literature Review 100-Point Rubric (`Score = 92.0/100`)
| Criterion | Max Points | Basis of Scoring |
| :--- | :---: | :--- |
| Paper coverage | `15` | Fraction of selected unique canonical papers covered (`5/5 = 15.0`) |
| Factual correctness | `20` | Verification status pass with zero unsupported claims/hallucinations (`20.0`) |
| Cross-paper synthesis | `20` | Thematic synthesis, comparative results, and strengths/limitations (`20.0`) |
| Methodology & dataset comparison | `15` | Methodological, dataset, and model comparisons + complete 12-col table |
| Research gap validity | `10` | Evidence-backed research gaps tied to supporting Paper IDs (`10.0`) |
| Citation accuracy | `10` | Valid references matched to all selected IDs without fabricated URLs/DOIs (`10.0`) |
| Academic structure & readability | `10` | `>= 14` sections, coherent executive summary, honest `Selected-Paper Literature Review` label (`10.0`) |

---

## 3. Retrieval Benchmark: Baseline vs. Improved (`n = 25` DB-Verified Queries)

Ground-truth labels in `data/generated/retrieval_benchmark.json` remained **strictly unchanged** across baseline and improved evaluations (`37` relevant records across `25` queries, averaging `1.48` relevant items per query).

| Method | Baseline MRR | Improved MRR | Baseline nDCG@10 | Improved nDCG@10 | Baseline R@10 | Improved R@10 | Improved P@5 | Dup Rate | Improved Avg ms (P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQLite FTS5 BM25** | 0.5200 | 0.5033 | 0.4088 | 0.4117 | 0.3933 | **0.4333** | 0.1200 | 0.0 | 93.87 (376.12) |
| **Semantic Rerank (`<=42` Pool)** | 0.5400 | 0.5133 | 0.4157 | 0.4233 | 0.3933 | **0.4333** | 0.1200 | 0.0 | 715.66 (1118.93) |
| **Hybrid RRF (`RRF_K=60`)** | 0.5600 | **0.6000** | 0.4305 | **0.4705** | 0.3933 | **0.4333** | 0.1253 | **0.0** | 1590.76 (2262.42) |

- **Mathematical Ceiling on `Precision@5`:** With `37` ground-truth papers across `25` queries (`1.48` relevant papers/query), returning 5 results per query caps theoretical maximum `Precision@5` at `37 / (25 * 5) = 0.296` even for an oracle ranker.

---

## 4. Metric Definitions, Formulas & Key Distinctions

> [!IMPORTANT]
> A ranking or overlap score of **`0.70` does NOT equal 70% factual accuracy**. Retrieval metrics measure rank placement relative to relevance labels, whereas lexical overlap (`ROUGE`) measures surface n-gram similarity rather than truthfulness.

### Essential Conceptual Distinctions
- **Accuracy vs. F1 Score:** Accuracy measures overall correct predictions out of all instances ($\frac{TP + TN}{TP + TN + FP + FN}$), which can look artificially high under class imbalance. **F1 Score** is the **harmonic mean of Precision and Recall** ($\text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$) and is never another name for accuracy.
- **Precision vs. Recall:** Precision ($\frac{TP}{TP + FP}$) asks *"of items returned/predicted positive, how many are truly relevant?"*, while Recall ($\frac{TP}{TP + FN}$) asks *"of all truly relevant items, how many were successfully found?"*.
- **MRR vs. nDCG@10:** `MRR` ($\frac{1}{|Q|}\sum \frac{1}{\text{rank}_q}$) rewards placing the **first** relevant hit at Rank 1 and ignores all subsequent hits; `nDCG@10` ($\frac{\text{DCG@10}}{\text{IDCG@10}}$) evaluates the graded discounted gain of **all** relevant hits within positions 1–10.
- **Training Accuracy vs. Test Accuracy:** Training accuracy measures fit on examples seen during optimization (risking overfitting), whereas independent test (and external field) accuracy measures generalization to unseen data.
- **Retrieval Quality vs. Answer Quality:** Finding relevant chunks (`Context Precision/Recall`) is necessary for grounded RAG, but answer quality also requires faithful synthesis (`Faithfulness`), numerical fidelity, and refusing unsupported queries.
- **Structural Validation vs. Factual Validation:** Checking that a PDF exported (`pdf_export_valid=True`) or 14 sections rendered proves structural completeness, not factual correctness; factual validation requires claim/numeric auditing against extracted source text.

### Retained Metrics Summary
- **`Precision@5`** (`[0.0, 1.0]`, higher better; ResearchX Hybrid `0.1253` vs `0.296` ceiling): Example `2/5 = 0.4000`. Cannot prove downstream summary faithfulness.
- **`Recall@10`** (`[0.0, 1.0]`, higher better; improved `0.3933 -> 0.4333`): Example `2/3 = 0.6667`. Ignores rank order inside top 10.
- **`MRR`** (`[0.0, 1.0]`, higher better; Hybrid `0.5600 -> 0.6000`): Example `(1 + 0.5)/2 = 0.7500`. Ignores relevant papers after the first hit.
- **`nDCG@10`** (`[0.0, 1.0]`, higher better; Hybrid `0.4305 -> 0.4705`): Position-weighted top-10 ranking gain. Sensitive to incomplete relevance annotations.
- **`Duplicate Result Rate`** (`[0.0, 1.0]`, **lower better**; measured `0.0`): Fraction of canonical duplicates in search results.
- **`Avg / P95 / Cold vs Warm Latency`** (`[0, ∞)` ms, **lower better**; Hybrid `1590.76 ms` avg / `2262.42 ms` P95; Cold `1542.75 ms` -> Warm `0.92 ms`).
- **`ROUGE-1 / ROUGE-L`** (`[0.0, 1.0]`, vs. source abstract; `0.2408–0.3670`): Surface lexical overlap; expectedly lower on full-text summaries synthesizing late PDF tables absent from abstracts.
