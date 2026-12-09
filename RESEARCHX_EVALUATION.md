# ResearchX Current Evaluation & Metrics Reference

This document reflects the **current verified evaluation** produced on **`2026-12-09 21:46:17`** (`runtime_seconds = 658.16 s`, commit `fca6081`, dirty working tree) from [`app/evaluation.py`](app/evaluation.py) (`python -m app.evaluation` across all **138** DB-verified queries spanning **4 domains** + **100-QA / 12-PDF** RAG suite + **23/23** offline unit tests in [`tests/test_eval_framework.py`](tests/test_eval_framework.py)).

Authoritative machine-readable and formatted reports live in [`app/reports/`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md):
- [`app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md) (authoritative current evaluation report)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv)
- [`app/reports/ResearchX_Evaluation_Report.pdf`](app/reports/ResearchX_Evaluation_Report.pdf)
- [`app/reports/ResearchX_LOCKED_TEST_SPLIT_RESULTS.json`](app/reports/ResearchX_LOCKED_TEST_SPLIT_RESULTS.json) (archived one-time `--split test --final-test` run, `n=27`)
- [`app/reports/ResearchX_BASELINE_AUDIT.md`](app/reports/ResearchX_BASELINE_AUDIT.md) (static code & benchmark governance audit)
- [`docs/HUMAN_JUDGING_WORKFLOW.md`](docs/HUMAN_JUDGING_WORKFLOW.md) (two-annotator judging guidelines & Cohen's $\kappa$ protocol)

---

## 1. Executive Scorecard (`2026-12-09 21:46:17`, Global Verdict: `PARTIAL (WITH FAILURES)`)

| Category | Scope / Sample Size | Verdict | Measured Result |
| :--- | :--- | :---: | :--- |
| **A. Dataset Integrity** | Read-only SQLite corpus (`?mode=ro`) | `PASS` | `287,421` unique papers, `0` duplicates, `0/0` missing titles/abstracts, FTS5 synced (`287,421`), `147` categories, `0` full-corpus FAISS vectors |
| **B. Retrieval Quality** | `n=138` DB-verified queries (`4` domains) | `FAIL` | Weighted Hybrid **MRR `0.4195`**, **nDCG@10 `0.3086`**, **Recall@10 `0.3242`**, TREC **P@5 `0.1725`** (ceiling `0.8812`), Warm `0.38 ms`. Below project targets (`0.75 / 0.70 / 0.70`); single-curator DB labels (`unverified_provenance`) |
| **C. PDF & 4-Tier Dedup** | Synthetic 2-page PDF + `1604.03169v2` | `PASS` | `8/8` checks: extraction, page count, author/affiliation split, DOI, arXiv ID, SHA-256, chunk provenance & canonical exclusion |
| **D. Individual Summaries** | `5` target PDFs + `2` unseen cross-domain PDFs + abs guard | `FAIL` | `4/5` target studies passed strict `>=0.5` whole-token check (`Avg 100-Pt Rubric: 87.5/100`: `100.0`, `87.0`, `68.0` FAIL [`2508.08317v1`], `95.0`, `87.5`); `2/2` unseen PDFs passed (`2506.05167v2`, `1906.09020v2`) |
| **E. RAG & Selected Chat** | `n=7` core QA + `n=100` QA (`12` PDFs) | `FAIL` | Isolation `True`; **100-QA (`12` PDFs):** `80/88 (0.9091)` answerable evidence, `92.05%` page provenance, `100/100` isolation (`PASS`); Core `QA_01..QA_07`: Local `6/7`, Live `5/7` (avg `4232.68 ms`, `QA_07` refused) |
| **F. Literature Review** | `5` canonical papers + MD/PDF exports | `PASS` | **100-Pt Rubric: `92.0/100`**, `16` sections, complete 12-col table, `5/5` cited papers, `28,047 B` MD, valid PDF |
| **G. Offline Provider Fault Matrix** | `n=12` offline mocked cases | `PASS` | `12/12` offline checks passed (routing & secret redaction only, **not** live quality); readiness: `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY` |

> [!WARNING]
> ResearchX's target thresholds (`MRR >= 0.75`, `nDCG@10 >= 0.70`, `Recall@10 >= 0.70`, `>= 100` dual-annotator queries, live `RAG_01..07 = 7/7`, `D_summary = 5/5`) are **project goals**, not all achieved. Accordingly, Categories B, D, E remain `FAIL` and the Consolidated Global Verdict is strictly **`PARTIAL (WITH FAILURES)`**.

---

## 2. Multi-Domain Retrieval Evaluation (`n = 138` DB-Verified Queries, 4 Domains)

- **Benchmark Composition ([`data/generated/retrieval_benchmark.json`](data/generated/retrieval_benchmark.json)):** `138` queries (`0` duplicates, `608/608 = 100.0%` DB coverage, mean `4.406` graded relevant papers/query, `P@5` ceiling `0.8812`) across **4 domains**: `Medicine & Clinical Imaging` (`30`), `Biology & Quantitative Genomics` (`30`), `Physics & Quantum Information` (`30`), and `Computer Science / AI` (`48`). Grouped leak-free deterministic splits: `dev = 83`, `val = 28`, `test = 27` (`leak_free = True`).
- **Why Honest `label_provenance = unverified_provenance`:** All `138` items hold graded `0/1/2` labels verified by a single curator against SQLite titles/abstracts (`single_curator_db_abstract`); two-annotator review via `--export-judging-pool` and `--score-annotators` remains pending ([`docs/HUMAN_JUDGING_WORKFLOW.md`](docs/HUMAN_JUDGING_WORKFLOW.md)).
- **Hybrid Scoring Mechanism:** Uses a **Weighted Hybrid Blend** (`0.42 * cosine + 0.24 * RRF + 0.14 * BM25 + 0.20 * concept_coverage`, title-match floors, `0.45` cutoff), **not** pure RRF. On `n=138`, Weighted Hybrid outperformed BM25 on `45` queries (`12` losses, `81` ties).

### Full Benchmark (`n = 138` DB-Verified Queries, `pool_size = 42`, `bm25_pool_recall = 0.4258`)

| Method | Precision@5 (Ceiling) | Precision@10 | Recall@5 | Recall@10 | MRR | nDCG@10 | Dup Rate | Avg / P50 / P95 ms | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQLite FTS5 BM25** | 0.1406 (0.8812) | 0.1043 | 0.1989 | 0.2711 | 0.3369 | 0.2459 | 0.0 | 123.83 / 82.03 / 358.23 | `MEASURED` |
| **Semantic Rerank (`<=42` Pool)** | 0.1681 (0.8812) | 0.1232 | 0.2292 | 0.3184 | 0.3921 | 0.2930 | 0.0 | 997.73 / 944.42 / 1757.37 | `MEASURED` |
| **Weighted Hybrid (Cosine+BM25+RRF)** | **0.1725** (0.8812) | **0.1261** | **0.2333** | **0.3242** | **0.4195** | **0.3086** | **0.0** | 2135.27 / 2271.76 / 2893.10 | `MEASURED` |

- **Latency Comparison (Full `n=138`):** Cold Search = `1978.61 ms` vs. Warm Cached Search = `0.38 ms`.

### Split-Disciplined Before/After Verification (`dev` Tuned → `val` Confirmed → `test` Locked Once)

| Split (Size) | Variant | Pool Recall | BM25 MRR (Avg ms) | Hybrid MRR | Hybrid nDCG@10 | Hybrid Recall@10 | Hybrid P@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev` (`n=83`)** | Baseline (`V0`, `pool=42`) | `0.2598` | `0.2790` (`265.34 ms`) | `0.3519` | `0.2338` | `0.2215` | `0.1301` |
| **`dev` (`n=83`)** | Pure RRF (`V3`, `pool=42`, `snip=420`) | `0.4080` | `0.2578` (`112.17 ms`) | `0.3906` | `0.2732` | `0.2843` | `0.1518` |
| **`dev` (`n=83`)** | **Adopted `V4a` (`pool=42`)** | **`0.4092`** | **`0.3198`** (`134.35 ms`) | **`0.4399`** | **`0.3097`** | **`0.3281`** | **`0.1711`** |
| **`dev` (`n=83`)** | Experimental `V4b` (`pool=80`) | `0.4695` | `0.3198` (`117.05 ms`) | `0.4452` | `0.3237` | `0.3450` | `0.1880` |
| **`val` (`n=28`)** | Baseline (`V0`, `pool=42`) | `0.3554` | `0.4132` (`626.33 ms`) | `0.4155` | `0.2693` | `0.2696` | `0.1500` |
| **`val` (`n=28`)** | **Confirmed `V4a` (`pool=42`)** | **`0.4857`** | **`0.4274`** (`214.54 ms`) | **`0.4292`** | **`0.3322`** | **`0.3500`** | **`0.2214`** |
| **`test` (`n=27`)** | **Locked Held-Out `V4a` (`pool=42`)** | **`0.4148`** | **`0.2958`** (`365.32 ms`) | **`0.3747`** | **`0.2815`** | **`0.2704`** | **`0.1333`** |

- **Why `pool=42` Default & Weighted Hybrid Were Kept:** On `dev`, Weighted Hybrid outperformed Pure RRF (`0.4399` vs `0.3906` MRR), `[:170]` abstract snippets outperformed `[:420]` on nDCG/Recall/P@5, and keeping `pool=42` avoided doubling cold encode latency (`0.71s` vs `1.31s` at `pool=80`). Held-out `val` independently confirmed `+0.1303` pool recall and ~2.9× faster BM25 (`626.33 ms → 214.54 ms`).
- **RAG Truncation Ablation (`100-QA` + `7-QA`):** `RAG_EMBEDDING_MAX_SEQ_LENGTH = 96` (`6/7` local core, `80/88 = 90.91%` on 100-QA, `92.05%` page provenance, `48.43s`) outperformed `256` tokens (`5/7` core, `79/88 = 89.77%` on 100-QA, `94.46s`), so default `96` was preserved.

---

## 3. Metric Definitions, Formulas & Key Distinctions

> [!IMPORTANT]
> A score of **`0.70` in retrieval or overlap does NOT equal 70% factual accuracy**. Retrieval metrics measure rank position against relevance labels, and `ROUGE` measures n-gram overlap against short abstracts — neither measures factual truthfulness.

- **`Precision@K`** ($\frac{|\text{Retrieved}_{1..k} \cap \text{Relevant}|}{k}$, `[0, 1]`, higher better): TREC standard divides strictly by $k$ (not `min(k, returned)`).
- **`Recall@K`** ($\frac{|\text{Retrieved}_{1..k} \cap \text{Relevant}|}{|\text{Relevant}|}$, `[0, 1]`, higher better): Fraction of labeled relevant documents inside top-$k$.
- **`MRR`** ($\frac{1}{|Q|}\sum \frac{1}{\text{rank}_q}$, `[0, 1]`, higher better): Inverse rank of first relevant hit.
- **`nDCG@10`** ($\frac{\text{DCG@10}}{\text{IDCG@10}}$, $\text{DCG} = \sum \frac{2^{rel_i}-1}{\log_2(i+1)}$, `[0, 1]`, higher better): Graded gain with first-occurrence deduplication.
- **Cohen's $\kappa$** ($\frac{p_o - p_e}{1 - p_e}$, `[-1, 1]`, higher better): Chance-corrected inter-annotator agreement computed by `--score-annotators`.
- **Accuracy vs. F1:** F1 ($\frac{2PR}{P+R}$) is the harmonic mean of Precision and Recall, never a synonym for Accuracy.
- **Structural vs. Factual Validation:** `pdf_export_valid=True` proves schema/export integrity (`45/100` rubric points), not factual correctness (`55/100` content points).

---

## 4. Commands to Reproduce Evaluations

```powershell
# 1. Offline unit & regression suite (23 tests; no DB/network needed)
python -m pytest tests/test_eval_framework.py -v

# 2. Benchmark governance, leak-free split generation & agreement scoring
python -m app.evaluation --validate-benchmark
python -m app.evaluation --write-splits
python -m app.evaluation --export-judging-pool --split dev
python -m app.evaluation --score-annotators data/generated/judging_pool_blinded.csv

# 3. Full evaluation on HEAD (all 138 queries + Categories A-H + PDF/CSV/MD/JSON)
python -m app.evaluation

# 4. Offline-only full evaluation (skips live LLM calls)
python -m app.evaluation --skip-llm --no-pdf

# 5. Locked held-out test run (final verification only)
python -m app.evaluation --split test --final-test --skip-llm --no-pdf
```
