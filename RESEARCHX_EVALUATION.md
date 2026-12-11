# ResearchX — Three-Module Evaluation & Metrics Reference

This document summarizes the active **ResearchX Three-Module Evaluation Framework** ([`app/evaluation.py`](app/evaluation.py)), verified directly against the live evaluation run recorded at `2026-12-11 21:46:23` (`live_three_module_run` via `python -m app.evaluation`).

> [!IMPORTANT]
> **Scope Boundary:** Operational paper search and retrieval (`287,421` SQLite FTS5/BM25 + full-corpus FAISS in [`app/retrieval.py`](app/retrieval.py)) remains fully active at runtime and is verified through direct operational checks. Scientific paper retrieval benchmarking (`MRR@10`, `nDCG@10`, `Recall@10`) is excluded from the active evaluation framework.

Authoritative active evaluation outputs inside [`app/reports/`](app/reports/RESEARCHX_THREE_MODULE_EVALUATION_REPORT.md):
- [`app/reports/RESEARCHX_THREE_MODULE_EVALUATION_REPORT.md`](app/reports/RESEARCHX_THREE_MODULE_EVALUATION_REPORT.md) — Active Three-Module Dashboard & Module Breakdown
- [`app/reports/RESEARCHX_THREE_MODULE_EVALUATION_RESULTS.json`](app/reports/RESEARCHX_THREE_MODULE_EVALUATION_RESULTS.json) — Complete Machine-Readable Three-Module Results & Confidence Intervals
- [`app/reports/RESEARCHX_THREE_MODULE_ERROR_ANALYSIS.md`](app/reports/RESEARCHX_THREE_MODULE_ERROR_ANALYSIS.md) — Detailed Claim, Citation & Attribution Error Taxonomy

---

## 1. Three-Module Evaluation Dashboard

> [!NOTE]
> Module metrics measure distinct scientific properties and are never combined into a single composite score. Current measurements combine automated atomic claim decomposition and deterministic PDF evidence verification; independent double-blind human annotation remains future work.

| Evaluated Module | Official Metric | Observed Score | Support / Denominator | Sample & Verification Basis |
| :--- | :--- | :---: | :---: | :--- |
| **1. RAG Question Answering** | **Faithfulness** | **`0.8952`** | `94 / 105` | `24` live questions across `12` multi-domain PDFs (`per-Q 95% CI [0.8026, 0.9395]`, `n=24`; `12/12` unanswerable abstained, isolation `True`) |
| **1. RAG Question Answering** | **Citation Accuracy** | **`0.9459`** | `35 / 37` | `24` live questions (`20` with citations, `per-Q 95% CI [0.8000, 1.0000]`, `n=20`; requires valid ID/page + claim-supporting quote) |
| **2. Scientific Paper Summarization** | **Factual Accuracy** | **`0.9322`** | `344 / 369` | `10` multi-domain full PDFs (`per-paper 95% CI [0.8917, 0.9730]`, `n=10`; `abstract_only_guard_ok = True`) |
| **3. Multi-Paper Literature Review** | **Faithfulness** | **`0.9806`** | `101 / 103` | `2` Selected-Paper Literature Reviews covering `10` unique PDFs (`plant_disease_detection_5`: `0.9815`, `automated_literature_synthesis_5`: `0.9796`) |
| **3. Multi-Paper Literature Review** | **Citation Accuracy** | **`0.9726`** | `71 / 73` | `2` five-paper reviews (`plant_disease_detection_5`: `0.9615` [`25/26`], `automated_literature_synthesis_5`: `0.9787` [`46/47`]) |
| **3. Multi-Paper Literature Review** | **Factual Accuracy** | **`0.9223`** | `95 / 103` | `2` five-paper reviews audited directly against full source PDFs (`plant_disease_detection_5`: `0.9444`, `automated_literature_synthesis_5`: `0.8980`) |

---

## 2. Official Metric Definitions

1. **Faithfulness** (`Supported factual claims / Total factual claims`, `N/A` if zero): Evaluates strictly whether atomic factual claims remain grounded inside the supplied evidence context (retrieved chunks only for RAG; selected study digests and comparison evidence for Literature Review).
2. **Citation Accuracy** (`Correctly supported citations / Total evaluated citations`, `N/A` if zero): Requires ALL three conditions simultaneously: (a) cited paper exists in the active selection, (b) paper identifier and 1-based PDF page/section identity are valid, and (c) cited source passage actually supports its attached statement.
3. **Factual Accuracy** (`Correct claims / Total verifiable claims`, `N/A` if zero): Audits claims directly against full extracted PyMuPDF source PDFs, classifying claims as `correct`, `partially_correct`, `incorrect`, `unsupported`, or `not_verifiable`. `Total verifiable claims` retains `correct + partially_correct + incorrect + unsupported` without silently dropping difficult cases.

---

## 3. Weak-Case Summary Highlights (Preserved Honestly)

- **`1906.09020v2` (`0.8864`, `39/44`):** `1` numeric count discrepancy (`"70 Normal"` derived as `154 - 84` rather than printed explicitly), `2` partial evidence-alignment phrasings, and `2` unsupported future-work/conclusion generalizations.
- **`2308.16688v1` (`0.7674`, `33/43`):** Exhibited `8` partially aligned methodology/setup/model-phrasing claims (including conflation of `BART-large-cnn` as `"CNN-augmented BART"`) and `2` unsupported generalizations; checkpoint guardrails in [`app/analysis.py`](app/analysis.py) and `_detect_interpretation_anomalies` in [`app/evaluation.py`](app/evaluation.py) flag these anomalies directly.

---

## 4. Reproducing Evaluation

```powershell
# Run live Three-Module evaluation (RAG, Summarization, Literature Review only; requires configured API keys & local PDFs)
python -m app.evaluation

# Run offline structural/corpus/isolation/provider checks without live LLM API calls
python -m app.evaluation --skip-llm
```
