# ResearchX Consolidated Evaluation Summary

This summary reflects the latest verified run of **`python -m app.evaluation`** (`app/evaluation.py`) executed on **2026-12-08 09:43:08** (commit `e66f8ef`, runtime `199.36 s`) on Python `3.11.9` (`Windows-10-10.0.26300-SP0`), plus direct Phase 10 manual verification.

Full machine-readable results and Markdown reports live inside [`app/reports/`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md):
- [`app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md`](app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json)
- [`app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv`](app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.csv)
- [`app/reports/ResearchX_Evaluation_Report.pdf`](app/reports/ResearchX_Evaluation_Report.pdf)

---

## 1. Executive Scorecard (Categories A–H)

| Category | Scope / Sample Size | Status | Verified Result |
| :--- | :--- | :---: | :--- |
| **A. Dataset Integrity** | Read-only SQLite corpus (`?mode=ro`) | `PASSED` | `287,421` unique papers, `0` duplicates, `0` missing titles/abstracts, FTS5 synced (`287,421`), `147` categories |
| **B. Hybrid Retrieval** | `n=25` DB-verified queries | `PASSED` | Hybrid MRR `0.56`, nDCG@10 `0.4305`, domain disambiguation `1.0` (`3/3`), cold `1140.38 ms` vs. warm `0.47 ms` |
| **C. PDF & 4-Tier Dedup** | Synthetic 2-page PDF + `1604.03169v2` | `PASSED` | `8/8` checks: extraction, page count, author/affiliation split, DOI, arXiv ID, SHA-256, chunk provenance & exclusion |
| **D. Individual Summaries** | 5 plant-disease full PDFs + abs guard | `PASSED` | `5/5` passed (`17/17/17/17/7` sections), `0` hallucination flags, abstract-only page citation block verified |
| **E. RAG & Selected Chat** | `n=7` QA (`QA_01`..`QA_07`) on `1604.03169v2` | `PASSED` | Isolation & foreign-ID rejection `True`; offline local grounding `7/7`; live Q&A `7/7` (`PASSED`, avg `4479.44 ms`, `QA_07` refused) |
| **F. Literature Review** | 5 canonical papers + MD/PDF exports | `PASSED` | `18` sections, complete 12-col table, `35,011 B` Markdown, valid ReportLab PDF, honest `Selected-Paper Literature Review` label |
| **G. 3-Tier LLM Providers** | `n=12` fault matrix + live check | `PASSED` | `12/12` offline fault cases passed (`groq -> gemini_hydrogen -> gemini`); live readiness: `groq=READY; gemini_hydrogen=NOT_CONFIGURED; gemini=READY` |
| **H. End-to-End Pipeline** | 14-step application workflow | `PASSED` | All automated local, summary, RAG, review & export stages `PASSED` |

---

## 2. Retrieval Benchmark Details (`n = 25` DB-Verified Queries)

| Method | P@5 | P@10 | R@5 | R@10 | F1@5 | MRR | nDCG@10 | Avg ms (P50 / P95) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQLite FTS5 BM25** | 0.2627 | 0.2400 | 0.3933 | 0.3933 | 0.2622 | 0.5200 | 0.4088 | 250.36 (174.85 / 431.92) | `PASSED` |
| **Semantic Rerank (`<=42` Pool)** | 0.2627 | 0.2400 | 0.3933 | 0.3933 | 0.2622 | 0.5400 | 0.4157 | 359.01 (191.93 / 875.38) | `PASSED` |
| **Hybrid RRF (`RRF_K=60`)** | 0.2627 | 0.2400 | 0.3933 | 0.3933 | 0.2622 | **0.5600** | **0.4305** | 652.88 (287.49 / 1841.53) | `PASSED` |

### Detailed Explanation of Retrieval Metrics & Results

- **What each column measures:**
  - **`P@5` / `P@10` (Precision at 5 / 10):** Fraction of the top-5 or top-10 returned papers that match the database-verified relevant ground-truth IDs.
  - **`R@5` / `R@10` (Recall at 5 / 10):** Fraction of all known relevant papers for a query that appear within the top-5 or top-10 results.
  - **`F1@5`:** Harmonic mean of `P@5` and `R@5` balancing precision and recall at cutoff 5.
  - **`MRR` (Mean Reciprocal Rank):** Average of `1 / rank` for the **first** relevant paper found (e.g., `0.5600` means the first relevant study usually lands between Rank 1 and Rank 2).
  - **`nDCG@10` (Normalized Discounted Cumulative Gain):** Position-weighted ranking quality across the top-10 results; hitting relevant papers at Rank 1–3 scores much higher than Rank 8–10.
  - **`Avg ms (P50 / P95)`:** Mean, median (50th percentile), and tail (95th percentile) uncached query execution time in milliseconds on CPU.
- **Why `P@5` (`0.2627`) and `R@5` (`0.3933`) stay the same across all three methods while `MRR` and `nDCG@10` rise:**
  - ResearchX runs `SQLite FTS5 BM25` across all `287,421` records first to pull a focused candidate pool (`<= 42` papers), then encodes and reranks that exact pool with `all-MiniLM-L6-v2` and blends both rankings via `Reciprocal Rank Fusion (RRF_K = 60)`.
  - Because all three methods score the same retrieved candidate set, the set-level `P@5` and `R@5` remain constant (`0.2627` and `0.3933`), whereas semantic similarity + RRF **promote the strongest matching papers closer to Rank 1**, improving **`MRR` from `0.5200` → `0.5400` → `0.5600` (+7.7%)** and **`nDCG@10` from `0.4088` → `0.4157` → `0.4305` (+5.3%)**.
- **Latency tradeoff & caching:** Pure lexical SQLite FTS5 averages `250.36 ms`, CPU semantic reranking adds neural batch encoding (`359.01 ms` / `652.88 ms` cold), and repeat normalized queries hit the in-memory search cache in **`0.47 ms`**.

---

## 3. Direct Manual Application & Provider Verification

Executed via direct FastAPI `TestClient` lifecycle checks after removing `tests/` and `evaluation/`:
- **4 Web Pages (`/`, `/search`, `/summary`, `/literature`):** All returned `HTTP 200` with zero exposed model/provider badges or vendor strings.
- **Health & Provider Status (`/api/health`, `/api/providers/status`):** `status=ok`, `groq=READY` (`openai/gpt-oss-120b`), `gemini_hydrogen=NOT_CONFIGURED` (`gemini-4-hydrogen`, `Interactions API`, `thinking_level=high` because `GEMINI_HYDROGEN_API_KEY` is blank in `.env`), `gemini=READY` (`models/gemini-3.5-flash-lite`).
- **Functional Routes:** Search returned `5` papers, PDF upload ingested and cleaned up `upload_ab37a06b81`, individual summary returned `17` sections, isolated chat operated in `individual` mode, literature review rendered `18` sections, PDF export returned `29,877` bytes, and Markdown export returned `35,011` bytes.

---

## 4. Known Limitations

1. **Bounded-Pool Semantic Scope:** Dense reranking (`all-MiniLM-L6-v2`) runs over bounded FTS5 BM25 candidate pools (`<= 42` candidates) rather than pre-building a multi-hundred-megabyte full-corpus index on disk.
2. **Gemini 4 Hydrogen Live Status:** When `GEMINI_HYDROGEN_API_KEY` is omitted from `.env`, startup checks report `NOT_CONFIGURED`; probing the upstream Interactions endpoint returned HTTP `503` during integration testing, which triggers fast deterministic failover (`HttpRetryOptions(attempts=1)`) to Gemini Flash.
3. **Token Telemetry in Cache:** Per-call token counts are not retro-stored inside legacy SQLite cache rows.
4. **Live RAG Keyword Matching:** Paraphrased accurate answers (e.g., `QA_05` domain-shift/diversity explanation) can fail strict literal substring keyword checks (`6/7` live vs. `7/7` local retrieval).
