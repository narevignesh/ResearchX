# ResearchX Three-Module Evaluation Report

- **Timestamp:** `2026-12-11 21:46:23` | **Evaluation Mode:** `live_three_module_run`
- **Git Commit:** `4dcb9bb` (working tree dirty: `True`)
- **Operational Corpus:** `287,421` SQLite/FTS5 papers | `287,421` FAISS vectors *(operational architecture only; retrieval ranking is not evaluated here)*
- **Verification Provenance:** Automated atomic claim decomposition and deterministic PDF evidence verification; independent double-blind human annotation has not yet been performed.

---

## 1. Three-Module Evaluation Dashboard

| Module | Metric | Observed Score | Count / Denominator | Sample Scope |
| :--- | :--- | :---: | :---: | :--- |
| **1. RAG Question Answering** | **Faithfulness** | **`0.8952`** | `94 / 105` | 24 questions across 12 real PDFs |
| **1. RAG Question Answering** | **Citation Accuracy** | **`0.9459`** | `35 / 37` | 24 questions across 12 real PDFs |
| **2. Scientific Paper Summarization** | **Factual Accuracy** | **`0.9322`** | `344 / 369` | 10 multi-domain real PDFs |
| **3. Multi-Paper Literature Review** | **Faithfulness** | **`0.9806`** | `101 / 103` | 2 Selected-Paper Literature Reviews (10 unique PDFs) |
| **3. Multi-Paper Literature Review** | **Citation Accuracy** | **`0.9726`** | `71 / 73` | 2 Selected-Paper Literature Reviews (10 unique PDFs) |
| **3. Multi-Paper Literature Review** | **Factual Accuracy** | **`0.9223`** | `95 / 103` | 2 Selected-Paper Literature Reviews (10 unique PDFs) |

> **Metric Separation Rule:** Faithfulness measures grounding inside supplied context; Factual Accuracy measures truth against full source PDFs; Citation Accuracy requires valid paper/page identity plus claim support. Module metrics are never combined into a single composite score.

---

## 2. Module 1 — RAG-Based Scientific Question Answering

- **Cross-Paper Isolation Guard (`DocumentIsolationError`):** `True`
- **Unanswerable Question Abstention:** `12/12`
- **Faithfulness:** **`0.8952`** (`94/105` supported; `1` contradicted, `10` unsupported)
- **Per-Question 95% Bootstrap CI (Faithfulness):** `{'mean': 0.8735, 'ci95_low': 0.8026, 'ci95_high': 0.9395, 'n': 24}`
- **Citation Accuracy:** **`0.9459`** (`35/37` verified citations)
- **Per-Question 95% Bootstrap CI (Citation Accuracy):** `{'mean': 0.925, 'ci95_low': 0.8, 'ci95_high': 1.0, 'n': 20}`

---

## 3. Module 2 — Scientific Paper Summarization

- **Abstract-Only Page-Citation Block Guard:** `True`
- **Factual Accuracy:** **`0.9322`** (`344/369` verifiable claims strictly correct; `20` partially correct, `1` incorrect, `4` unsupported, `0` not verifiable)
- **Per-Paper 95% Bootstrap CI (Factual Accuracy):** `{'mean': 0.9372, 'ci95_low': 0.8917, 'ci95_high': 0.973, 'n': 10}`

| Paper ID | Factual Accuracy | Verifiable Claims | Correct | Partial | Incorrect | Unsupported |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1604.03169v2` | `0.9143` | 35 | 32 | 3 | 0 | 0 |
| `2508.10817v1` | `0.9333` | 30 | 28 | 2 | 0 | 0 |
| `2508.08317v1` | `0.9762` | 42 | 41 | 1 | 0 | 0 |
| `2601.17290v1` | `0.9796` | 49 | 48 | 1 | 0 | 0 |
| `2509.12274v1` | `0.9500` | 40 | 38 | 2 | 0 | 0 |
| `2506.05167v2` | `1.0000` | 24 | 24 | 0 | 0 | 0 |
| `1906.09020v2` | `0.8864` | 44 | 39 | 2 | 1 | 2 |
| `2601.03794v1` | `1.0000` | 34 | 34 | 0 | 0 | 0 |
| `2510.26012v3` | `0.9643` | 28 | 27 | 1 | 0 | 0 |
| `2308.16688v1` | `0.7674` | 43 | 33 | 8 | 0 | 2 |

---

## 4. Module 3 — Multi-Paper Literature Review (Selected-Paper Literature Review)

- **Scope Labeling:** Outputs are labeled `Selected-Paper Literature Review` unless explicit multi-database systematic screening metadata is provided.
- **Faithfulness:** **`0.9806`** (`101/103`)
- **Citation Accuracy:** **`0.9726`** (`71/73`)
- **Factual Accuracy:** **`0.9223`** (`95/103`)

| Review Set | Faithfulness | Citation Accuracy | Factual Accuracy | Citations | Verifiable Claims |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `plant_disease_detection_5` | `0.9815` | `0.9615` | `0.9444` | 26 | 54 |
| `automated_literature_synthesis_5` | `0.9796` | `0.9787` | `0.8980` | 47 | 49 |