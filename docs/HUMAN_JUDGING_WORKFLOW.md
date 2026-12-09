# ResearchX Human Relevance Judging & Dual-Annotator Workflow

This document defines the standardized relevance annotation protocol used to eliminate single-curator bias, measure inter-annotator agreement (Cohen's $\kappa$), and upgrade `label_provenance` from `single_curator_db_abstract` / `unverified_provenance` to `independently_reviewed` in [retrieval_benchmark.json](../data/generated/retrieval_benchmark.json).

---

## 1. Relevance Scale (0 / 1 / 2 Graded Judgments)

Annotators judge `(query_id, paper_id)` pairs using only the paper's **title** and **abstract** (never the ranking score or system name):

| Grade | Label | Criteria |
|---|---|---|
| **2** | Highly Relevant | Directly addresses the core method, task, dataset, or phenomenon asked in the query. A researcher searching that query expects this paper in top results. |
| **1** | Partially Relevant | Shares important methodology, domain, or background findings relevant to the query, or covers the topic within a broader survey/comparison. |
| **0** | Not Relevant | Off-topic, wrong domain/task, or only shares incidental generic keywords (e.g., `"deep learning"`, `"transformer"`, `"optimization"`). |

---

## 2. Blinded Pooling Protocol (`dev` and `val` Only)

To evaluate Precision@K and Recall@K without unjudged false negatives while protecting the held-out `test` split against tuning leakage:

1. Generate a blinded, shuffled worksheet pooling the top-15 results across BM25, semantic reranking, and Weighted Hybrid (never run on `test` during development):
   ```powershell
   python -m app.evaluation --export-judging-pool --split dev
   ```
   - Outputs [`data/generated/judging_pool_blinded.csv`](../data/generated/judging_pool_blinded.csv) and [`data/generated/judging_pool_system_key.json`](../data/generated/judging_pool_system_key.json).
   - Rows are deterministically hash-ordered per query and contain **no system names or ranks** so ranking position cannot bias annotators.
2. Assign **two independent annotators** (e.g., `annotator_a`, `annotator_b`) separate copies of the worksheet so each records `grade` (`0`, `1`, `2`), `annotator_id`, and brief `notes` independently without seeing the other's ratings.

---

## 3. Computing Inter-Annotator Agreement & Adjudicating Disagreements

Combine completed CSV annotations (containing paired rows with `query_id`, `paper_id`, `annotator_id`, `grade`) and score inter-annotator agreement:

```powershell
python -m app.evaluation --score-annotators data/generated/judging_pool_blinded.csv
```

The scorer (`compute_annotator_agreement`) reports:
- **Paired items (`n_paired`):** Total `(query_id, paper_id)` pairs graded by $\ge 2$ distinct annotators.
- **Exact agreement rate:** Fraction of paired items with identical grades.
- **Disagreement count & rate:** Paired items where `grade_a != grade_b`, including major disagreements (`|grade_a - grade_b| == 2`).
- **Cohen's $\kappa$ (unweighted & quadratic weighted):**Chance-corrected agreement coefficient:
  $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
- **Adjudication rule:** Every pair where `grade_a != grade_b` must be resolved by discussion or a third domain adjudicator before recording both annotator IDs in `annotators: ["annotator_a", "annotator_b"]` inside [`retrieval_benchmark.json`](../data/generated/retrieval_benchmark.json).
- **Acceptance gate:** Benchmark provenance switches from `unverified_provenance` / `single_curator_db_abstract` to `independently_reviewed` ONLY when **every** query (`100%`) has `len(annotators) >= 2`.
