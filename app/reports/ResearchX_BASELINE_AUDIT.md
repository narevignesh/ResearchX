# ResearchX Baseline Audit & Evaluation-Framework Fixes

- **Audited commit:** `fca6081` (HEAD at audit time). Branch with changes: `eval-audit-fixes`.
- **Scope of this document:** static audit of the code, committed reports and committed benchmark; fixes to the
  evaluation framework and four code defects; offline tests of those fixes.
- **What this document is NOT:** a before/after measurement of ResearchX quality. The 287,421-paper database is
  git-ignored, the embedding model and LLM providers were not reachable from the audit environment, so **no retrieval,
  summary, RAG or literature-review quality number was re-measured and none is claimed to have improved.**
  Every "likely effect" below is a hypothesis to be tested with the commands in section 6.

Line numbers refer to the audited commit (`git show fca6081:<file>`).

---

## 1. Baseline reconciliation (the numbers you quoted vs. the committed report)

The committed report (`app/reports/ResearchX_COMPLETE_EVALUATION_REPORT.md`, 2026-12-08 22:52) was produced at commit
**`b96d6a0`**, not at HEAD. `fca6081` was committed 20 minutes later and changed summarisation (17-part summaries,
claim verification). The report therefore does not describe the current code.

| Item | Quoted baseline | Committed report |
|---|---|---|
| Summaries | 2 passed, 2 failed, 1 not evaluated | 3 passed, 2 failed, 0 not evaluated |
| Live RAG QA | 7/7, ~7.7 s | 6/7 (`PARTIALLY_EVALUATED`), 13.3 s |
| BM25 / semantic / hybrid avg ms | 121.4 / 726.3 / 1542.7 | 93.9 / 715.7 / 1590.8 (1542.75 is the *cold single query*) |
| Warm-cache search | 0.34 ms | 0.92 ms |
| Retrieval metrics (P@5, R@10, MRR, nDCG) | as quoted | match |

Either a later un-committed run exists or the quoted figures are from another run. **Re-run on HEAD before using any
figure as the baseline.**

## 2. Findings (verified by reading code)

### 2.1 Why "n = 25" and why the benchmark cannot support the claims made from it
| # | Finding | Evidence | Consequence |
|---|---|---|---|
| E1 | Only the first 25 of 50 benchmark queries are scored | CLI default `--max-queries 25` (evaluation.py:1534); `verified[:max_queries]` (:450) | Half the benchmark is silently unused |
| E2 | Missing ground-truth IDs are dropped, and queries left with none are dropped, with no report | `_load_db_verified_retrieval_queries` (:414-450) | Denominators change invisibly |
| E3 | Benchmark is one domain (`Computer Science / AI`, 50/50) | `retrieval_benchmark.json` | No evidence about any other domain |
| E4 | Queries 26-50 are title-lookups of landmark papers (YOLO, Mask R-CNN, LLaMA…) | same | Measures known-item search, not topic search |
| E5 | `verified_by` is a free-text string on every item; no annotator IDs, no second reviewer | same | Label quality is unverifiable |
| E6 | 41 of 53 relevant papers are labelled for more than one query | computed | Queries are heavily entangled; a leak-free split gives 34/8/8 (a held-out set of 8 is unusable) |
| E7 | Binary labels, 2.28 relevant papers per query | computed | Precision@5 ceiling is **0.456** (0.504 on the 25 queries run). Reported hybrid P@5 0.1253 is ~25 % of that ceiling. **This corrects an estimate I gave earlier (0.2-0.4): labels cap P@5 at about 0.5, they do not explain a value of 0.125.** |
| E8 | Precision@k divided by `min(k, results returned)` instead of `k` | evaluation.py:226 | Non-standard; rewards returning fewer results. Explains the odd 0.1253 (not a multiple of 1/125) |
| E9 | nDCG credited duplicate IDs repeatedly | `_dcg_at_k` over un-deduplicated list | Could exceed 1.0 (dup rate is currently 0, so no effect on past numbers) |
| E10 | Per-method `status` hard-coded `"PASSED"`; category status depended only on 3 domain-keyword checks | :495 | Any MRR passed; this is the structural-PASS problem you flagged |
| E11 | Benchmark runs called `hybrid_search` with `include_uploaded=True` (default) | retrieval.py `hybrid_search` signature | Results depend on whatever PDFs are in the uploads registry; not reproducible |
| E12 | "Domain disambiguation = 1.0" tests 3 queries (plant disease, blood cancer, RAG) against hand-written rules for exactly those domains | `SEARCH_DOMAIN_QUERIES`, `_validate_domain_intent` | Rules tested against themselves |

### 2.2 Retrieval design
| # | Finding | Evidence | Likely effect (hypothesis) |
|---|---|---|---|
| R1 | **"Hybrid RRF" is mostly not RRF.** Final score = 0.42·cosine + 0.24·RRF + 0.14·BM25 + 0.20·concept, then floors `max(relevance, 0.78+…)` for title matches, then a 0.45 cut-off | retrieval.py:767-769 | Title-lookup benchmark queries (E4) benefit directly from the floors; weights have no documented tuning protocol |
| R2 | The ablation is not like-for-like: "semantic rerank" embeds the raw query (incl. "Find research papers about…", :897); hybrid embeds the cleaned query + expansions and also applies the domain filter and the 0.45 cut-off | retrieval.py | Hybrid-vs-semantic gaps mix several changes |
| R3 | Documents are embedded as title + first **170 characters** of abstract, with `max_seq_length = 96` | retrieval.py:223, doc_texts | Semantic rerank sees little beyond the title |
| R4 | The pool is `min(max(top_k·3+12, 30), RETRIEVAL_POOL_SIZE)` (:592), so with `top_k=10` the pool is **42 regardless of `RETRIEVAL_POOL_SIZE`**; setting the env var higher does nothing | retrieval.py:592 | The pool size could not be tuned as documented |
| R5 | Recall@10 is identical (0.4333) for BM25, rerank and hybrid | report | Consistent with all three reordering one 42-document pool; **pool recall was never measured** and is the ceiling for everything downstream |
| R6 | Blood-cancer guard accepted any text containing the word `"all"` (intended for "ALL" leukaemia) | retrieval.py:535 | Guard was nearly vacuous for that domain |
| R7 | Query expansions, conflicts and guards exist only for ~9 hand-picked topics (blood cancer, plant disease, brain/lung/skin cancer, RAG) | retrieval.py | Behaviour outside those topics is un-engineered; evaluation should not be dominated by them |
| R8 | Hybrid latency ≈ 2× semantic rerank (1.59 s vs 0.72 s) | report | Cause not established; candidates: repeated manifest read when FAISS is absent, regex loops, O(n²) canonical de-dup. **Profile before optimising.** |

### 2.3 PDF processing / chunking
| # | Finding | Evidence |
|---|---|---|
| P1 | Chunks are built per page and never cross page boundaries; section name is metadata only, not part of the chunk text | pdf_processor.py:428-478 |
| P2 | Overlap is `buf[-150:]` — a raw character slice that starts mid-word/mid-sentence | :457 |
| P3 | `clean_text` joins every `word-\nword` pair, which also fuses real compounds ("end-\nto-end" → "endto-end") | :83-90 |
| P4 | 800-character chunks are small for result tables and method descriptions | config.py |

### 2.4 Summarisation (differs from the project description)
| # | Finding | Evidence |
|---|---|---|
| S1 | There is **no per-chunk summary followed by a merge.** The pipeline selects ≤ 34,000 characters of chunks by a heuristic score and makes one LLM call; an LLM "notes" pass runs only for papers with > 28 chunks and > 51,000 characters | analysis.py:238, 318 |
| S2 | `_score_chunk` hard-codes terms tied to the evaluation papers: `geranium`, `plantvillage`, `googlenet`, `alexnet`, `efficientnet`… (added in `e66f8ef`, 2026-12-06 — the same commit in which paper `2509.12274` first appears in the repository, i.e. while these papers were already the test papers) | analysis.py:208; `git log -S geranium` |
| S3 | The literature-review prompt contains hand-written rules for the same five papers (ImageNet/SGD/Adam generalisations, "<75 ms, <1M params", controlled-vs-online accuracy) | analysis.py:1378-1380 |
| S4 | Summary evaluation: 5 papers, all plant-disease; paper 2508.08317v1 has a **single** checkable fact, so its "0.0 coverage" is one binary check | evaluation.py FIVE_TARGET_PAPERS |
| S5 | Fact matching accepted short numbers as substrings ("14" inside "2014") and bag-of-token overlap across the whole summary; it never checks the number belongs to the right model/dataset | evaluation.py:708 |
| S6 | The "100-point rubric" is 45 % structural: methodology-coverage 15, limitations 10 and readability 5 count which sections exist; "results numerical accuracy" (15) is full marks if a results section exists and no flag fired. Claim support defaults to 1.0 when nothing was flagged | evaluation.py rubric block |
| S7 | Summaries are read with `force_refresh=False`, i.e. possibly from a cache produced by older code | evaluation.py:686 |
| S8 | Claim "verification" is an LLM judging an LLM plus token overlap | analysis.py:438-640 |

**S2/S3 matter for your rule "never tune on the data used for final reporting."** I cannot prove intent; the evidence is
that the scoring function and prompt contain vocabulary specific to the five evaluation papers, and the git history shows
the two arriving together. The summary and
literature-review results are therefore not independent evidence. They need new, unseen papers.

### 2.5 RAG
| # | Finding | Evidence |
|---|---|---|
| G1 | `max_seq_length = 96` is set on the shared embedding singleton, so it also applies to RAG chunk embeddings. An 800-character scientific chunk is likely ~150-200 wordpieces (estimate; tokenizer not loadable here), i.e. dense retrieval probably sees only the first half of each chunk | retrieval.py:223, rag.py:86 |
| G2 | Pass rule is **any one** expected keyword (`kw_hits >= 1`); keywords such as `"38"`, `"14"` match as substrings | evaluation.py:860 |
| G3 | Refusal check accepts the substring `"not"` (matches "note", "another", "notably"); offline check passes unanswerable items automatically | evaluation.py:865 |
| G4 | The benchmark is 7 questions on one paper (also one of the five summary papers); the "isolation" test corrupts a chunk ID and checks the guard fires — it does not test whether retrieval leaks text from another paper with overlapping vocabulary | evaluation.py |
| G5 | `_find_ungrounded_numbers` checks only percentages and `0.xx` decimals, and only that the number appears *somewhere* in the evidence | rag.py:384 |

## 3. Changes made (branch `eval-audit-fixes`)

All changes preserve default runtime behaviour except R6 (bug fix). Nothing was tuned.

| File | Change | Addresses |
|---|---|---|
| `app/evaluation.py` | Standard Precision@k (÷k), graded-relevance nDCG, duplicate-safe; legacy P@k still reported as `precision@5_legacy_denominator`; adds P@10, R@5, label-ceiling, P50 latency | E7-E9 |
| | Evaluates **all** queries by default (`--max-queries 0`); reports label coverage and dropped queries | E1, E2 |
| | Benchmark runs use `include_uploaded=False` | E11 |
| | Measures BM25 **pool recall** and per-query hybrid-vs-BM25 wins/losses | R5, R1 |
| | Category B status is gated: < 100 queries or < 3 domains ⇒ `PARTIALLY_EVALUATED`; otherwise `PASSED` only if MRR ≥ 0.75, nDCG@10 ≥ 0.70, Recall@10 ≥ 0.70 (your stated goals, set before measuring); per-method status is `MEASURED` | E3, E10 |
| | `validate_benchmark`, deterministic `split_benchmark` (groups queries sharing relevant papers, SHA-256 ordering, leakage audit); `test` split locked behind `--final-test` | E3-E6 |
| | Strict RAG/summary scorers (whole-token numbers, ≥ 50 % keyword ratio, phrase-level refusal). Legacy scores are kept next to them (`*_legacy`) so old and new are comparable | G2, G3, S5 |
| | Rubric output separates content points (/55) from structural points (/45) | S6 |
| | `collect_run_metadata`: commit + dirty flag, library versions, config, SHA-256 of every fixed input | reproducibility |
| | `--sweep` (one-factor sweep of pool size, `RRF_K`, `min_relevance` on dev only) and `--export-judging-pool` (blinded, shuffled, pooled worksheet) | R4, E5, E7 |
| `app/retrieval.py` | Remove `"all"` from hematology guard terms (replaced by "acute lymphoblastic/lymphocytic/myeloid") | R6 |
| | `_pool_size()` helper; `RETRIEVAL_POOL_OVERRIDE` makes the pool tunable; default formula unchanged | R4 |
| | `encode(..., max_seq_length=)` (thread-safe, restores previous value) | G1 |
| `app/config.py` | `RETRIEVAL_POOL_OVERRIDE`, `EMBEDDING_MAX_SEQ_LENGTH`, `RAG_EMBEDDING_MAX_SEQ_LENGTH` (defaults reproduce current behaviour: 0 / 96 / 96) | R4, G1 |
| `app/rag.py` | Chunk/query embeddings use `RAG_EMBEDDING_MAX_SEQ_LENGTH` | G1 |
| `tests/test_eval_framework.py` | 19 offline tests | — |

### Deliberately *not* changed
Defaults for embedding length, chunk size/overlap, RRF constants and blend weights are unchanged. Flipping them without a
measured before/after would break the rule against unevidenced improvement claims. They are now configurable so the
comparison can be run.

## 4. Verification performed

- `python -m pytest tests/test_eval_framework.py` → **19 passed** (heavy ML libraries stubbed; no DB, model or network).
- **Mutation check:** re-introducing each original bug (vacuous `"all"` guard, precision ÷ returned, bare-`"not"` refusal,
  25-query cap) makes exactly the corresponding test fail.
- The updated report writer renders the old committed results JSON without error (new fields show `None`).
- `validate_benchmark` / `split_benchmark` were run on the real `retrieval_benchmark.json` (figures in E3-E7).
- These tests establish that the evaluation *logic* is correct. They establish nothing about retrieval, summary, RAG or
  review quality.

## 5. Status of each module after this change (honest labels)

| Module | Status | Reason |
|---|---|---|
| A Dataset integrity | PASSED (unchanged; not re-run) | Structural checks only |
| B Retrieval | **PARTIALLY EVALUATED** on the current benchmark (50 queries, 1 domain, unverified labels) | Will be reported as such by the new code |
| C PDF / dedup | PARTIALLY EVALUATED | 1 synthetic PDF + 1 catalogue paper; none of the edge cases in your list (scanned, no-identifier, version pairs, similar-title) tested |
| D Summaries | NOT VALIDATED | Single-domain, 5 papers, benchmark-specific tuning (S2), stale-cache risk (S7) |
| E RAG | PARTIALLY EVALUATED | 7 questions, one paper, keyword scoring |
| F Literature review | PARTIALLY EVALUATED | Structural/export checks only; prompt tuned to the same papers (S3) |
| G Providers | SKIPPED for quality | Mocked fault matrix only |

## 6. What must be run next (needs the DB, model and provider keys)

```bash
# 0. Re-baseline on HEAD with the corrected metrics (compare *_legacy fields to the old report)
python -m app.evaluation --skip-llm --no-pdf

# 1. Benchmark governance
python -m app.evaluation --validate-benchmark
python -m app.evaluation --write-splits

# 2. Fix the labels first: pooled, blinded, two annotators per query (grades 0/1/2)
python -m app.evaluation --export-judging-pool --split dev

# 3. Tune on dev only, confirm on val, never test
python -m app.evaluation --sweep --split dev
EMBEDDING_MAX_SEQ_LENGTH=256 python -m app.evaluation --skip-llm --split dev      # R3
RAG_EMBEDDING_MAX_SEQ_LENGTH=256 python -m app.evaluation --split dev             # G1

# 4. Final, once, after all choices are frozen
python -m app.evaluation --split test --final-test
```

## 7. Work still required before the project goals can be claimed

1. **Benchmark** ≥ 100 multi-domain queries with graded, pooled, double-annotated labels; split on query groups.
2. **Retrieval:** measure pool recall first; if it is low, a larger pool or a dense first stage is justified, otherwise
   reranking/fusion is the lever. Replace the fixed blend weights with a documented, dev-set-fitted fusion and compare
   it with plain RRF in a like-for-like ablation (same query text, same filters).
3. **Summaries:** new unseen papers; claim-level entailment against source spans (paraphrase-tolerant) plus a separate
   numeric check that binds each number to its entity; remove paper-specific vocabulary from `_score_chunk` and the
   review prompt; decide whether to implement real per-chunk hierarchical summarisation or correct the description.
4. **RAG:** ≥ 100 questions over ≥ 10 papers, including overlapping-vocabulary papers and unanswerable questions;
   retrieval metrics against labelled evidence chunks; NLI/LLM-judge faithfulness validated on a hand-labelled sample.
5. **Literature review:** per-paper fact records first, then constrain every synthesised claim to cite a record ID and
   validate it programmatically; evaluate on unseen paper sets.
6. **PDF:** build the edge-case suite in your section 5 (scanned/no-text, no identifiers, v1/v2 pairs, similar titles).
7. **Performance:** profile hybrid search (R8) and measure token/LLM cost; report cold, normal and warm latency separately.
