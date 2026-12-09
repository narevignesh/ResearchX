"""
Offline tests (no database, model weights, or network) for the evaluation framework and the retrieval fixes.

Run:  python -m pytest tests/test_eval_framework.py -q

These are UNIT / OFFLINE-INTEGRATION tests of deterministic logic (metric math, splitting, scorers, gating).
They say nothing about ResearchX's real retrieval, summary or RAG quality; that comes only from
`python -m app.evaluation` against the real corpus and providers.
"""
import json
import math
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Heavy ML / provider libraries are replaced by stubs ONLY when they are not installed.
for _m in ["faiss", "torch", "sentence_transformers", "google", "google.genai", "google.genai.types", "groq",
           "fastapi", "fastapi.responses", "fastapi.staticfiles", "fastapi.templating", "uvicorn"]:
    try:
        __import__(_m)
    except Exception:
        sys.modules[_m] = MagicMock()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app.evaluation as ev  # noqa: E402
import app.retrieval as retr  # noqa: E402


# ----------------------------------------------------------------------------- ranking metrics
def test_precision_denominator_is_k_not_results_returned():
    m = ev._compute_ranking_metrics(["a", "x", "y"], {"a"})
    assert m["p@5"] == pytest.approx(1 / 5)            # standard definition
    assert m["p@5_legacy"] == pytest.approx(1 / 3)     # previous behaviour kept for comparability


def test_graded_ndcg_matches_hand_computation():
    m = ev._compute_ranking_metrics(["a", "b", "c"], {"a": 2, "c": 1, "b": 0})
    dcg = 3 / math.log2(2) + 0 + 1 / math.log2(4)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)


def test_duplicates_cannot_inflate_ndcg_or_recall():
    m = ev._compute_ranking_metrics(["a", "a", "a"], {"a"})
    assert m["ndcg@5"] == pytest.approx(1.0)
    assert m["r@5"] == pytest.approx(1.0)
    assert m["dup_rate"] == pytest.approx(2 / 3)


def test_mrr_recall_and_label_ceiling():
    m = ev._compute_ranking_metrics(["x", "y", "r1", "z", "r2"], {"r1", "r2", "r3"})
    assert m["mrr"] == pytest.approx(1 / 3)
    assert m["r@5"] == pytest.approx(2 / 3)
    assert m["p@5"] == pytest.approx(2 / 5)
    assert m["p@5_ceiling"] == pytest.approx(3 / 5)    # only 3 labelled relevant papers exist
    assert ev._compute_ranking_metrics([], {"a"})["mrr"] == 0.0


# ----------------------------------------------------------------------------- split / validation
def _synthetic_benchmark(n=120, domains=("cs", "bio", "phys")):
    items = []
    for i in range(n):
        items.append({
            "query_id": f"Q_{i:03d}", "query": f"query {i}", "domain": domains[i % len(domains)],
            # every 10th query shares a relevant paper with the previous one -> must stay in the same split
            "relevant_paper_ids": [f"2001.{i:05d}", f"2002.{i:05d}"] + ([f"2001.{i - 1:05d}"] if i % 10 == 5 else []),
        })
    return items


def test_split_is_deterministic_leak_free_and_keeps_groups_together():
    items = _synthetic_benchmark()
    a, b = ev.split_benchmark(items), ev.split_benchmark(list(reversed(items)))
    assert a["splits"] == b["splits"]                                  # independent of input order
    assert a["leakage"]["leak_free"] is True
    assert sum(a["sizes"].values()) == len(items)
    assert not (set(a["splits"]["dev"]) & set(a["splits"]["test"]))
    where = {q: name for name, qs in a["splits"].items() for q in qs}
    for i in range(5, 120, 10):                                        # linked pairs share a split
        assert where[f"Q_{i:03d}"] == where[f"Q_{i - 1:03d}"]
    assert abs(a["sizes"]["dev"] / len(items) - 0.6) < 0.1


def test_split_does_not_change_when_query_text_is_edited():
    items = _synthetic_benchmark()
    before = ev.split_benchmark(items)["splits"]
    items[7]["query"] = "totally different wording"
    assert ev.split_benchmark(items)["splits"] == before


def test_validate_benchmark_flags_small_single_domain_and_unverified_labels():
    v = ev.validate_benchmark(_synthetic_benchmark(n=30, domains=("cs",)))
    assert v["meets_min_queries"] is False and v["meets_min_domains"] is False
    assert v["label_provenance"] == "unverified_provenance"
    ok = ev.validate_benchmark(_synthetic_benchmark(n=120))
    assert ok["meets_min_queries"] and ok["meets_min_domains"]


# ----------------------------------------------------------------------------- RAG / summary scorers
def test_keyword_matching_does_not_credit_substrings_of_larger_tokens():
    assert not ev._keyword_present("the 1380 images from 2038", "38")
    assert not ev._keyword_present("collected in 2014", "14")
    assert ev._keyword_present("38 classes across 14 crops", "38")
    assert ev._keyword_present("online accuracy was 31.40%", "31.4")
    assert ev._keyword_present("reached 99.35% accuracy", "99.35%")
    assert ev._keyword_present("54,306 images", "54,306")
    assert not ev._keyword_present("154,306 images", "54,306")


def test_refusal_detector_rejects_hallucinated_answers_the_old_check_accepted():
    hallucinated = "Notably, the GPU reached 72 C, another detail recorded in the appendix."
    legacy = any(t in hallucinated.lower() for t in ["not", "does not", "no ", "unavailable", "cannot", "not mention"])
    assert legacy is True                                   # old check would have called this a refusal
    assert ev._is_refusal(hallucinated) is False
    assert ev._is_refusal("The paper does not report the GPU temperature.")
    assert ev._is_refusal("I cannot find this in the provided context.")
    assert ev._is_refusal("No information about GPU temperature is available.")


# ----------------------------------------------------------------------------- retrieval fixes
def test_blood_cancer_guard_no_longer_accepts_any_abstract_containing_the_word_all():
    eng = retr.HybridRetrievalEngine.__new__(retr.HybridRetrievalEngine)
    unrelated = "we evaluate all methods on image data and report results for all settings"
    assert eng._validate_domain_intent("blood cancer detection", ["blood", "cancer"], [], [],
                                       "a study of image methods", unrelated) is False
    related = "classification of acute lymphoblastic leukemia cells from microscopy"
    assert eng._validate_domain_intent("blood cancer detection", ["blood", "cancer"], [], [],
                                       "leukemia cell classification", related) is True


def test_pool_size_preserves_legacy_formula_and_supports_override(monkeypatch):
    assert retr.HybridRetrievalEngine._pool_size(10) == 42
    assert retr.HybridRetrievalEngine._pool_size(5) == 30
    monkeypatch.setattr(retr.config, "RETRIEVAL_POOL_OVERRIDE", 100)
    assert retr.HybridRetrievalEngine._pool_size(10) == 100
    monkeypatch.setattr(retr.config, "RETRIEVAL_POOL_OVERRIDE", 0)
    monkeypatch.setattr(retr.config, "RETRIEVAL_POOL_SIZE", 20)
    assert retr.HybridRetrievalEngine._pool_size(10) == 20


def test_encode_applies_per_call_max_seq_length_and_restores_previous_value():
    seen = []

    class FakeModel:
        max_seq_length = 96

        def encode(self, texts, **kw):
            import numpy as np
            seen.append(self.max_seq_length)
            return np.ones((len(texts), 384), dtype="float32")

    svc = retr.EmbeddingService()
    svc._model = FakeModel()
    svc.encode(["a"])
    svc.encode(["a"], max_seq_length=256)
    svc.encode(["a"])
    assert seen == [96, 256, 96] and svc._model.max_seq_length == 96


# ----------------------------------------------------------------------------- end-to-end gating (fake engine + tiny DB)
class _FakeEngine:
    """Retrieval engine stand-in whose ranking quality is controlled by the test."""

    def __init__(self, truth, good=True):
        self.truth, self.good, self.hybrid_kwargs = truth, good, []
        self.embedder = SimpleNamespace(encode=lambda x: None)
        self._search_cache = {}

    def _pool_size(self, k):
        return 42

    def _ranked(self, q):
        rel = sorted(self.truth.get(q, set()))
        filler = [f"9999.{i:05d}" for i in range(10)]
        return (rel + filler) if self.good else (filler + rel[:1])

    def _wrap(self, ids):
        return [{"paper": {"clean_id": i, "title": "t", "abstract": "a"}} for i in ids]

    def bm25_search(self, q, top_k=80, **kw):
        return self._wrap(self._ranked(q)[:top_k])

    def semantic_rerank_search(self, q, top_k=10):
        return self._wrap(self._ranked(q)[:top_k])

    def hybrid_search(self, q, top_k=10, **kw):
        self.hybrid_kwargs.append(kw)
        return {"results": self._wrap(self._ranked(q)[:top_k])}


def _service(tmp_path, monkeypatch, items, good=True, present_all=True):
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps(items))
    db = tmp_path / "t.db"
    if db.exists():
        db.unlink()
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE papers (clean_id TEXT)")
    ids = {p for it in items for p in it["relevant_paper_ids"]}
    if not present_all:
        ids = {p for p in ids if not p.endswith("0")}                 # some labels missing from the DB
    conn.executemany("INSERT INTO papers VALUES (?)", [(i,) for i in ids])
    conn.commit()
    conn.close()

    def _open():
        c = sqlite3.connect(db)
        c.row_factory = sqlite3.Row
        return c

    truth = {it["query"]: set(it["relevant_paper_ids"]) for it in items}
    engine = _FakeEngine(truth, good=good)
    monkeypatch.setattr(ev, "_open_readonly_db", _open)
    monkeypatch.setattr(ev, "retrieval_engine", engine)
    monkeypatch.setattr(ev, "SEARCH_DOMAIN_QUERIES", [])
    return ev.EvaluationService(benchmark_path=bench), engine


def test_all_queries_are_evaluated_by_default_and_uploads_are_excluded(tmp_path, monkeypatch):
    items = _synthetic_benchmark(n=60)
    svc, engine = _service(tmp_path, monkeypatch, items)
    res = svc.evaluate_retrieval()
    assert res["queries_evaluated"] == 60                             # no silent 25-query cap
    assert all(kw.get("include_uploaded") is False for kw in engine.hybrid_kwargs)
    assert res["bm25_pool_recall"] == pytest.approx(1.0)


def test_small_or_single_domain_benchmark_can_never_be_PASSED(tmp_path, monkeypatch):
    svc, _ = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=60), good=True)
    res = svc.evaluate_retrieval()
    assert res["hybrid_rrf"]["mrr"] == pytest.approx(1.0)             # perfect ranker...
    assert res["status"] == "PARTIALLY_EVALUATED"                     # ...still not PASSED on 60 queries
    assert "inadequate" in res["status_reason"]


def test_adequate_benchmark_is_gated_on_measured_quality(tmp_path, monkeypatch):
    svc, _ = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=120), good=True)
    assert svc.evaluate_retrieval()["status"] == "PASSED"
    svc, _ = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=120), good=False)
    res = svc.evaluate_retrieval()
    assert res["status"] == "FAILED" and res["hybrid_rrf"]["mrr"] < ev.RETRIEVAL_QUALITY_GOALS["mrr"]


def test_missing_labels_are_reported_not_silently_dropped(tmp_path, monkeypatch):
    svc, _ = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=40), present_all=False)
    res = svc.evaluate_retrieval()
    cov = res["label_coverage"]
    assert cov["labels_present_in_db"] < cov["labels_total"] and cov["label_db_coverage"] < 1.0


def test_heldout_test_split_is_locked_until_final_run(tmp_path, monkeypatch):
    svc, _ = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=120))
    with pytest.raises(PermissionError):
        svc.evaluate_retrieval(split="test")
    dev = svc.evaluate_retrieval(split="dev")
    test = svc.evaluate_retrieval(split="test", allow_test=True)
    assert dev["queries_evaluated"] + test["queries_evaluated"] < 120
    assert test["reporting_scope"] == "split=test"


# ----------------------------------------------------------------------------- sweep & judging pool
def test_sweep_refuses_test_split_and_restores_settings(tmp_path, monkeypatch):
    svc, engine = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=120))
    monkeypatch.setattr(ev, "REPORTS_DIR", tmp_path)
    with pytest.raises(PermissionError):
        svc.run_retrieval_sweep(split="test")
    before = (ev.config.RETRIEVAL_POOL_OVERRIDE, ev.config.RRF_K)
    out = svc.run_retrieval_sweep(split="dev")
    assert (ev.config.RETRIEVAL_POOL_OVERRIDE, ev.config.RRF_K) == before       # application settings untouched
    assert {r["factor"] for r in out["results"]} == {"pool_override", "rrf_k", "min_relevance"}
    assert len(out["results"]) == 12 and (tmp_path / "ResearchX_RETRIEVAL_SWEEP_dev.json").exists()


def test_judging_pool_is_blinded_deduplicated_and_deterministic(tmp_path, monkeypatch):
    svc, engine = _service(tmp_path, monkeypatch, _synthetic_benchmark(n=12))
    a = svc.export_judging_pool(out_dir=tmp_path / "a", depth=5)
    b = svc.export_judging_pool(out_dir=tmp_path / "b", depth=5)
    csv_a, csv_b = Path(a["worksheet"]).read_text(), Path(b["worksheet"]).read_text()
    assert csv_a == csv_b                                              # deterministic
    header = csv_a.splitlines()[0]
    assert "bm25" not in header and "hybrid" not in header and "rank" not in header   # no system identity or rank
    assert "bm25" not in csv_a.split("\n", 1)[1]
    key = json.loads(Path(a["system_key"]).read_text())
    assert key["Q_000"] and all(set(v) <= {"bm25", "semantic_rerank", "hybrid"} for v in key["Q_000"].values())
    rows = csv_a.splitlines()[1:]
    assert len(rows) == a["rows_to_judge"]
    assert len({(r.split(",")[0], r.split(",")[2]) for r in rows}) == len(rows)       # one row per (query, paper)
    with pytest.raises(PermissionError):
        svc.export_judging_pool(out_dir=tmp_path / "c", split="test")


def test_foreign_paper_distractor_chunks_with_overlapping_vocab_rejected():
    from app.rag import DocumentIsolationError, RAGEngine
    chunks_a = [
        {
            "paper_id": "1604.03169v2", "arxiv_id": "1604.03169v2", "chunk_id": "1604_c0",
            "document_hash": "hash_a", "source_type": "pdf_fulltext",
            "text": "PlantVillage CNN reached 99.35% accuracy across 38 classes.",
        },
    ]
    distractor_b = [
        {
            "paper_id": "2508.10817v1", "arxiv_id": "2508.10817v1", "chunk_id": "2508_c0",
            "document_hash": "hash_b", "source_type": "pdf_fulltext",
            "text": "PlantVillage EfficientNet-B1 reached 94.7% accuracy across 101 classes.",
        },
    ]
    kept = RAGEngine.validate_chunks_belong_to_selection(chunks_a, ["1604.03169v2"])
    assert len(kept) == 1 and kept[0]["paper_id"] == "1604.03169v2"
    with pytest.raises(DocumentIsolationError):
        RAGEngine.validate_chunks_belong_to_selection(chunks_a + distractor_b, ["1604.03169v2"])


# ----------------------------------------------------------------------------- dual-annotator kappa & RAG/summary helpers
def test_compute_annotator_agreement_kappa_and_disagreements(tmp_path):
    csv_file = tmp_path / "judged.csv"
    csv_file.write_text(
        "query_id,query,paper_id,title,abstract,grade,annotator_id,notes\n"
        "Q_001,q,2001.00001,t,a,2,ann_a,ok\n"
        "Q_001,q,2001.00001,t,a,2,ann_b,ok\n"
        "Q_001,q,2001.00002,t,a,1,ann_a,ok\n"
        "Q_001,q,2001.00002,t,a,0,ann_b,diff\n"
        "Q_002,q2,2002.00001,t,a,0,ann_a,ok\n"
        "Q_002,q2,2002.00001,t,a,0,ann_b,ok\n"
        "Q_002,q2,2002.00002,t,a,2,ann_a,ok\n"
        "Q_002,q2,2002.00002,t,a,2,ann_b,ok\n",
        encoding="utf-8",
    )
    res = ev.compute_annotator_agreement(csv_file)
    assert res["status"] == "MEASURED"
    assert res["n_paired"] == 4
    assert res["exact_agreement"] == 3
    assert res["disagreements"] == 1
    assert res["disagreement_rate"] == pytest.approx(0.25)
    assert res["major_disagreements_diff_2"] == 0
    assert 0.5 < res["cohens_kappa"] < 0.8
    assert res["quadratic_weighted_kappa"] > res["cohens_kappa"]


def test_rag_tokenize_strips_stopwords_and_expands_hyphens():
    from app.rag import DocumentVectorStore

    toks = DocumentVectorStore._tokenize("What single-cell pre-training accuracy was achieved?")
    assert "what" not in toks and "was" not in toks
    assert "single-cell" in toks and "single" in toks and "cell" in toks and "singlecell" in toks
    assert "pre-training" in toks and "pretraining" in toks and "accuracy" in toks


def test_bm25_anchor_prioritization_retains_specific_terms():
    eng = retr.HybridRetrievalEngine.__new__(retr.HybridRetrievalEngine)
    eng.extractor = retr.KeywordExtractor()
    q_info = eng.extractor.extract("Automated bone fracture detection and localization in radiographs")
    assert "fracture" in q_info["tokens"] and "radiographs" in q_info["tokens"]


