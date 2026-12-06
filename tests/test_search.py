"""
ResearchX Dataset & Hybrid Retrieval Verification Tests (`tests/test_search.py`).
"""

import time

from app.dataset import dataset_manager, is_valid_arxiv_id, parse_publication_date
from app.evaluation import EvaluationService, evaluation_service
from app.retrieval import retrieval_engine


def test_dataset_integrity():
    stats = dataset_manager.get_dataset_stats(refresh=True)
    assert stats["unique_papers"] == 287421, f"Expected 287,421 papers, got {stats['unique_papers']}"
    assert stats["fts5_indexed_records"] == 287421
    assert stats["missing_titles"] == 0
    assert stats["missing_abstracts"] == 0
    assert stats["number_of_categories"] >= 100

    assert is_valid_arxiv_id("2507.00070v1")
    assert is_valid_arxiv_id("cs-9308101v1")
    d1, y1 = parse_publication_date("06/28/25", "2507.00070v1")
    assert d1 == "2025-06-28" and y1 == "2025"
    d2, y2 = parse_publication_date("8/1/93", "cs/9308101v1")
    assert d2 == "1993-08-01" and y2 == "1993"


def test_topic_retrieval_counts_5_10_20():
    for k in (5, 10, 20):
        res = retrieval_engine.hybrid_search(
            "transformer image classification", top_k=k, use_gemini_fallback=False
        )
        assert len(res["results"]) == k, f"Expected {k} results, got {len(res['results'])}"


def test_blood_cancer_precision():
    t0 = time.time()
    res = retrieval_engine.hybrid_search("blood cancer detection using deep learning", top_k=5, use_gemini_fallback=False)
    elapsed_ms = (time.time() - t0) * 1000
    results = res["results"]
    assert len(results) > 0, "Expected results for blood cancer query"
    for item in results:
        text = f"{item['paper']['title']} {item['paper']['abstract']}".lower()
        assert any(k in text for k in ["leukemia", "leukaemia", "lymphoma", "myeloma", "hematolog", "blood"]), (
            f"Irrelevant paper returned: {item['paper']['title']}"
        )
        assert "pancreatic" not in item["paper"]["title"].lower()
        assert item["match_reason"]
    print(f"[Search] Blood cancer query: {len(results)} results in {elapsed_ms:.1f} ms")


def test_plant_disease_precision_and_no_noise():
    res = retrieval_engine.hybrid_search("plant disease detection", top_k=10, use_gemini_fallback=False)
    results = res["results"]
    assert len(results) > 0
    for item in results:
        t_low = item["paper"]["title"].lower()
        assert "plantar" not in t_low
        assert "power plant" not in t_low
        assert "solar plant" not in t_low


def test_diverse_research_topics():
    topics = [
        ("transformer for medical image classification", ["transformer", "medical", "image"]),
        ("retrieval augmented generation", ["retrieval", "generation", "rag", "passage"]),
        ("deep residual learning image recognition", ["residual", "resnet", "image"]),
    ]
    for query, expected_terms in topics:
        res = retrieval_engine.hybrid_search(query, top_k=5, use_gemini_fallback=False)
        assert len(res["results"]) > 0, f"No results for {query}"
        top_text = f"{res['results'][0]['paper']['title']} {res['results'][0]['paper']['abstract']}".lower()
        assert any(term in top_text for term in expected_terms), f"Top paper mismatched for '{query}'"


def test_insufficient_results_not_padded():
    res = retrieval_engine.hybrid_search("quantum error correction surface code decoder", top_k=50, use_gemini_fallback=False)
    assert len(res["results"]) < 50
    assert res["insufficient_warning"] is not None


def test_retrieval_benchmark_execution(tmp_path):
    ret = evaluation_service.evaluate_retrieval_quality(max_queries=5)
    assert ret["status"] == "Evaluated"
    assert ret["queries_evaluated"] > 0
    assert ret["bm25"]["status"] == "Evaluated"
    assert ret["hybrid"]["status"] == "Evaluated"
    assert ret["hybrid"]["precision@5"] >= ret["bm25"]["precision@5"] * 0.9

    # Missing benchmark file must honestly report Not Evaluated rather than crash or fabricate metrics
    missing_eval = EvaluationService(benchmark_path=tmp_path / "missing_benchmark.json")
    missing_ret = missing_eval.evaluate_retrieval_quality(max_queries=5)
    assert missing_ret["status"] == "Not Evaluated"
    assert "missing" in missing_ret["reason"].lower()
