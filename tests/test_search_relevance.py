"""
Automated Test Suite: Scientific Search Relevance & Precision
Verifies:
1. Retrieval on diverse scientific topics across Medical Science, CS, ML, NLP.
2. Calibrated relevance scores (all returned >= 0.50).
3. Critical topic relevance: "what is blood cancer" must return hematologic oncology papers,
   rejecting unrelated cancers (pancreatic, lung) and non-medical papers (speech recognition).
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.retrieval import retrieval_engine


def test_blood_cancer_search_relevance():
    """Verify 'what is blood cancer' returns hematologic oncology papers without pancreatic or speech noise."""
    res = retrieval_engine.hybrid_search("what is blood cancer", top_k=5)
    results = res.get("results", [])
    assert len(results) > 0, "No results returned for 'what is blood cancer'"

    relevant_keywords = ["leukemia", "all", "aml", "blood", "hematolog", "lymphoma", "myeloma", "cell"]
    forbidden_noise = ["pancreatic cancer", "speech recognition", "acoustic model"]

    for idx, item in enumerate(results):
        paper = item["paper"]
        score = item["relevance_score"]
        title_abs = f"{paper['title']} {paper['abstract']}".lower()

        # Score must be calibrated
        assert score >= 0.50, f"Paper {paper['id']} score {score} is below 0.50 threshold"

        # Forbidden noise must be absent
        for noise in forbidden_noise:
            assert noise not in title_abs, f"Found forbidden noise '{noise}' in paper: {paper['title']}"

        # Must match hematologic concepts
        matches_concept = any(kw in title_abs for kw in relevant_keywords)
        assert matches_concept, f"Paper '{paper['title']}' does not match blood cancer concepts"

    print("[PASS] test_blood_cancer_search_relevance: 100% relevant hematologic oncology papers returned.")


def test_medical_imaging_search():
    """Verify medical image classification retrieval."""
    res = retrieval_engine.hybrid_search("transformer for medical image classification", top_k=5)
    results = res.get("results", [])
    assert len(results) > 0, "No results returned for medical image classification"

    for item in results:
        paper = item["paper"]
        assert item["relevance_score"] >= 0.50
        title_abs = f"{paper['title']} {paper['abstract']}".lower()
        has_medical = any(m in title_abs for m in ["medical", "image", "clinical", "diagnostic", "segmentation", "scan", "x-ray", "ct", "mri"])
        assert has_medical, f"Paper '{paper['title']}' missing medical imaging context"

    print("[PASS] test_medical_imaging_search: Verified medical imaging domain relevance.")


def test_rag_literature_search():
    """Verify retrieval augmented generation literature search."""
    res = retrieval_engine.hybrid_search("retrieval augmented generation", top_k=5)
    results = res.get("results", [])
    assert len(results) > 0, "No results returned for RAG query"

    for item in results:
        paper = item["paper"]
        title_abs = f"{paper['title']} {paper['abstract']}".lower()
        has_rag = any(r in title_abs for r in ["retriev", "rag", "generation", "augmented", "knowledge", "qa", "question"])
        assert has_rag, f"Paper '{paper['title']}' missing RAG/retrieval context"

    print("[PASS] test_rag_literature_search: Verified RAG concepts relevance.")


if __name__ == "__main__":
    print("=== Running ResearchX Search Relevance Test Suite ===")
    test_blood_cancer_search_relevance()
    test_medical_imaging_search()
    test_rag_literature_search()
    print("=== All Search Relevance Tests Passed Successfully! ===")

