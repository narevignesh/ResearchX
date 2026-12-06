"""
ResearchX Document Isolation, Verification Guard & Cache Invalidation Tests (`tests/test_rag.py`).
"""

from pathlib import Path

import pymupdf
import pytest

from app import config
from app.analysis import AnalysisService, analysis_service
from app.pdf_processor import uploaded_paper_registry
from app.rag import DocumentIsolationError, rag_engine


def _make_sample_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Deep Learning for Automated Blood Cell Leukemia Detection\n\nAlice Smith, Bob Jones\n\nAbstract\nWe propose HemaNet, a convolutional attention network for acute lymphoblastic leukemia classification from bone marrow smears.\n\nMethodology\nHemaNet applies stain normalization followed by multi-scale depthwise separable convolutions.", fontsize=11)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Experiments and Results\nEvaluated on 3,256 peripheral blood smear images with an 80/20 train-test split, HemaNet achieves 94.2% accuracy and 0.93 F1-score.\n\nLimitations\nSingle-center dataset evaluation.", fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_upload_extraction_and_isolated_indexing(tmp_path):
    sample_pdf = _make_sample_pdf(tmp_path / "sample_hemanet.pdf")
    record = uploaded_paper_registry.register_upload(sample_pdf, "sample_hemanet.pdf")
    try:
        assert record["id"].startswith("upload_")
        assert record["is_uploaded"] is True
        assert record["document_hash"]

        store = rag_engine.store.ensure_paper_indexed(record["id"])
        assert len(store["chunks"]) > 0
        for ch in store["chunks"]:
            assert ch["paper_id"] == record["id"]
            assert ch["upload_id"] == record["id"]
            assert ch["document_hash"] == record["document_hash"]
            assert ch["page_number"] >= 1
            assert ch["section_name"]
            assert ch["chunk_id"]
            assert ch["text"]
    finally:
        uploaded_paper_registry.remove_paper(record["id"])


def test_per_paper_isolation_across_two_papers():
    pid_a, pid_b = "2507.00070v1", "2512.18500v1"
    chunks_a = rag_engine.store.retrieve_for_paper(pid_a, "methodology and dataset", top_k=3)
    chunks_b = rag_engine.store.retrieve_for_paper(pid_b, "methodology and dataset", top_k=3)

    assert len(chunks_a) > 0 and len(chunks_b) > 0
    assert all(c["paper_id"] == pid_a for c in chunks_a)
    assert all(c["paper_id"] == pid_b for c in chunks_b)
    assert {c["chunk_id"] for c in chunks_a}.isdisjoint({c["chunk_id"] for c in chunks_b})


def test_contamination_guard_aborts_on_foreign_chunk():
    pid = "2507.00070v1"
    store = rag_engine.store.ensure_paper_indexed(pid)
    original_id = store["chunks"][0]["paper_id"]
    try:
        store["chunks"][0]["paper_id"] = "FOREIGN_PAPER_999"
        with pytest.raises(DocumentIsolationError):
            rag_engine.store.retrieve_for_paper(pid, "plant disease", top_k=3)
    finally:
        store["chunks"][0]["paper_id"] = original_id


def test_wrong_pdf_hash_and_cache_invalidation():
    pid = "2507.00070v1"
    store = rag_engine.store.ensure_paper_indexed(pid)
    orig_hash = store["chunks"][0]["document_hash"]
    try:
        store["chunks"][0]["document_hash"] = "wrong_sha256_hash_for_another_pdf"
        with pytest.raises(DocumentIsolationError):
            rag_engine.store.get_all_chunks(pid)
    finally:
        store["chunks"][0]["document_hash"] = orig_hash

    with pytest.raises(ValueError):
        rag_engine.store.ensure_paper_indexed("9999.99999v99")

    # Changing PDF document_hash invalidates cached summary key immediately
    k1 = AnalysisService._summary_cache_key("upload_test", "hash_v1")
    k2 = AnalysisService._summary_cache_key("upload_test", "hash_v2")
    assert k1 != k2


def test_summary_verification_catches_fabricated_numbers_and_bad_citations():
    bad_nums = AnalysisService._find_ungrounded_numbers(
        "The model achieved 99.87% accuracy and 0.9912 F1.",
        "This paper evaluates leaf disease classification on 12 classes with 91.05% mAP.",
    )
    assert "99.87%" in bad_nums
    assert "0.9912" in bad_nums

    chunks = [{"page_number": 1, "section_name": "Abstract", "text": "Plant disease detection with YOLO achieved 91.05% mAP."}]
    draft = {
        "executive_summary": "Summary with 91.05% mAP.",
        "experimental_results": ["Reported 91.05% mAP.", "Fabricated 99.87% accuracy."],
        "citations": [{"claim": "YOLO mAP", "page_number": 99, "section_name": "Results", "excerpt": "91.05%"}],
    }
    verified_raw, ver_meta = analysis_service._verify_and_correct_summary(
        cid="2507.00070v1",
        doc_hash="hash_abc",
        meta={"title": "Test Paper", "abstract": "Plant disease detection with YOLO."},
        chunks=chunks,
        evidence_block="[Page 1 | Section: Abstract]\nPlant disease detection with YOLO achieved 91.05% mAP.",
        draft=draft,
        source_mode="pdf_fulltext",
    )
    assert ver_meta["citation_checks_passed"] is False or ver_meta["regenerated"] is True
    assert bool(verified_raw.get("executive_summary"))
    assert all("99.87%" not in str(x) for x in verified_raw.get("experimental_results", []))
    assert all(c["page_number"] == 1 for c in verified_raw.get("citations", []))
