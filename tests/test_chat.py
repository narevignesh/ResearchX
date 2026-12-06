"""
ResearchX Isolated Selected-Paper Chat & Answer Verification Tests (`tests/test_chat.py`).
"""

import pytest

from app.ai_engine import GeminiAPIError, GeminiEngine
from app.rag import DocumentIsolationError, rag_engine


def test_chat_validation_and_strict_mode_enforcement():
    with pytest.raises(ValueError):
        rag_engine.chat(question="   ", mode="individual", paper_ids=["2507.00070v1"])

    with pytest.raises(ValueError):
        rag_engine.chat(question="What dataset?", mode="individual", paper_ids=[])

    # Multi-paper mode removed: must reject both 'collection' and passing >1 ID to 'individual'
    with pytest.raises(ValueError):
        rag_engine.chat(question="Compare papers", mode="collection", paper_ids=["2507.00070v1", "2512.18500v1"])

    with pytest.raises(ValueError):
        rag_engine.chat(question="Method?", mode="individual", paper_ids=["2507.00070v1", "2512.18500v1"])


def test_invalid_and_missing_api_key_errors():
    bad_engine = GeminiEngine(api_key="INVALID_KEY_TEST_12345", model_name="gemini-3.5-flash-lite", max_retries=1)
    with pytest.raises(GeminiAPIError) as exc_info:
        bad_engine.generate_text("Say hello")
    assert exc_info.value.code in {"INVALID_API_KEY", "GEMINI_API_ERROR", "GEMINI_CONNECTION_ERROR"}
    assert "INVALID_KEY_TEST_12345" not in exc_info.value.message

    empty_engine = GeminiEngine(api_key="", model_name="gemini-3.5-flash-lite")
    with pytest.raises(GeminiAPIError) as exc_info_2:
        empty_engine.generate_text("Say hello")
    assert exc_info_2.value.code == "MISSING_API_KEY"


def test_live_selected_paper_and_general_chat_with_verification():
    # 1. Explicit General AI Assistant mode (no fabricated paper citations)
    gen_res = rag_engine.chat(
        question="What is acute myeloid leukemia in simple terms?",
        mode="general",
    )
    assert gen_res["mode"] == "general"
    assert len(gen_res["answer"]) > 20
    assert gen_res["sources"] == []

    # 2. Isolated Selected-Paper Chat on Paper A (Sambana et al., YOLOv7/YOLOv8)
    pid_a = "2507.00070v1"
    ind_res = rag_engine.chat(
        question="What is the main method used in this paper?",
        mode="individual",
        paper_ids=[pid_a],
    )
    assert ind_res["mode"] == "individual"
    assert ind_res["paper_id"] == pid_a
    assert len(ind_res["sources"]) > 0
    assert all(s["paper_id"] == pid_a for s in ind_res["sources"])
    # Must NOT leak PlantDiseaseNet-RT50 (from Paper B: 2512.18500v1)
    assert "plantdiseasenet-rt50" not in ind_res["answer"].lower()
    assert ind_res["verification"]["verified_paper_id"] == pid_a

    # 3. Unsupported detail query on Selected Paper must admit absence rather than guess
    unk_res = rag_engine.chat(
        question="What exact GPU model and electricity wattage in kWh did the authors report?",
        mode="individual",
        paper_ids=[pid_a],
    )
    assert len(unk_res["answer"]) > 10
    assert any(
        w in unk_res["answer"].lower()
        for w in ["not", "no ", "does not", "doesn't", "mention", "report", "specify", "provide", "abstract", "unavailable", "insufficient"]
    )
    assert all(s["paper_id"] == pid_a for s in unk_res["sources"])


def test_chat_verification_catches_ungrounded_numbers_and_bad_citations():
    chunks = [
        {"paper_id": "2507.00070v1", "page_number": 1, "section_name": "Results", "text": "YOLO model reached 91.05% mAP on leaf diseases."}
    ]
    draft = {
        "answer": "The model achieved 99.99% accuracy and 91.05% mAP, also see 2512.18500v1.",
        "key_points": ["99.99% accuracy claimed"],
        "evidence": [{"quote": "91.05% mAP", "page_number": 42, "section_name": "Unknown"}],
    }
    verified, meta = rag_engine._verify_and_correct_chat_answer(
        question="What result?",
        cid="2507.00070v1",
        doc_hash="doc_h1",
        meta={"title": "Plant Paper", "abstract": "YOLO reached 91.05% mAP."},
        chunks=chunks,
        evidence_text="[Chunk 1 | Page 1 | Section: Results]\nYOLO model reached 91.05% mAP on leaf diseases.",
        draft=draft,
    )
    assert meta["regenerated"] is True
    assert "99.99%" not in verified["answer"]
    assert "2512.18500" not in verified["answer"]
    assert all(ev["page_number"] == 1 for ev in verified.get("evidence", []))


def test_chat_aborts_on_cross_paper_contamination():
    pid = "2507.00070v1"
    store = rag_engine.store.ensure_paper_indexed(pid)
    orig_pid = store["chunks"][0]["paper_id"]
    try:
        store["chunks"][0]["paper_id"] = "WRONG_PAPER_CONFLICT"
        with pytest.raises(DocumentIsolationError):
            rag_engine.chat(
                question="What method is used?",
                mode="individual",
                paper_ids=[pid],
            )
    finally:
        store["chunks"][0]["paper_id"] = orig_pid
