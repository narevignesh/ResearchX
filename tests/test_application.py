"""
ResearchX Full-Stack Workflow, Verification & UI Removal Tests (`tests/test_application.py`).

Tests:
- Only 4 page routes active; /evaluation, /api/evaluation*, and /api/summary/combined removed (404)
- Combined Summary & multi-paper chat completely removed from backend & frontend
- Workflow A (Topic Search with 5, 10, 20 counts)
- Workflow B (Upload PDF -> uploaded paper first + 5/10/20 similar papers -> summary -> isolated chat -> literature review)
- Individual Summary dynamic sequential numbering (no gaps), empty-section suppression & citation checks
- Systematic Literature Review exact selected paper inclusion, comparison table, dynamic numbering, PDF & Markdown parity
- Standalone CLI PDF evaluation export
"""

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app import config
from app.analysis import AnalysisService, analysis_service
from app.evaluation import evaluation_service
from app.main import app
from app.pdf_processor import uploaded_paper_registry

client = TestClient(app)


def test_pages_static_assets_and_removed_features():
    banned_ui_terms = [
        "gemini", "sentence-transformer", "faiss", "bm25", "fts5",
        "kaggle", "sqlite", "all-minilm", "287,421", "vector store",
    ]
    for route in ["/", "/search", "/summary", "/literature"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Page {route} failed"
        assert "ResearchX" in resp.text
        assert 'href="/evaluation"' not in resp.text
        assert "Combined Summary" not in resp.text
        assert "tabCombinedBtn" not in resp.text
        low = resp.text.lower()
        for term in banned_ui_terms:
            assert term not in low, f"Technical detail '{term}' leaked onto UI route {route}"

    home_html = client.get("/").text
    assert "Suggested Research Topics" not in home_html
    assert "AI-Powered Research Assistant" in home_html

    # Removed UI & API routes must return 404
    assert client.get("/evaluation").status_code == 404
    assert client.get("/api/evaluation").status_code == 404
    assert client.post("/api/evaluation/run").status_code == 404
    assert client.post("/api/summary/combined", json={"paper_ids": ["2507.00070v1"]}).status_code == 404
    assert not hasattr(AnalysisService, "summarize_all_papers")

    css = client.get("/static/css/style.css")
    js = client.get("/static/js/app.js")
    assert css.status_code == 200 and "--rx-blue" in css.text
    assert js.status_code == 200 and "initSummaryPage" in js.text
    assert "initEvaluationPage" not in js.text
    assert "loadCombinedSummary" not in js.text
    js_low = js.text.lower()
    for term in banned_ui_terms:
        assert term not in js_low, f"Technical detail '{term}' leaked into app.js"


def test_topic_workflow_counts_5_10_20():
    health = client.get("/api/health").json()
    assert health["success"] is True
    assert health["data"]["dataset"]["unique_papers"] == 287421

    bad = client.post("/api/search", json={"query": "   ", "top_k": 5})
    assert bad.status_code == 400 and bad.json()["success"] is False

    # Default (5), 10, and 20 retrieval counts
    default_res = client.post("/api/search", json={"query": "plant disease detection"}).json()
    assert default_res["success"] is True and len(default_res["data"]["results"]) == 5

    for k in (5, 10, 20):
        res = client.post("/api/search", json={"query": "deep learning image classification", "top_k": k}).json()
        assert res["success"] is True
        assert len(res["data"]["results"]) == k

    # Cached/downloaded paper PDF stream + 404 on invalid ID
    pdf_view = client.get("/api/pdf/1604.03169v2")
    assert pdf_view.status_code == 200 and pdf_view.content.startswith(b"%PDF-")
    assert client.get("/api/pdf/not_a_real_id").status_code == 404


def test_upload_workflow_end_to_end(tmp_path):
    bad_ext = client.post("/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400 and bad_ext.json()["success"] is False

    sample_pdf = tmp_path / "upload_test_paper.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Deep Learning for Automated Blood Cell Leukemia Detection\n\nAlice Smith, Bob Jones\n\nAbstract\nWe propose HemaNet, a convolutional attention network for acute lymphoblastic leukemia classification from bone marrow smears.\n\nMethodology\nHemaNet uses stain normalization and multi-scale convolutions.", fontsize=11)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Experiments and Results\nEvaluated on 3,256 blood smear images (80/20 split), HemaNet achieves 94.2% accuracy and 0.93 F1-score.\n\nLimitations\nSingle-center dataset evaluation.", fontsize=11)
    doc.save(str(sample_pdf))
    doc.close()

    created_files = []
    created_ids = []
    try:
        # Test 5 (default), 10, and 20 similar-paper retrieval options
        last_up = None
        last_related = []
        for sim_k in (5, 10, 20):
            with open(sample_pdf, "rb") as f:
                up = client.post(
                    "/api/upload",
                    files={"file": ("upload_test_paper.pdf", f, "application/pdf")},
                    data={"find_related": "true", "top_k": str(sim_k)},
                )
            assert up.status_code == 200
            payload = up.json()
            assert payload["success"] is True
            up_paper = payload["data"]["uploaded_paper"]
            assert up_paper["id"].startswith("upload_")
            assert up_paper["is_uploaded"] is True
            assert "/search?mode=upload" in payload["data"]["redirect_url"]
            if up_paper.get("file_path"):
                created_files.append(Path(up_paper["file_path"]))
            created_ids.append(up_paper["id"])
            last_up = up_paper
            last_related = payload["data"]["related_search"]["results"]
            assert len(last_related) <= sim_k and len(last_related) > 0

        # Individual summary for uploaded PDF
        up_sum = client.post("/api/summary/individual", json={"paper_id": last_up["id"]}).json()
        assert up_sum["success"] is True
        assert up_sum["data"]["paper_metadata"]["is_uploaded"] is True
        assert "Original Uploaded PDF" in up_sum["data"]["paper_metadata"]["source_type"]

        # Selected-paper chat isolated to the uploaded PDF
        up_chat = client.post(
            "/api/chat",
            json={"question": "What accuracy did HemaNet achieve in this uploaded document?", "mode": "individual", "paper_ids": [last_up["id"]]},
        ).json()
        assert up_chat["success"] is True
        assert up_chat["data"]["paper_id"] == last_up["id"]
        assert all(s["paper_id"] == last_up["id"] for s in up_chat["data"]["sources"])

        # Literature review including uploaded PDF + 1 retrieved similar dataset paper
        rel_pid = last_related[0]["clean_id"]
        lit_up = client.post(
            "/api/literature-review",
            json={"query": last_up["title"], "paper_ids": [last_up["id"], rel_pid], "top_k": 2},
        ).json()
        assert lit_up["success"] is True
        assert lit_up["data"]["papers_reviewed_count"] == 2
        assert set(lit_up["data"]["selected_paper_ids"]) == {last_up["id"], rel_pid}
        ref_sec = next(s for s in lit_up["data"]["sections"] if s["key"] == "references")
        assert any(r["is_uploaded"] and r["paper_id"] == last_up["id"] for r in ref_sec["content"])
    finally:
        for p in created_files:
            if p.exists() and p != sample_pdf:
                p.unlink(missing_ok=True)
        for uid in set(created_ids):
            uploaded_paper_registry.remove_paper(uid)


def test_summaries_literature_review_and_cli_evaluation_pdf(tmp_path):
    # 1. Individual summary: dynamic sequential numbering + empty section suppression + verification
    indiv = client.post("/api/summary/individual", json={"paper_id": "2507.00070v1"}).json()
    assert indiv["success"] is True
    data = indiv["data"]
    assert len(data["executive_summary"]) > 50
    secs = data["sections"]
    assert isinstance(secs, list) and len(secs) >= 5
    for idx, sec in enumerate(secs, 1):
        assert sec["number"] == idx
        assert sec["title"].startswith(f"{idx}. "), f"Expected sequential prefix {idx}., got {sec['title']}"
        assert sec["content"]
        assert "not specified in the paper" not in str(sec["content"]).lower()

    rendered_keys = {s["key"] for s in secs}
    for hidden_key in data.get("unavailable_sections", []):
        assert hidden_key not in rendered_keys
    for cit in data.get("citations", []):
        assert cit.get("claim")
        assert int(cit.get("page_number", 0)) >= 1
        assert cit.get("section_name")
    assert data["verification"]["verified_paper_id"] == "2507.00070v1"

    # 2. Selected-paper Chat & General AI Chat via API
    chat_ind = client.post(
        "/api/chat",
        json={"question": "What model does this paper propose?", "mode": "individual", "paper_ids": ["2507.00070v1"]},
    ).json()
    assert chat_ind["success"] is True and chat_ind["data"]["paper_id"] == "2507.00070v1"

    chat_gen = client.post(
        "/api/chat",
        json={"question": "What is transfer learning?", "mode": "general", "paper_ids": []},
    ).json()
    assert chat_gen["success"] is True and len(chat_gen["data"]["answer"]) > 20

    # 3. Literature review: exact selected IDs, dynamic numbering, comparison table, PDF & MD parity
    selected = ["2507.00070v1", "2512.18500v1"]
    lit = client.post(
        "/api/literature-review",
        json={"query": "plant disease detection", "paper_ids": selected, "top_k": 2},
    ).json()
    assert lit["success"] is True
    lit_data = lit["data"]
    assert lit_data["papers_reviewed_count"] == 2
    assert lit_data["selected_paper_ids"] == selected
    assert len(lit_data["comparison_table"]) == 2
    for row in lit_data["comparison_table"]:
        assert row["paper_id"] in selected
        assert "Not reported" not in str(row.values())

    lit_secs = lit_data["sections"]
    for idx, sec in enumerate(lit_secs, 1):
        assert sec["number"] == idx
        assert sec["title"].startswith(f"{idx}. ")
        assert sec["content"]
    lit_rendered = {s["key"] for s in lit_secs}
    for hidden in lit_data.get("unavailable_sections", []):
        assert hidden not in lit_rendered

    pdf_resp = client.get("/api/literature-review/pdf?query=plant+disease+detection&paper_ids=2507.00070v1,2512.18500v1&top_k=2")
    assert pdf_resp.status_code == 200 and pdf_resp.content.startswith(b"%PDF-")

    md_resp = client.get("/api/literature-review/markdown?query=plant+disease+detection&paper_ids=2507.00070v1,2512.18500v1&top_k=2")
    assert md_resp.status_code == 200
    assert "## Executive Summary" in md_resp.text
    for sec in lit_secs:
        assert f"## {sec['title']}" in md_resp.text

    # 4. Standalone CLI PDF evaluation export
    report = evaluation_service.run_full_evaluation(run_llm=False, run_pytest=False, max_queries=3)
    assert report["A_dataset_quality"]["unique_papers"] == 287421
    assert report["C_summary_quality"]["status"] == "Not Evaluated"
    eval_pdf = evaluation_service.export_evaluation_pdf(report, output_path=tmp_path / "eval_report.pdf")
    assert eval_pdf.exists() and eval_pdf.read_bytes().startswith(b"%PDF-")
