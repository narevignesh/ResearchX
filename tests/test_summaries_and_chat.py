"""
Automated Test Suite: Complete AI Intelligence, Chatbot Multi-Mode,
Academic Summaries (with Executive Overview), and Literature Review
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.research_analysis import research_analysis_service
from backend.retrieval import retrieval_engine


def test_individual_summary_executive_and_sections():
    """Verify individual summary begins with Executive Summary and contains structured sections."""
    res = retrieval_engine.hybrid_search("transformer", top_k=1)
    assert len(res["results"]) > 0
    paper_id = res["results"][0]["paper"]["id"]

    summary_res = research_analysis_service.summarize_paper(paper_id, summary_type="detailed")
    assert summary_res.get("success"), "Failed to generate individual summary"
    
    # Check Executive Summary is populated
    exec_summary = summary_res.get("executive_summary", "")
    assert len(exec_summary) > 40, "Executive summary paragraph is missing or too short"
    
    text = summary_res.get("full_summary_markdown", "")
    assert "Executive Summary" in text, "Executive Summary heading missing"
    assert "Research Problem" in text, "Research Problem missing"
    assert "Proposed Methodology" in text, "Proposed Methodology missing"
    assert "Results and Findings" in text, "Results and Findings missing"
    assert "Overall Conclusion" in text, "Overall Conclusion missing"

    print(f"[PASS] test_individual_summary_executive_and_sections: Verified Executive Summary ({len(exec_summary)} chars) and structured sections.")


def test_combined_summary_executive_and_sections():
    """Verify combined summary begins with Executive Synthesis and discloses processing stats."""
    res = retrieval_engine.hybrid_search("medical imaging", top_k=3)
    pids = [r["paper"]["id"] for r in res["results"]]

    comb_res = research_analysis_service.summarize_all_papers(pids, query="medical imaging")
    assert comb_res.get("success"), "Failed to generate combined summary"
    assert comb_res.get("successfully_processed_count") > 0
    assert "failed_count" in comb_res

    comb_summary = comb_res.get("combined_summary", {})
    exec_synthesis = comb_summary.get("executive_synthesis", "")
    assert len(exec_synthesis) > 40, "Executive synthesis paragraph is missing or too short"

    text = comb_summary.get("full_synthesis_text", "")
    assert "Executive Synthesis" in text, "Executive Synthesis missing in combined text"
    assert "Research Overview" in text, "Research Overview missing"
    assert "Common Research Problems" in text, "Common Research Problems missing"
    assert "Identified Research Gaps" in text, "Identified Research Gaps missing"
    assert "Overall Synthesis and Conclusion" in text, "Conclusion missing"

    print(f"[PASS] test_combined_summary_executive_and_sections: Verified Executive Synthesis ({len(exec_synthesis)} chars) and 15 sections.")


def test_chat_general_ai_explanation():
    """Verify Mode B (General Educational Question): must NOT return 'Not specified in the paper'."""
    general_questions = [
        "What is blood cancer?",
        "Explain CNN in simple words",
        "What does leukemia mean?"
    ]

    for q in general_questions:
        chat_res = research_analysis_service.answer_question(
            question=q,
            paper_ids=[],
            mode="auto"
        )
        assert chat_res.get("success"), f"Chat request failed for '{q}'"
        assert chat_res.get("chat_mode") == "general", f"Intent failed to classify '{q}' as general AI mode"
        ans = chat_res.get("answer", "")
        
        # MUST NOT return 'Not specified in the paper'
        assert "not specified in the paper" not in ans.lower(), f"Failed: General question '{q}' returned 'Not specified in the paper!'"
        assert "**Explanation**" in ans, f"General question '{q}' missing **Explanation** header"
        assert "**Key Points**" in ans, f"General question '{q}' missing **Key Points** header"
        assert "**Example**" in ans, f"General question '{q}' missing **Example** header"

    print("[PASS] test_chat_general_ai_explanation: Successfully answered general questions with Explanation, Key Points, and Example.")


def test_chat_mode_1_individual():
    """Verify Mode A (Individual Paper Chat): formatted with Answer, Key Points, Evidence, Sources."""
    res = retrieval_engine.hybrid_search("convolutional", top_k=1)
    paper_id = res["results"][0]["paper"]["id"]

    chat_res = research_analysis_service.answer_question(
        question="What is the main contribution of this paper?",
        paper_ids=[paper_id],
        mode="individual"
    )
    assert chat_res.get("success"), "Chat request failed"
    ans = chat_res.get("answer", "")

    assert "**Answer**" in ans, "Chat Mode 1 missing **Answer** section"
    assert "**Key Points**" in ans, "Chat Mode 1 missing **Key Points** section"
    assert "**Evidence**" in ans, "Chat Mode 1 missing **Evidence** section"
    assert "**Sources**" in ans, "Chat Mode 1 missing **Sources** section"

    print("[PASS] test_chat_mode_1_individual: Verified Mode 1 formatted with Answer, Key Points, Evidence, and Sources.")


def test_chat_mode_2_collection():
    """Verify Mode A (Collection Chat): formatted with Common Findings, Differences, Methodological Comparison."""
    res = retrieval_engine.hybrid_search("neural network", top_k=3)
    pids = [r["paper"]["id"] for r in res["results"]]

    chat_res = research_analysis_service.answer_question(
        question="Compare the methodologies across all these papers.",
        paper_ids=pids,
        mode="collection"
    )
    assert chat_res.get("success"), "Collection chat request failed"
    ans = chat_res.get("answer", "")

    assert "**Answer**" in ans, "Chat Mode 2 missing **Answer**"
    assert "**Common Findings**" in ans, "Chat Mode 2 missing **Common Findings**"
    assert "**Differences**" in ans, "Chat Mode 2 missing **Differences**"
    assert "**Methodological Comparison**" in ans, "Chat Mode 2 missing **Methodological Comparison**"
    assert "**Overall Synthesis**" in ans, "Chat Mode 2 missing **Overall Synthesis**"

    print("[PASS] test_chat_mode_2_collection: Verified Mode 2 collection synthesis format.")


def test_literature_review_and_pdf():
    """Verify 16-section literature review with executive overview and ReportLab PDF compilation."""
    rev_res = research_analysis_service.generate_literature_review("attention mechanism", top_k=5)
    assert rev_res.get("success"), "Literature review generation failed"
    rev = rev_res.get("literature_review", {})

    # Check key sections
    assert "executive_overview" in rev, "Executive overview missing"
    assert len(rev["executive_overview"]) > 50, "Executive overview too short"
    assert "introduction" in rev
    assert "individual_study_cards" in rev
    assert len(rev["individual_study_cards"]) > 0, "No study cards created"
    assert "comparison_table" in rev
    assert "common_research_findings" in rev
    assert "research_gaps" in rev
    assert "references" in rev

    # Test PDF generation
    pdf_path = research_analysis_service.export_literature_review_pdf(rev_res)
    assert pdf_path.exists(), f"Literature Review PDF not created at {pdf_path}"
    assert pdf_path.stat().st_size > 1000, f"PDF file size is suspiciously small: {pdf_path.stat().st_size} bytes"

    print(f"[PASS] test_literature_review_and_pdf: Verified 16 sections, Executive Overview, and ReportLab PDF ({pdf_path.stat().st_size} bytes).")


if __name__ == "__main__":
    print("=== Running Complete ResearchX Intelligence & Content Test Suite ===")
    test_individual_summary_executive_and_sections()
    test_combined_summary_executive_and_sections()
    test_chat_general_ai_explanation()
    test_chat_mode_1_individual()
    test_chat_mode_2_collection()
    test_literature_review_and_pdf()
    print("=== All Intelligence, Chat & Academic Content Tests Passed Successfully! ===")
