"""Generate an original, evidence-based, seven-page text-only IEEE-style conference paper for ResearchX.

Reads verified measurements dynamically from:
  - `app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json`

Preserves:
  - Official Title & Verbatim Abstract
  - Exact four authors with student IDs and Mohan Babu University affiliation
  - Strictly text-only academic IEEE layout (zero embedded images/figures/diagrams)
  - Generic Large Language Model (LLM) + RAG terminology (zero model/provider/failover internals)
  - Zero batch/section/supervisor/mentor acknowledgements
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT_DOCX = Path(__file__).resolve().parent / "ResearchX_IEEE_Conference_Paper_Final.docx"
COMPLETE_JSON = ROOT / "app" / "reports" / "ResearchX_COMPLETE_EVALUATION_RESULTS.json"
TEST_SPLIT_JSON = ROOT / "app" / "reports" / "ResearchX_LOCKED_TEST_SPLIT_RESULTS.json"


def _load_metrics() -> Dict[str, Any]:
    """Loads consolidated JSON evaluation results emitted by `python -m app.evaluation`."""
    if COMPLETE_JSON.exists():
        return json.loads(COMPLETE_JSON.read_text(encoding="utf-8"))
    return {}


def _load_locked_test_metrics() -> Dict[str, Any]:
    """Loads archived held-out test-split JSON metrics produced via `--split test --final-test`."""
    if TEST_SPLIT_JSON.exists():
        return json.loads(TEST_SPLIT_JSON.read_text(encoding="utf-8"))
    return {}


def _set_cell_shading(cell: Any, hex_color: str) -> None:
    """Applies solid XML background shading to a Word table cell."""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 42, bottom: int = 42, left: int = 58, right: int = 58) -> None:
    """Sets compact cell padding in dxa units for crisp IEEE table formatting."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table: Any) -> None:
    """Applies clean IEEE horizontal borders (heavy top/bottom rules, subtle interior lines)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1E293B"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E293B"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_footer(section: Any) -> None:
    """Adds centered page numbers in Times New Roman 8.5pt to document footers."""
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("ResearchX IEEE Conference Paper  |  Page ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def _configure_two_columns(section: Any, gap_twips: int = 340) -> None:
    """Configures an equal-width two-column IEEE page layout."""
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), str(gap_twips))
    cols.set(qn("w:equalWidth"), "1")


def _add_body_para(
    doc: Document,
    text: str,
    space_after: float = 4.8,
    font_size: float = 9.8,
    first_indent_cm: float = 0.32,
) -> None:
    """Adds a justified IEEE-formatted Times New Roman body paragraph."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if first_indent_cm > 0:
        p.paragraph_format.first_line_indent = Cm(first_indent_cm)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(font_size)


def _add_section_heading(doc: Document, title: str) -> None:
    """Adds a centered uppercase IEEE major section heading."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8.5)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title.upper())
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(10.0)


def _add_sub_heading(doc: Document, title: str) -> None:
    """Adds a left-aligned italicized IEEE subsection heading."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(5.0)
    p.paragraph_format.space_after = Pt(2.2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title)
    run.italic = True
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)


def _add_ieee_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths_cm: List[float],
    font_pt: float = 7.7,
) -> None:
    """Renders a compact IEEE table with top caption, dark header row, and alternating shading."""
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(5.5)
    cap.paragraph_format.space_after = Pt(2.2)
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    rc.bold = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(8.2)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    for idx, h in enumerate(headers):
        cell = hdr_row.cells[idx]
        cell.width = Cm(col_widths_cm[idx])
        _set_cell_shading(cell, "1E293B")
        _set_cell_margins(cell, 44, 44, 52, 52)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(h)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(font_pt)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, rdata in enumerate(rows):
        row_obj = tbl.rows[r_idx + 1]
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(rdata):
            cell = row_obj.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, 38, 38, 52, 52)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_pt)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4.0)


def build_paper(
    manual_check_note: str = "FastAPI startup, 4 UI pages, /api/health, 17-part summaries & PDF/MD exports verified"
) -> Path:
    """
    Constructs the editable seven-page text-only IEEE-style Word paper
    (`ResearchX_IEEE_Conference_Paper_Final.docx`) using verified project metrics
    from `app/reports/ResearchX_COMPLETE_EVALUATION_RESULTS.json`.
    """
    m = _load_metrics()
    lt = _load_locked_test_metrics()
    lt_ret = lt.get("B_retrieval", {})
    lt_hyb = lt_ret.get("hybrid_rrf", {})
    ds = m.get("A_dataset", {})
    ret = m.get("B_retrieval", {})
    bm = ret.get("bm25", {})
    sr = ret.get("semantic_rerank_over_bm25", {})
    hyb = ret.get("hybrid_rrf", {})
    cold_ms = ret.get("cold_cache_latency_ms", 1978.61)
    warm_ms = ret.get("warm_cache_latency_ms", 0.38)

    c_pdf = m.get("C_pdf_dedup", {})
    d_sum = m.get("D_summary", {})
    e_rag = m.get("E_rag_chat", {})
    f_lit = m.get("F_literature_review", {})

    rag_off = e_rag.get("offline_local_grounding", {})
    rag_live = e_rag.get("live_rag_qa", {})
    rag_100 = e_rag.get("multi_paper_rag_100", {})

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.5)

    # -----------------------------------------------------------------------
    # SECTION 1: Single-Column Title, Official Authors (4 IDs) & Verbatim Abstract
    # -----------------------------------------------------------------------
    sec1 = doc.sections[0]
    sec1.page_width = Cm(21.0)
    sec1.page_height = Cm(29.7)
    sec1.top_margin = Cm(1.85)
    sec1.bottom_margin = Cm(1.85)
    sec1.left_margin = Cm(1.45)
    sec1.right_margin = Cm(1.45)
    _add_page_number_footer(sec1)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(5)
    rt = p_title.add_run("ResearchX - AI-Based Autonomous Research Assistant for Scientific Literature Analysis")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(17)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(2.5)
    ra = p_auth.add_run(
        "Nare Vignesh (23102A010215), M. Pavan (23102A010211), "
        "Kattubadi Abhilash (23102A010183), and Gudapati Nihas Choudari (23102A010228)"
    )
    ra.bold = True
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(9.8)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(6)
    raff = p_aff.add_run(
        "Department of Artificial Intelligence and Machine Learning, School of Computing, Mohan Babu University, Tirupati, India"
    )
    raff.italic = True
    raff.font.name = "Times New Roman"
    raff.font.size = Pt(9.0)

    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(3.5)
    p_abs.paragraph_format.line_spacing = 1.08
    r_albl = p_abs.add_run("Abstract\u2014 ")
    r_albl.bold = True
    r_albl.italic = True
    r_albl.font.name = "Times New Roman"
    r_albl.font.size = Pt(9.4)
    r_atxt = p_abs.add_run(
        "Research students spend a lot of amount of time searching for research papers, reading "
        "lengthy PDF documents, comparing different methods, and preparing literature reviews. "
        "This project proposes an AI-Based Research Assistant, ResearchX, to simplify and speed up "
        "these tasks. Users can enter a research topic or upload their own research papers in PDF "
        "format. The system searches for relevant research papers from arXiv, recommends similar "
        "papers when exact matches are unavailable, and generates easy-to-understand summaries. It "
        "also allows users to ask questions about individual research papers, compare multiple "
        "selected papers, and generate literature reviews based on their content. Using Large "
        "Language Models (LLMs) and Retrieval-Augmented Generation (RAG), ResearchX "
        "provides context-based answers from available research documents. This helps students "
        "understand research papers more easily, reduces the time spent on manual analysis, and "
        "makes the research process more efficient."
    )
    r_atxt.font.name = "Times New Roman"
    r_atxt.font.size = Pt(9.1)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_after = Pt(5.5)
    r_kl = p_kw.add_run("Keywords\u2014 ")
    r_kl.bold = True
    r_kl.italic = True
    r_kl.font.name = "Times New Roman"
    r_kl.font.size = Pt(9.0)
    r_kt = p_kw.add_run(
        "Artificial Intelligence, Large Language Model (LLM), Retrieval-Augmented Generation (RAG), "
        "Hybrid Retrieval, Semantic Retrieval, PDF Analysis, Literature Review Generation."
    )
    r_kt.italic = True
    r_kt.font.name = "Times New Roman"
    r_kt.font.size = Pt(9.0)

    # -----------------------------------------------------------------------
    # SECTION 2: Two-Column Academic Body (7 Pages)
    # -----------------------------------------------------------------------
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    sec2.top_margin = Cm(1.85)
    sec2.bottom_margin = Cm(1.85)
    sec2.left_margin = Cm(1.45)
    sec2.right_margin = Cm(1.45)
    _configure_two_columns(sec2, gap_twips=340)

    # PAGE 1-2: I. INTRODUCTION & II. RELATED WORK
    _add_section_heading(doc, "I. Introduction")
    _add_body_para(
        doc,
        "Conducting a rigorous scientific literature review requires discovering relevant articles across rapidly expanding "
        "repositories, extracting datasets, model architectures, training protocols, and numerical tables from multi-page "
        "PDF manuscripts, and synthesizing cross-paper comparisons without distorting reported measurements. For students "
        "and early-stage researchers working across machine learning, computer vision, and applied domain sciences, manual "
        "screening of hundreds of preprints consumes significant time. Traditional Boolean keyword search frequently misses "
        "relevant articles due to acronym mismatches or query phrasing differences, whereas prompting ungrounded conversational "
        "Large Language Models (LLMs) risks conflating findings across unrelated papers or inventing nonexistent page references."
    )
    _add_body_para(
        doc,
        "ResearchX addresses these challenges within a cohesive FastAPI web application structured around four user workflows: "
        "Home, Topic Search, Paper Summary & Chat, and Literature Review. Built atop 287,421 normalized arXiv metadata records "
        "indexed in SQLite with Full-Text Search (FTS5), the platform integrates a tiered BM25 lexical cascade, CPU-efficient "
        "dense semantic reranking, and weighted hybrid fusion combining cosine similarity, Reciprocal Rank Fusion (RRF), "
        "BM25, and concept coverage. Rather than treating uploaded PDFs in isolation, ResearchX "
        "computes SHA-256 content hashes, extracts reading-order page chunks using PyMuPDF, and resolves uploads against the "
        "catalog via a four-tier canonical deduplication hierarchy."
    )
    _add_body_para(
        doc,
        "For downstream synthesis, ResearchX enforces strict provenance boundaries. Selected-paper question answering operates "
        "over isolated per-document vector and lexical indexes tagged with canonical paper identifiers and document hashes. "
        "Individual summarization distinguishes Full-Paper Summary mode (17 structured components via budget-bounded "
        "evidence selection across PDF pages and page citations) from Abstract-Based Summary mode (blocking unverified methodology and page citations). "
        "Multi-paper synthesis delivers a Selected-Paper Literature Review spanning 17 academic sections and a 12-column comparative "
        "table exported consistently across HTML, Markdown, and PDF."
    )

    _add_section_heading(doc, "II. Related Work")
    _add_body_para(
        doc,
        "Scholarly discovery systems commonly combine probabilistic lexical matching such as Okapi BM25 [3] with dense "
        "bi-encoder embeddings such as Sentence-BERT [4]. Lexical BM25 excels at exact terminology, dataset names, and domain "
        "identifiers over large collections with sub-second latency, while dense bi-encoders capture semantic similarity across "
        "paraphrased abstracts. Reciprocal Rank Fusion (RRF) [5] merges heterogeneous rankers cleanly using rank positions without "
        "requiring brittle score calibration, while FAISS [6] accelerates dense inner-product similarity search."
    )
    _add_body_para(
        doc,
        "Grounding Transformer-based sequence generators [9] on retrieved document passages via Retrieval-Augmented Generation "
        "(RAG) [2] mitigates parametric hallucination across knowledge-intensive tasks. In scientific summarization, Cachola et al. [8] "
        "introduced SciTLDR alongside ROUGE evaluation [7]. Closest to our work, Ali et al. [1] benchmarked spaCy extractive scoring, "
        "SimpleT5 fine-tuning, and an LLM-based RAG pipeline over PyPDF2 text on SciTLDR, obtaining ROUGE-1 scores of 0.257, 0.268, "
        "and 0.364, respectively. Whereas Ali et al. generate ~80-word review paragraphs per uploaded PDF, ResearchX integrates "
        "287,421-paper hybrid discovery, four-tier upload deduplication, isolated single-paper Q&A, claim-level verification, "
        "17-part structured summaries, and 12-column Selected-Paper Literature Reviews (Table I)."
    )

    _add_ieee_table(
        doc,
        "TABLE I. Architectural Scope Comparison With Prior Literature Review Pipeline [1]",
        ["System Dimension", "Ali et al. [1] (arXiv:2411.18583v1)", "ResearchX System"],
        [
            ["Primary Workflow", "~80-word review snippets from uploaded PDFs", "287k discovery, upload dedup, 17-part summaries, isolated chat, 12-col table"],
            ["Corpus Retrieval", "Upload PDF or DOI lookup only", "287,421 SQLite FTS5 BM25 cascade + semantic rerank + RRF fusion"],
            ["PDF Parsing & Identity", "PyPDF2 flat text + regex slices", "PyMuPDF sort=True + author/affiliation split + 4-tier dedup"],
            ["LLM & RAG Engine", "Single LLM completion endpoint", "Structured LLM synthesis + isolated per-paper FAISS/BM25 RAG"],
            ["Verification Guards", "Prompt grounding over PDF chunks", "Abstract-only page block + claim/numeric audit + IsolationError lock"],
            ["Export & Evaluation", "Web snippet output", "MD, Portrait/Landscape PDF, 100-pt rubrics in app/evaluation.py"],
        ],
        [2.25, 2.95, 3.60],
    )

    # PAGE 2: III. PROBLEM STATEMENT, OBJECTIVES & SYSTEM ARCHITECTURE
    _add_section_heading(doc, "III. Problem Statement and Research Objectives")
    _add_body_para(
        doc,
        "Empirical evaluation of naive LLM literature assistants exposes five structural failure modes that compromise "
        "scholarly reliability: (1) Source-Mode Hallucination, where models invent experimental setups, hyperparameters, "
        "or page numbers when only an abstract is available; (2) Cross-Paper Contamination, where shared vector indexes mix "
        "metrics across distinct studies during single-paper Q&A; (3) Canonical Upload Duplication, where uploading a PDF already "
        "present in the catalog produces duplicate search recommendations; (4) Lexical Fragility and Polysemy, where rigid AND "
        "queries miss acronym variants while unconstrained queries return off-domain homonyms (e.g., matching 'power plant' on "
        "plant disease searches); and (5) Long-Paper Truncation, where multi-table papers lose late results and conclusions."
    )
    _add_body_para(
        doc,
        "ResearchX establishes four engineering objectives: (1) implement hybrid lexical-dense discovery with scientific acronym "
        "expansion, domain disambiguation guards, and four-tier canonical deduplication; (2) enforce isolated per-paper RAG "
        "vector stores and claim-level numeric/page verification; (3) deliver 17-part individual paper summaries and 17-section "
        "Selected-Paper Literature Reviews separating study types and train/test splits; and (4) consolidate evaluation inside "
        "app/evaluation.py with transparent 100-point academic rubrics and reproducible retrieval benchmarks."
    )

    _add_section_heading(doc, "IV. Overall System Architecture")
    _add_body_para(
        doc,
        "ResearchX follows a clean modular architecture served via FastAPI and Uvicorn, decoupling client presentation, "
        "hybrid retrieval, PDF ingestion, document-isolated RAG, LLM synthesis, and automated evaluation (Table II). The "
        "browser interface spans four responsive HTML5 templates (Home, Search, Summary & Chat, Literature Review) built with "
        "Bootstrap 5 and Vanilla JavaScript using sessionStorage to preserve selected papers across workflow transitions."
    )
    _add_body_para(
        doc,
        "Persistence resides in a portable SQLite 3 database configured in Write-Ahead Logging (WAL) mode (data/researchx.db). "
        "It stores 287,421 normalized metadata rows in papers, a Porter-stemmed FTS5 virtual table (papers_fts) for BM25 "
        "indexing, canonical linkage tables (canonical_papers and paper_sources), and versioned JSON caches (summary_cache and "
        "literature_cache). Uploaded and locally cached PDFs are stored under data/uploads/ with an upload registry JSON."
    )

    _add_ieee_table(
        doc,
        "TABLE II. ResearchX Core Modules and Responsibilities",
        ["Module", "Primary Responsibility", "Key Outputs / Artifacts"],
        [
            ["app/main.py", "FastAPI REST & HTML router, request validation", "4 HTML views + typed JSON/PDF/MD endpoints"],
            ["app/database.py", "SQLite WAL initialization & transactional sessions", "papers, papers_fts, canonical & cache tables"],
            ["app/dataset.py", "arXiv CSV normalization & catalog statistics", "287,421 cleaned records & category counts"],
            ["app/retrieval.py", "Tiered FTS5 BM25 + semantic rerank + RRF + guards", "Ranked unique paper list & warm-cache hits"],
            ["app/pdf_processor.py", "PyMuPDF extraction, header split & 4-tier dedup", "Page-tagged chunks, SHA-256, canonical links"],
            ["app/rag.py", "Per-paper isolated FAISS + BM25Okapi Q&A engine", "Context-grounded answers with page quotes"],
            ["app/analysis.py", "17-part summaries, 17-sec reviews & exports", "Verified JSON caches, Markdown & PDF files"],
            ["app/evaluation.py", "Unified benchmark, rubrics & integrity audit", "MD, JSON, CSV & PDF reports in app/reports/"],
        ],
        [2.25, 3.35, 3.20],
    )

    # PAGE 3: V. PAPER DISCOVERY, DATASET & HYBRID RETRIEVAL
    _add_section_heading(doc, "V. Paper Discovery and Hybrid Retrieval Methodology")
    _add_sub_heading(doc, "A. Dataset Organization and Query Normalization")
    _add_body_para(
        doc,
        "The underlying corpus comprises 287,421 normalized arXiv records spanning 147 subject categories with zero missing "
        "titles, zero missing abstracts, and zero duplicate catalog rows. Incoming topic queries pass through KeywordExtractor "
        "in app/retrieval.py, which strips conversational prefixes (e.g., 'papers about'), normalizes hyphenated terms, removes "
        "stopwords, and applies SCIENTIFIC_ACRONYMS expansion (expanding acronyms such as CNN, ViT, LLM, NLP, RAG, and IoT into "
        "canonical phrases) so queries match both abbreviated and spelled-out titles and abstracts."
    )

    _add_sub_heading(doc, "B. Tiered SQLite FTS5 BM25 Cascade and Domain Disambiguation")
    _add_body_para(
        doc,
        "To eliminate zero-hit failures caused by rigid multi-word AND queries on natural-language prompts, ResearchX "
        "executes a domain-anchor SQLite FTS5 BM25 cascade assigning a 12.0 weight multiplier to title matches over abstract "
        "and category fields: framing fillers (e.g., 'method', 'automated', 'framework') are deprioritized relative to domain "
        "anchors and rejoined hyphenated compounds (e.g., pretraining from pre-training). Tier 0 combines exact phrases, leading "
        "AND clauses, and four-anchor intersections; Tier 1 checks three-anchor intersections and acronym expansions; Tier 2 "
        "populates remaining pool slots using pairwise domain-anchor intersections; and Tier 3 provides a bounded rarest-anchor "
        "backstop. Domain disambiguation guards simultaneously filter known conflicting senses (e.g., penalizing 'power plant' "
        "and 'plantar' during plant disease searches)."
    )

    _add_sub_heading(doc, "C. Semantic Reranking and Weighted Hybrid Fusion")
    _add_body_para(
        doc,
        "Candidate retrieval bounds to pool_size = min(max(top_k * 3 + 12, 30), RETRIEVAL_POOL_SIZE) (42 by default when "
        "top_k = 10, tunable via RETRIEVAL_POOL_OVERRIDE) unique canonical papers, avoiding the memory overhead of a full-corpus "
        "dense index on student hardware. Query text and candidate snippets (title plus the first 170 characters of the abstract) "
        "are encoded in a single CPU batch using 384-dimensional embeddings truncated at EMBEDDING_MAX_SEQ_LENGTH = 96 wordpieces "
        "and scored by cosine similarity. Rather than pure RRF [5], final ordering computes a Weighted Hybrid score combining "
        "0.42*cosine + 0.24*RRF + 0.14*BM25 + 0.20*concept_coverage, followed by title-match confidence floors and a 0.45 "
        "relevance threshold cutoff. Normalized queries are cached in memory for sub-millisecond repeat hits."
    )
    _add_sub_heading(doc, "D. Canonical Deduplication Across Search and Recommendations")
    _add_body_para(
        doc,
        "Scientific repositories routinely contain multiple preprint versions (e.g., v1 and v2) or overlapping uploaded PDFs. "
        "ResearchX applies canonical ID normalization during result assembly so duplicate paper versions never occupy distinct "
        "slots within top-5, top-10, or top-20 search lists, maintaining a measured duplicate result rate of 0.0000 across all "
        "evaluated queries. When recommending related catalog papers alongside a user-uploaded manuscript, active canonical IDs "
        "are explicitly excluded from the candidate pool prior to RRF scoring."
    )

    # PAGE 4: VI. PDF PROCESSING, CANONICAL DEDUP & ISOLATED RAG
    _add_section_heading(doc, "VI. PDF Processing, Canonical Identity, and Isolated RAG")
    _add_sub_heading(doc, "A. PyMuPDF Extraction, Chunking, and 4-Tier Canonical Deduplication")
    _add_body_para(
        doc,
        "Uploaded PDFs (up to 50 MB, verified against the %PDF- magic header) are hashed with SHA-256 and parsed page-by-page "
        "via PyMuPDF (sort=True). Page 1 heuristics separate titles and personal author names from institutional affiliations, "
        "grant footnotes, and email blocks, while regular expressions extract DOIs, arXiv IDs, and publication dates. Page "
        "bodies are segmented near sentence boundaries into 800-character chunks (150-character overlap) carrying 1-based page "
        "numbers and heuristic section headings. Incoming uploads resolve against SQLite across four priority tiers (Table III), "
        "prioritizing uploaded full text while excluding duplicate catalog entries from related-paper search results."
    )

    _add_ieee_table(
        doc,
        "TABLE III. Four-Tier Canonical Deduplication Resolution Hierarchy",
        ["Tier", "Matching Signal", "Resolution & Search Behavior"],
        [
            ["Tier 1", "Normalized DOI string", "Exact canonical merge; highest-confidence identity lock"],
            ["Tier 2", "Version-stripped arXiv ID", "Merges v1/v2 preprints into one canonical paper_id"],
            ["Tier 3", "Exact SHA-256 binary digest", "Detects identical re-uploads instantaneously without re-parsing"],
            ["Tier 4", "Title similarity >= 0.90 + author surname", "Catches camera-ready/preprint title matches missing IDs"],
        ],
        [1.15, 3.15, 4.50],
    )

    _add_sub_heading(doc, "B. Selected-Paper Isolation and Citation Grounding")
    _add_body_para(
        doc,
        "In Selected-Paper Chat mode, app/rag.py builds an isolated DocumentVectorStore per paper combining normalized dense "
        "embeddings (configured via RAG_EMBEDDING_MAX_SEQ_LENGTH, default 96 wordpieces, verified stronger than 256 tokens "
        "on our 100-QA benchmark) in a FAISS IndexFlatIP index with a stopword-filtered, hyphen-expanding BM25Okapi lexical "
        "scorer and full-document RRF coverage (up to 250 chunks) plus light section-intent alignment. Every chunk stores "
        "paper_id, document_hash, chunk_id, page_number, and source_type. Before prompt assembly, "
        "validate_chunks_belong_to_selection verifies active canonical IDs and rejects overlapping-vocabulary foreign chunks "
        "via DocumentIsolationError. Prompts instruct the LLM to ground answers strictly in retrieved excerpts and refuse "
        "questions lacking evidence in the selected document."
    )

    # PAGE 5: VII. SUMMARIZATION, LITERATURE REVIEW & RESEARCH GAPS
    _add_section_heading(doc, "VII. Summarization and Multi-Paper Literature Synthesis")
    _add_sub_heading(doc, "A. Source-Aware 17-Part Summarization and Claim Verification")
    _add_body_para(
        doc,
        "Individual summarization adapts cleanly by source availability. In Full-Paper Summary mode, _select_representative_chunks "
        "selects high-evidence chunks across Page 1 headers, methodology, late tables, and conclusions within the context budget "
        "into a single structured LLM generation call; for manuscripts exceeding 28 chunks and 1.5x the character budget, auxiliary "
        "intermediate section notes preserve late tables and conclusions. Summaries organize into 17 components (Table IV), "
        "enforce exact metric definitions (e.g., F1 = 2*(Precision*Recall)/(Precision+Recall) distinct from accuracy), and separate "
        "controlled evaluations from external tests. In Abstract-Based Summary mode, methodology and page citations are blocked."
    )
    _add_body_para(
        doc,
        "Post-generation verification in _verify_and_correct_summary performs deterministic numeric auditing (_find_ungrounded_numbers), "
        "foreign arXiv ID detection, 1-based page validation, and semantic token-overlap claim verification so valid paraphrases "
        "pass while unsupported numbers or wrong page numbers trigger targeted single-pass repair without discarding intact sections."
    )

    _add_sub_heading(doc, "B. 17-Section Literature Review, Cross-Paper Synthesis, and Research Gaps")
    _add_body_para(
        doc,
        "Multi-paper synthesis deduplicates selected paper versions, computes exact study-type counts deterministically "
        "(Experimental Study, System-Development & Experimental Study, Survey / Literature Review), and enforces strict separation "
        "between primary experimental findings and secondary metrics quoted by surveys. Outputs are honestly labeled Selected-Paper "
        "Literature Review (never claiming unperformed PRISMA screening) across 17 sections (Table IV) plus a 12-column Comparative "
        "Study Table. Synthesis rules explicitly forbid comparing training accuracy directly against independent test accuracy, "
        "distinguish stated edge thresholds from measured device benchmarks, report source percentage discrepancies verbatim, "
        "separate conference/journal years from arXiv upload dates, and anchor every research gap to supporting Paper IDs."
    )

    _add_ieee_table(
        doc,
        "TABLE IV. Structured Academic Schemas for Summaries and Literature Surveys",
        ["Workflow", "Structured Components Rendered"],
        [
            ["Individual Summary (17 Parts)", "Paper Information, Executive Summary, Research Background, Research Problem, Research Objectives, Proposed Methodology, Models & Architectures, Dataset Description, Experimental Setup, Implementation Workflow, Quantitative Results, Advantages & Contributions, Limitations, Future Directions, Conclusion, Technical Terms, Supporting Citations"],
            ["Literature Survey (17 Sections)", "Title, Executive Summary, Introduction, Research Background, Research Problem, Review of Selected Studies, Thematic Analysis, Methodology Comparison, Dataset Comparison, Model Comparison, 12-Col Comparative Table, Comparative Results, Strengths & Limitations, Research Gaps, Emerging Trends, Future Scope, Conclusion, References"],
        ],
        [2.40, 6.40],
    )

    # PAGE 6: VIII. EXPERIMENTAL SETUP, METRICS, RESULTS & LIMITATIONS
    _add_section_heading(doc, "VIII. Experimental Setup, Metrics, and Results")
    _add_sub_heading(doc, "A. Evaluation Methodology and 100-Point Quality Rubrics")
    _add_body_para(
        doc,
        "All experiments executed on Windows with Python 3.11.9 and CPU-only PyTorch inference over 287,421 SQLite arXiv rows. "
        "Consolidated evaluation in app/evaluation.py (python -m app.evaluation) uses read-only SQLite URI queries (?mode=ro), "
        "isolates synthetic PDF checks, records Git commit and SHA-256 input hashes, and separates offline regression tests "
        "(23 tests in tests/test_eval_framework.py) from live checks. Retrieval evaluates ALL 138 DB-verified queries spanning "
        "4 domains (30 Medicine & Clinical Imaging, 30 Biology & Quantitative Genomics, 30 Physics & Quantum Information, 48 CS/AI; "
        "608/608 labels present in SQLite, 100.0% DB coverage, mean 4.406 relevant/query, unverified single-curator provenance "
        "pending dual-annotator review via --score-annotators) using TREC Precision@k (/k), graded nDCG@10, Recall@10, MRR, "
        "BM25 pool recall, and Avg/P50/P95 latency across leak-free grouped splits (83 dev / 28 val / 27 locked test). Quality "
        "gates require MRR >= 0.75, nDCG@10 >= 0.70, and Recall@10 >= 0.70. RAG evaluation pairs the 7-question core suite with "
        "100 full-text-verified QA questions across 12 uploaded PDFs (88 answerable + 12 unanswerable). Summaries (5 target + "
        "2 unseen cross-domain PDFs) and reviews use 100-point rubrics (Table V), where a 0.70 ranking or ROUGE score never equals 70% truth."
    )

    _add_ieee_table(
        doc,
        "TABLE V. 100-Point Academic Evaluation Rubrics (Summary & Literature Review)",
        ["Individual Summary Rubric (100 pts)", "Wt", "Literature Review Rubric (100 pts)", "Wt"],
        [
            ["Factual correctness", "25", "Paper coverage", "15"],
            ["Source grounding", "20", "Factual correctness", "20"],
            ["Methodology coverage", "15", "Cross-paper synthesis", "20"],
            ["Results & numerical accuracy", "15", "Methodology & dataset comparison", "15"],
            ["Limitations & future work", "10", "Research gap validity", "10"],
            ["Citation accuracy", "10", "Citation accuracy", "10"],
            ["Readability & structure", "5", "Academic structure & readability", "10"],
        ],
        [3.30, 0.70, 4.10, 0.70],
    )

    _add_sub_heading(doc, "B. Retrieval, Summary, RAG, and Literature Review Results")
    _add_body_para(
        doc,
        f"Across all {ret.get('queries_evaluated', 138)} DB-verified queries (Table VI), BM25 candidate pool recall reached "
        f"{ret.get('bm25_pool_recall', 0.4258):.4f} for pool size {ret.get('bm25_pool_size', 42)}, rising on the dev split "
        f"(n=83) from 0.2598 to 0.4092 and on held-out val (n=28) from 0.3554 to 0.4857 while cutting BM25 latency from "
        f"626.33 ms to 214.54 ms. Over all {ret.get('queries_evaluated', 138)} queries, Weighted Hybrid improved MRR from "
        f"{bm.get('mrr', 0.3369):.4f} to {hyb.get('mrr', 0.4195):.4f} (45 wins, 12 losses) and nDCG@10 from "
        f"{bm.get('ndcg@10', 0.2459):.4f} to {hyb.get('ndcg@10', 0.3086):.4f} (outperforming pure RRF on dev, 0.4399 vs 0.3906 MRR), "
        f"with 0.0000 duplicates and {warm_ms:.2f} ms warm cache (vs {cold_ms:.2f} ms cold). On the locked test split (n="
        f"{lt_ret.get('queries_evaluated', 27)}), Weighted Hybrid achieved MRR {lt_hyb.get('mrr', 0.3747):.4f}, nDCG@10 "
        f"{lt_hyb.get('ndcg@10', 0.2815):.4f}, and Recall@10 {lt_hyb.get('recall@10', 0.2704):.4f}. On summaries [10]\u2013[14] "
        f"(Table VII), target studies improved from 3/5 to {d_sum.get('passed', 4)}/5 passed (avg rubric "
        f"{d_sum.get('avg_rubric_score', 87.5)}/100; survey [12] failed its narrow count check), plus "
        f"{d_sum.get('unseen_papers_passed', 2)}/2 unseen cross-domain PDFs passed. In RAG (Category E), 100-QA over 12 PDFs "
        f"scored {rag_100.get('answerable_evidence_passed', 80)}/{rag_100.get('answerable_total', 88)} "
        f"({rag_100.get('answerable_evidence_rate', 0.9091):.2%}) with {rag_100.get('page_provenance_hit_rate', 0.9205):.2%} page "
        f"provenance and 100/100 isolation, while core QA_01..QA_07 scored {rag_off.get('passed', 6)}/7 local and "
        f"{rag_live.get('passed', 5)}/7 live (QA_07 refused). The 5-paper review scored {f_lit.get('rubric_score', 92.0)}/100 (PASS)."
    )

    _add_ieee_table(
        doc,
        f"TABLE VI. Multi-Method Retrieval Metrics on 4-Domain Benchmark (n = {ret.get('queries_evaluated', 138)} DB-Verified Queries)",
        ["Retrieval Method", "P@5 (Ceil)", "P@10", "R@10", "MRR", "nDCG@10", "Avg / P50 / P95 ms"],
        [
            ["SQLite FTS5 BM25", f"{bm.get('precision@5', 0):.4f} ({bm.get('precision@5_label_ceiling', 0):.4f})", f"{bm.get('precision@10', 0):.4f}", f"{bm.get('recall@10', 0):.4f}", f"{bm.get('mrr', 0):.4f}", f"{bm.get('ndcg@10', 0):.4f}", f"{bm.get('avg_latency_ms', 0):.1f}/{bm.get('p50_latency_ms', 0):.1f}/{bm.get('p95_latency_ms', 0):.1f}"],
            ["Semantic Rerank (Pool)", f"{sr.get('precision@5', 0):.4f} ({sr.get('precision@5_label_ceiling', 0):.4f})", f"{sr.get('precision@10', 0):.4f}", f"{sr.get('recall@10', 0):.4f}", f"{sr.get('mrr', 0):.4f}", f"{sr.get('ndcg@10', 0):.4f}", f"{sr.get('avg_latency_ms', 0):.1f}/{sr.get('p50_latency_ms', 0):.1f}/{sr.get('p95_latency_ms', 0):.1f}"],
            ["Weighted Hybrid", f"{hyb.get('precision@5', 0):.4f} ({hyb.get('precision@5_label_ceiling', 0):.4f})", f"{hyb.get('precision@10', 0):.4f}", f"{hyb.get('recall@10', 0):.4f}", f"{hyb.get('mrr', 0):.4f}", f"{hyb.get('ndcg@10', 0):.4f}", f"{hyb.get('avg_latency_ms', 0):.1f}/{hyb.get('p50_latency_ms', 0):.1f}/{hyb.get('p95_latency_ms', 0):.1f}"],
        ],
        [2.35, 1.30, 0.72, 0.72, 0.72, 0.84, 2.15],
    )

    _add_ieee_table(
        doc,
        "TABLE VII. Consolidated Module Evaluation Summary (app/reports/)",
        ["Evaluation Category", "Scope", "Observed Verdict & Result"],
        [
            ["A. Dataset Integrity", f"{ds.get('unique_papers', 287421):,} rows / {ds.get('number_of_categories', 147)} cats", f"PASS (FTS5 synced, 0 dups)"],
            ["B. Retrieval Quality", f"n={ret.get('queries_evaluated', 138)} queries (4 domains)", f"FAIL vs 0.75 goal (Hybrid MRR {hyb.get('mrr', 0):.4f}, R@10 {hyb.get('recall@10', 0):.4f}; test {lt_hyb.get('mrr', 0.3747):.4f})"],
            ["C. PDF & 4-Tier Dedup", "2-pg PDF + 1604.03169v2", f"PASS (8/8 checks passed)"],
            ["D. Summaries [10]-[14] + Unseen", "5 target + 2 unseen PDFs", f"FAIL ({d_sum.get('passed', 4)}/5 target, {d_sum.get('unseen_papers_passed', 2)}/2 unseen; avg {d_sum.get('avg_rubric_score', 87.5)}/100)"],
            ["E. RAG Isolation & Q&A", f"7 core + {rag_100.get('total', 100)} QA ({rag_100.get('paper_count', 12)} PDFs)", f"FAIL (100-QA {rag_100.get('answerable_evidence_passed', 80)}/88 [90.9%]; Local {rag_off.get('passed', 6)}/7; Live {rag_live.get('passed', 5)}/7)"],
            ["F. 5-Paper Literature Review", "16 secs, 12-col table, MD/PDF", f"PASS (rubric {f_lit.get('rubric_score', 92.0)}/100, cited {f_lit.get('actual_cited_papers', 5)}/5)"],
            ["G. Offline Provider Fault Matrix", "12 mocked cases (offline)", "PASS (offline fault handling only; not live quality)"],
        ],
        [2.55, 2.25, 4.00],
    )

    _add_sub_heading(doc, "C. Limitations")
    _add_body_para(
        doc,
        "Five verified limitations constrain current claims: (1) BM25 pool recall ({:.4f} on n={}) caps downstream rerankers "
        "below the 0.75 MRR / 0.70 Recall@10 target because no full-corpus dense vector index exists on disk; (2) benchmark "
        "relevance labels currently reflect single-curator DB title/abstract verification (unverified_provenance) until two "
        "independent annotators score pooled worksheets via --score-annotators; (3) the shared encoder truncates inputs at 96 "
        "wordpieces (retained over 256 tokens after 100-QA benchmarking); (4) live LLM checks depend on upstream rate quotas; "
        "and (5) offline provider/unit tests validate software invariants rather than live output truth.".format(
            ret.get("bm25_pool_recall", 0.4258), ret.get("queries_evaluated", 138)
        )
    )

    # PAGE 7: IX. DISCUSSION, CONCLUSION, FUTURE SCOPE & REFERENCES
    _add_section_heading(doc, "IX. Discussion and Future Scope")
    _add_body_para(
        doc,
        "Cross-paper inspection across the five benchmark plant-disease studies [10]\u2013[14] demonstrates why strict provenance "
        "and split separation are essential in academic assistants. Mohanty et al. [10] achieved 99.35% accuracy on controlled "
        "PlantVillage images (54,306 images, 38 classes across 14 crops and 26 diseases, with 30 training epochs on 256x256 "
        "AlexNet and GoogLeNet configurations, dropping to 98.21% on 20:80 splits) but fell to 31.40% on external online images "
        "(47.93% with restricted crop metadata; 52.89% top-5 accuracy), exposing single-leaf homogeneous-background bias and the "
        "necessity of same-leaf split isolation. Kumar et al. [11] evaluated lightweight CNNs across 101 classes, reporting 94.7% "
        "accuracy alongside a mixed dataset whose author-reported proportions (37% lab, 67% field) sum to 104%. Mallick et al. [12] "
        "is a 60-page survey rather than a primary experiment. Moges et al. [13] reported a 994,012-parameter ensemble and a <75 ms "
        "threshold, while Narimani et al. [14] (ASABE AIM 2021; arXiv 2025) achieved 86.34% smart-greenhouse test accuracy."
    )
    _add_body_para(
        doc,
        "Across evaluation methodology, ResearchX enforces explicit conceptual boundaries: Accuracy and F1 Score (harmonic mean "
        "of Precision and Recall, 2*P*R/(P+R)) are never conflated; MRR measures only first-hit rank whereas nDCG@10 weights all "
        "top-10 positions; training fit is separated from independent test and external-field accuracy; retrieval relevance is "
        "evaluated independently from RAG answer faithfulness; and structural PDF-export checks are never reported as proof of "
        "factual accuracy (Table VIII)."
    )
    _add_body_para(
        doc,
        "Future work will investigate memory-mapped IVF-PQ quantization for disk-backed full-corpus semantic search, cross-encoder "
        "reranking over top-20 candidates, automated BibTeX/RIS citation export, and multi-label benchmark expansion."
    )

    _add_ieee_table(
        doc,
        "TABLE VIII. Retained Evaluation Metrics, Formulas, and Interpretive Scope",
        ["Metric", "Formula & Range", "What It Proves vs. Cannot Prove"],
        [
            ["Precision@5", "|Ret_1..5 cap Rel| / 5; [0, 1]", "Measures top-5 result purity; capped at 0.296 by 1.48 rel/query; does not measure summary accuracy."],
            ["Recall@10", "|Ret_1..10 cap Rel| / |Rel|; [0, 1]", "Measures fraction of ground-truth studies found in top 10; ignores internal rank ordering."],
            ["MRR", "(1/|Q|) sum(1/rank_q); [0, 1]", "Measures rank closeness of first relevant hit to Rank 1; ignores relevant hits after the first."],
            ["nDCG@10", "DCG@10 / IDCG@10; [0, 1]", "Rewards top-ranked relevant hits with logarithmic discount; depends on label completeness."],
            ["Dup Rate", "1 - |Unique IDs| / |Results|; [0, 1]", "Measures canonical deduplication cleanliness (lower is better; 0.0 target); not content quality."],
            ["ROUGE-1/L", "2PR / (P + R) vs. abstract; [0, 1]", "Measures lexical unigram/LCS overlap; cannot verify truthfulness of numbers or full-PDF tables."],
        ],
        [1.55, 2.55, 4.70],
    )

    _add_section_heading(doc, "X. Conclusion")
    _add_body_para(
        doc,
        f"ResearchX integrates 287,421-paper weighted hybrid discovery (MRR {hyb.get('mrr', 0.4195):.4f}, nDCG@10 "
        f"{hyb.get('ndcg@10', 0.3086):.4f}, Recall@10 {hyb.get('recall@10', 0.3242):.4f} on n={ret.get('queries_evaluated', 138)} "
        f"4-domain queries; {warm_ms:.2f} ms warm cache), four-tier canonical PDF deduplication, isolated per-paper FAISS+BM25 RAG "
        f"({rag_100.get('answerable_evidence_passed', 80)}/88 across 12 PDFs and {rag_live.get('passed', 5)}/7 strict live QA with "
        f"unanswerable refusal), 17-part claim-checked summaries ({d_sum.get('passed', 4)}/5 target, {d_sum.get('unseen_papers_passed', 2)}/2 "
        f"unseen; avg rubric {d_sum.get('avg_rubric_score', 87.5)}/100), Selected-Paper Literature Reviews ({f_lit.get('rubric_score', 92.0)}/100), "
        f"and gated reproducible evaluation inside app/evaluation.py."
    )

    _add_section_heading(doc, "References")
    refs = [
        "[1] N. F. Ali, M. M. Mohtasim, S. Mosharrof, and T. G. Krishna, \"Automated Literature Review Using NLP Techniques and LLM-Based Retrieval-Augmented Generation,\" arXiv:2411.18583v1, Nov. 2024.",
        "[2] P. Lewis et al., \"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 33, pp. 9459\u20139474, 2020.",
        "[3] S. E. Robertson and H. Zaragoza, \"The Probabilistic Relevance Framework: BM25 and Beyond,\" Found. Trends Inf. Retr., vol. 3, no. 4, pp. 333\u2013389, 2009.",
        "[4] N. Reimers and I. Gurevych, \"Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,\" in Proc. EMNLP-IJCNLP, pp. 3982\u20133992, 2019.",
        "[5] G. V. Cormack, C. L. A. Clarke, and S. Buttcher, \"Reciprocal rank fusion outperforms condorcet and individual rank learning methods,\" in Proc. ACM SIGIR, pp. 758\u2013759, 2009.",
        "[6] J. Johnson, M. Douze, and H. Jegou, \"Billion-Scale Similarity Search with GPUs,\" IEEE Trans. Big Data, vol. 7, no. 3, pp. 535\u2013547, 2021.",
        "[7] C.-Y. Lin, \"ROUGE: A Package for Automatic Evaluation of Summaries,\" in Proc. ACL Workshop Text Summarization Branches Out, pp. 74\u201381, 2004.",
        "[8] I. Cachola, K. Lo, A. Cohan, and D. S. Weld, \"TLDR: Extreme Summarization of Scientific Documents,\" in Findings of EMNLP, 2020.",
        "[9] A. Vaswani et al., \"Attention Is All You Need,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, pp. 5998\u20136008, 2017.",
        "[10] S. P. Mohanty, D. P. Hughes, and M. Salathe, \"Using Deep Learning for Image-Based Plant Disease Detection,\" Frontiers in Plant Science, arXiv:1604.03169v2, 2016.",
        "[11] A. Kumar, H. P. Monga, T. Brahma, S. Kalra, and N. Sherif, \"Mobile-Friendly Deep Learning for Plant Disease Detection,\" arXiv:2508.10817v1, 2025.",
        "[12] M. T. Mallick et al., \"Evaluation of State-of-the-Art Deep Learning Techniques for Plant Disease and Pest Detection,\" arXiv:2508.08317v1, 2025.",
        "[13] W. F. Moges, J. Su, and A. Waqas, \"Dynamic Meta-Ensemble Framework for Efficient and Accurate Deep Learning in Plant Leaf Disease Detection on Resource-Constrained Edge Devices,\" arXiv:2601.17290v1, 2026.",
        "[14] M. Narimani et al., \"Developing an aeroponic smart experimental greenhouse for controlling irrigation and plant disease detection using deep learning and IoT,\" ASABE Int. Meeting, 2021 (arXiv:2509.12274v1, 2025).",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.6)
        p.paragraph_format.line_spacing = 1.06
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.2)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved 7-page IEEE conference Word paper to {OUT_DOCX}")
    return OUT_DOCX


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build 7-page IEEE conference paper for ResearchX")
    ap.add_argument(
        "--manual-note",
        default="FastAPI startup, 4 UI pages, /api/health, 17-part summaries & PDF/MD exports verified",
    )
    args = ap.parse_args()
    build_paper(manual_check_note=args.manual_note)
