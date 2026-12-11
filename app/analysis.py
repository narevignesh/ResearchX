"""
ResearchX Academic Analysis, Source-Aware Verification & Literature Review Module.

Provides:
1. Source-Aware Individual Paper Summaries:
   - Strictly distinguishes Full-PDF Text summaries from Abstract-Based summaries.
   - Prevents hallucinated methodology, setup, limitations, or page citations when
     only abstract metadata is available.
   - Uses stratified multi-page + table/results chunk selection so tables and late
     sections are preserved across long PDFs.
   - Extracts a structured `study_profile` (study type, publication dates/history,
     all models, datasets, metrics, controlled vs. external results, and discrepancies).
   - Verifies claims, numbers, datasets, models, and citations with up to one
     controlled regeneration pass.
2. Honest Selected-Paper Literature Reviews:
   - Labels reviews accurately ("Selected-Paper Literature Review" unless formal
     PRISMA/database screening logs are provided; never fabricates search criteria).
   - Uses the exact user-selected paper IDs with 12-column Comparative Study Table
     (wrapped cleanly on landscape pages in PDF export) and up to 20 structural items,
     omitting unsupported sections cleanly and renumbering sequentially without gaps.
   - Separates Surveys from Experimental Studies, prohibits ranking across
     incomparable datasets, and explicitly separates Author-Reported Findings,
     Evidence-Supported Observations, and AI-Inferred Research Opportunities.
"""

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from app import config
from app.ai_engine import GeminiAPIError, ai_engine
from app.database import db_session
from app.rag import DocumentVectorStore, RAGEngine, rag_engine
from app.retrieval import retrieval_engine

logger = logging.getLogger("researchx.analysis")

PLACEHOLDER_STRINGS = {
    "", "none", "n/a", "na", "null", "not specified", "not reported",
    "not specified in the paper", "not specified in the paper.",
    "not reported in the paper", "not reported in the paper.",
    "not available", "not provided", "unknown", "-",
}

# Candidate body sections covering all 14 body areas (+ Paper Information, Executive Summary, Supporting Citations = 17 parts)
INDIVIDUAL_SECTION_DEFS: List[Tuple[str, str, str]] = [
    ("research_background", "Research Background", "prose"),
    ("research_problem", "Research Problem", "list"),
    ("research_objectives", "Research Objectives", "list"),
    ("proposed_methodology", "Proposed Methodology", "ordered_list"),
    ("models_and_algorithms", "Models and Architectures", "models_table"),
    ("dataset_description", "Dataset Description", "list"),
    ("experimental_setup", "Experimental Setup", "prose_or_list"),
    ("architecture_and_workflow", "Implementation Workflow", "prose_or_list"),
    ("experimental_results", "Quantitative Results", "list"),
    ("key_contributions", "Advantages and Contributions", "list"),
    ("limitations", "Limitations", "limitations"),
    ("future_research_directions", "Future Research Directions", "list"),
    ("overall_conclusion", "Conclusion", "prose"),
    ("technical_terms", "Important Technical Terms", "list"),
]

# Restricted subset permitted when ONLY abstract metadata is available
ABSTRACT_ONLY_ALLOWED_KEYS = {
    "research_background",
    "research_problem",
    "research_objectives",
    "models_and_algorithms",
    "dataset_description",
    "experimental_results",
    "key_contributions",
    "overall_conclusion",
    "technical_terms",
}


class NumberedCanvas(canvas.Canvas):
    """Two-pass ReportLab canvas rendering running headers and 'Page X of Y' footers."""

    def __init__(self, *args, **kwargs):
        """Initializes ReportLab canvas state tracking for two-pass total-page numbering."""
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        """Snapshots finished page state without emitting until save()."""
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        """Replays saved page states to paint total page numbers and headers before flush."""
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        """Draws running header rule (pages > 1) and 'Page X of Y' footer chrome."""
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        page_w, page_h = self._pagesize
        if self._pageNumber > 1:
            self.drawString(40, page_h - 30, "ResearchX Literature Review")
            self.setStrokeColor(colors.HexColor("#e2e8f0"))
            self.line(40, page_h - 36, page_w - 40, page_h - 36)
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.line(40, 38, page_w - 40, 38)
        self.drawString(40, 25, "Generated by ResearchX")
        self.drawRightString(page_w - 40, 25, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _is_meaningful(val: Any) -> bool:
    """Returns True only if a field contains genuine, non-placeholder academic content."""
    if val is None:
        return False
    if isinstance(val, str):
        cleaned = re.sub(r"\s+", " ", val).strip().lower()
        if cleaned in PLACEHOLDER_STRINGS or len(cleaned) < 6:
            return False
        if any(
            cleaned.startswith(p)
            for p in (
                "not specified in",
                "not reported in",
                "no dataset",
                "no experimental",
                "not applicable",
                "the paper does not provide",
                "the paper does not specify",
                "the paper does not mention",
                "unavailable in inspected",
            )
        ):
            return False
        return True
    if isinstance(val, list):
        return any(_is_meaningful(item) for item in val)
    if isinstance(val, dict):
        return any(_is_meaningful(v) for v in val.values())
    return bool(val)


def _clean_list(val: Any) -> List[str]:
    """Filters list items to genuine, non-placeholder strings."""
    if isinstance(val, str):
        return [val.strip()] if _is_meaningful(val) else []
    if isinstance(val, list):
        out = []
        for item in val:
            if isinstance(item, str) and _is_meaningful(item):
                out.append(item.strip())
            elif isinstance(item, dict) and _is_meaningful(item):
                parts = [f"{k}: {v}" for k, v in item.items() if _is_meaningful(v)]
                if parts:
                    out.append("; ".join(parts))
        return out
    return []


def format_author_year(authors: str, pub_date: str) -> str:
    """Formats a compact academic Author (Year) citation label."""
    year = pub_date[:4] if pub_date and pub_date[:4].isdigit() else "n.d."
    auth_str = (authors or "").strip()
    if not auth_str or "not reported" in auth_str.lower() or "not specified" in auth_str.lower():
        return f"Authors ({year})"
    parts = [p.strip() for p in auth_str.split(",") if p.strip()]
    first = parts[0].split()[-1] if parts and parts[0].split() else parts[0]
    if len(parts) > 1:
        return f"{first} et al. ({year})"
    return f"{first} ({year})"


def _score_chunk(text: str) -> int:
    """Scores a chunk by domain-neutral academic evidence density (tables, metrics, limitations, methods)."""
    tl = text.lower()
    terms = (
        ("table ", 5), ("confusion matrix", 5), ("ablation", 4), ("accuracy", 3), ("%", 2),
        ("dataset", 3), ("benchmark", 3), ("limitation", 4), ("conclusion", 4), ("discrepanc", 3),
        ("methodology", 3), ("architecture", 3), ("parameter", 3), ("latency", 3),
        ("epoch", 2), ("split", 2), ("precision", 2), ("recall", 2), ("f1", 2),
        ("presented at", 5), ("doi", 4), ("published", 3), ("survey", 3), ("review", 2),
        ("baseline", 3), ("evaluation", 3), ("experiment", 3),
    )
    score = sum(w for term, w in terms if term in tl)
    # Bonus for multi-number result rows / tables
    if len(re.findall(r"\b\d+(?:\.\d+)?%|\b0\.\d{2,4}\b", text)) >= 3:
        score += 5
    return score


def _detect_survey_paper(title: str, chunks: List[Dict[str, Any]]) -> bool:
    """Detects secondary Survey / Literature Review manuscripts from title and Page 1 cues."""
    t_low = (title or "").lower()
    if any(k in t_low for k in ("survey", "literature review", "systematic review", "scoping review")):
        return True
    p1_text = "\n".join(ch.get("text", "") for ch in chunks[:6]).lower()
    if re.search(r"(?:^|\s)review\s+[a-z]", p1_text) or any(
        k in p1_text
        for k in (
            "this review explores",
            "exhaustively reviews",
            "this survey focuses",
            "this survey",
            "systematic literature review",
            "literature review paper",
        )
    ):
        return True
    return False


def _select_representative_chunks(chunks: List[Dict[str, Any]], max_chars: int = 34000) -> List[Dict[str, Any]]:
    """
    Selects high-information chunks evenly across ALL pages of a PDF so late tables
    (e.g., Page 10-11 comparison tables and confusion matrices) and conclusions are never
    starved by early-page chunks:
      Stage 1: Always include early Page 1 chunks (title, authors, footnotes, abstract).
      Stage 2: Pick the highest-scoring chunk from every distinct page (or page band on
               long surveys), ensuring full-document reach from Page 1 to Conclusion.
      Stage 3: Fill remaining budget by global evidence score across the document.
    """
    if not chunks:
        return []

    chosen_idx: List[int] = []
    chosen_set = set()
    used = 0

    def _try_add(idx: int) -> bool:
        """Adds chunk `idx` if unvisited and within the remaining character budget."""
        nonlocal used
        if idx in chosen_set:
            return False
        t_len = len(chunks[idx]["text"])
        if used + t_len > max_chars:
            return False
        chosen_set.add(idx)
        chosen_idx.append(idx)
        used += t_len
        return True

    # Stage 1: Page 1 opening chunks (up to 2 chunks covering title, PDF author list, DOI, abstract)
    p1_count = 0
    for i, ch in enumerate(chunks):
        if ch.get("page_number") in (1, None):
            if _try_add(i):
                p1_count += 1
            if p1_count >= 2:
                break
        elif i < 2:
            _try_add(i)

    # Precompute chunk scores and group non-Page-1 indices by page
    scores = [_score_chunk(ch["text"]) for ch in chunks]
    by_page: Dict[int, List[int]] = {}
    for i, ch in enumerate(chunks):
        pg = ch.get("page_number")
        if pg is not None and i not in chosen_set:
            by_page.setdefault(int(pg), []).append(i)

    # Stage 2: Stratified across ALL pages (or up to ~18 evenly spaced page bands on long PDFs)
    pages_sorted = sorted(by_page.keys())
    if len(pages_sorted) > 18:
        band_size = max(1, len(pages_sorted) // 18)
        bands = [pages_sorted[k : k + band_size] for k in range(0, len(pages_sorted), band_size)]
        for band in bands:
            cand = [idx for pg in band for idx in by_page[pg]]
            cand.sort(key=lambda idx: scores[idx], reverse=True)
            for idx in cand[:2]:
                _try_add(idx)
    else:
        for pg in pages_sorted:
            cand = sorted(by_page[pg], key=lambda idx: scores[idx], reverse=True)
            if cand:
                _try_add(cand[0])
                # Include a 2nd high-table/result chunk per page if rich
                if len(cand) > 1 and scores[cand[1]] >= 6:
                    _try_add(cand[1])

    # Stage 3: Fill remaining budget by highest global score across any remaining chunks
    remaining = [i for i in range(len(chunks)) if i not in chosen_set]
    remaining.sort(key=lambda idx: scores[idx], reverse=True)
    for i in remaining:
        if used >= max_chars:
            break
        _try_add(i)

    chosen_idx.sort()
    return [chunks[i] for i in chosen_idx]


def _build_hierarchical_context(
    all_chunks: List[Dict[str, Any]],
    selected_chunks: List[Dict[str, Any]],
    title: str,
    max_total_chars: int = 34000,
) -> str:
    """
    Constructs evidence text for summarization. For very long papers whose full chunk corpus
    exceeds single-window capacity (`len(all_chunks) > 28` and raw chars > 1.5x budget),
    compresses unvisited middle/late sections into provenance-preserving section notes
    via the LLM so tables, hyperparameters, and conclusions are never silently dropped.
    """
    direct_block = "\n\n".join(
        (
            f"[Page {ch['page_number']} | Section: {ch['section_name']}]\n{ch['text']}"
            if ch.get("page_number") is not None
            else f"[{ch['section_name']}]\n{ch['text']}"
        )
        for ch in selected_chunks
    )
    total_raw_chars = sum(len(ch.get("text", "")) for ch in all_chunks)
    if len(all_chunks) <= 28 or total_raw_chars <= int(max_total_chars * 1.5):
        return direct_block

    selected_ids = {ch.get("chunk_id") for ch in selected_chunks}
    unselected = [ch for ch in all_chunks if ch.get("chunk_id") not in selected_ids]
    if not unselected or not ai_engine.is_configured():
        return direct_block

    band_size = max(1, len(unselected) // 2)
    band_notes: List[str] = []
    max_bands = 1 if ai_engine.is_groq_configured() else 2
    band_groups = [unselected[band_idx : band_idx + band_size] for band_idx in range(0, len(unselected), band_size)]
    if max_bands == 1 and len(band_groups) > 1:
        band_groups = [unselected]
    for band_slice in band_groups:
        band = sorted(band_slice, key=lambda c: _score_chunk(c.get("text", "")), reverse=True)[:10]
        band_txt = "\n".join(
            f"[Page {c.get('page_number')} | {c.get('section_name')}] {c.get('text', '')}"
            for c in band
        )[:5500 if ai_engine.is_groq_configured() else 9000]
        try:
            note_obj = ai_engine.generate_json(
                prompt=(
                    f"Paper: {title}\nExtract concise factual bullet notes (preserving exact dataset sizes, "
                    "models, hyperparameters, metric percentages, limitations, and [Page X] tags) from these excerpts:\n\n"
                    f"{band_txt}\n\n"
                    'Return JSON: {"notes": ["[Page X] exact factual note"]}'
                ),
                system_instruction="You extract exact scientific facts without inventing numbers or citations.",
                temperature=0.05,
                max_output_tokens=700,
                prefer_fast=True,
            )
            notes = _clean_list(note_obj.get("notes"))
            if notes:
                band_notes.extend(notes[:8])
        except Exception:
            break

    if not band_notes:
        return direct_block
    return direct_block + "\n\n=== ADDITIONAL HIERARCHICAL SECTION NOTES ===\n" + "\n".join(band_notes)


class AnalysisService:
    """Coordinates source-aware individual summaries, verification, caching, and literature reviews."""

    @staticmethod
    def _summary_cache_key(paper_id: str, doc_hash: str, source_mode: str = "pdf_fulltext") -> str:
        """Computes a versioned SHA-256 summary cache key bound to paper ID, hash, source mode, and model."""
        raw = f"{paper_id}|{doc_hash}|{source_mode}|{config.GEMINI_MODEL}|v15"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _lit_cache_key(topic: str, paper_ids: List[str], review_type: str) -> str:
        """Computes a versioned SHA-256 cache key for a topic over an ordered list of paper IDs."""
        raw = f"{topic.strip().lower()}|{review_type}|{','.join(sorted(paper_ids))}|{config.GEMINI_MODEL}|v9"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_suggested_questions(
        self, paper_id: Optional[str] = None, topic: Optional[str] = None
    ) -> List[str]:
        """Generates suggested questions strictly for the active selected paper."""
        if paper_id:
            meta = rag_engine.get_paper_metadata(paper_id)
            title = meta.get("title", "this paper") if meta else "this paper"
            return [
                f"What is the core problem and proposed method in '{title[:50]}'?",
                "What dataset, experimental setup, and metrics are reported in this paper?",
                "What quantitative results were achieved by the proposed approach?",
                "What limitations or future directions are discussed by the authors?",
            ]
        return [
            "What methodology and architecture does this paper propose?",
            "What datasets and evaluation metrics are reported in this study?",
            "What are the main quantitative findings and contributions?",
            "What limitations are acknowledged by the authors?",
        ]

    # -----------------------------------------------------------------------
    # SUMMARY VERIFICATION STAGE
    # -----------------------------------------------------------------------
    @staticmethod
    def _find_ungrounded_numbers(text: str, source_corpus: str) -> List[str]:
        """Identifies percentages and metric-like decimals not present in source text."""
        norm_text = re.sub(r"(\d)\s+%", r"\1%", text or "")
        candidates = re.findall(r"\b\d+(?:\.\d+)?%|\b0\.\d{2,4}\b", norm_text)
        ev_low = re.sub(r"(\d)\s+%", r"\1%", (source_corpus or "").lower())
        ungrounded: List[str] = []
        for num in candidates:
            variants = {num.lower(), num.rstrip("%").lower()}
            if num.startswith("0.") and "%" not in num:
                pct = f"{float(num) * 100:.4f}".rstrip("0").rstrip(".")
                variants.update({pct, f"{pct}%", f"{float(num) * 100:.2f}", f"{float(num) * 100:.2f}%"})
            elif num.endswith("%"):
                try:
                    dec = f"{float(num.rstrip('%')) / 100.0:.4f}".rstrip("0").rstrip(".")
                    variants.add(dec)
                except ValueError:
                    pass
            if not any(v in ev_low for v in variants):
                ungrounded.append(num)
        return list(dict.fromkeys(ungrounded))

    def _verify_and_correct_summary(
        self,
        cid: str,
        doc_hash: str,
        meta: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        evidence_block: str,
        draft: Dict[str, Any],
        source_mode: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Verifies generated summary claims, quantitative values, model names, datasets,
        source-mode restrictions, and citations against extracted PDF/abstract chunks.
        Performs up to ONE controlled regeneration if unsupported claims or citation issues appear.
        """
        is_abstract_only = source_mode == "abstract_only"
        source_corpus = "\n".join(
            [meta.get("title", ""), meta.get("abstract", "")] + [ch.get("text", "") for ch in chunks]
        )
        valid_pages = {int(ch["page_number"]) for ch in chunks if ch.get("page_number") is not None}
        base_own = re.sub(r"v\d+$", "", cid)

        def _audit_local(payload: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]], bool]:
            """Verifies numeric grounding, foreign arXiv IDs, and page citations locally."""
            issues: List[str] = []
            text_blob = json.dumps(payload, ensure_ascii=False)
            bad_nums = self._find_ungrounded_numbers(text_blob, source_corpus)
            if bad_nums:
                issues.append(f"Ungrounded numeric values absent from source text: {', '.join(bad_nums[:6])}")

            # Check foreign arXiv IDs not appearing in the paper's own text
            found_ids = re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", text_blob)
            for fid in found_ids:
                fbase = re.sub(r"v\d+$", "", fid)
                if fbase != base_own and fid not in source_corpus and fbase not in source_corpus:
                    issues.append(f"Foreign paper ID '{fid}' cited in summary of '{cid}'")

            cit_ok = True
            clean_cits: List[Dict[str, Any]] = []
            for c in (payload.get("citations") or []):
                if not isinstance(c, dict) or not _is_meaningful(c.get("claim")):
                    continue
                if is_abstract_only:
                    # Page citations strictly disallowed when PDF text is unavailable
                    if c.get("page_number") is not None:
                        cit_ok = False
                        issues.append("Page-level citation disallowed for abstract-only source.")
                    continue
                try:
                    pg = int(c.get("page_number", 1))
                except Exception:
                    pg = -1
                if pg not in valid_pages:
                    cit_ok = False
                    issues.append(f"Citation page_number={pg} invalid for '{cid}'")
                    pg = sorted(valid_pages)[0] if valid_pages else None
                sec = str(c.get("section_name") or "").strip() or (chunks[0]["section_name"] if chunks else "Document")
                clean_cits.append({
                    "claim": str(c.get("claim")).strip(),
                    "page_number": pg,
                    "section_name": sec,
                    "excerpt": str(c.get("excerpt") or "").strip(),
                })
            return issues, clean_cits, cit_ok

        local_issues, clean_cits, cit_ok = _audit_local(draft)
        ver_issues = list(local_issues)
        regenerated = False

        # Gemini verification pass against excerpts
        needs_regen = bool(local_issues)
        if not needs_regen:
            try:
                ver = ai_engine.generate_json(
                    prompt=(
                        f"Paper Title: {meta['title']} (ID: {cid}, Source Mode: {source_mode})\n"
                        f"=== VERIFIED SOURCE TEXT ===\n{evidence_block[:9500 if ai_engine.is_groq_configured() else 16000]}\n\n"
                        f"=== GENERATED DRAFT SUMMARY ===\n{json.dumps(draft, ensure_ascii=False)[:6500 if ai_engine.is_groq_configured() else 14000]}\n\n"
                        "Verify model names, datasets, sample sizes, evaluation metrics, numeric results, "
                        "and author vs. cited-work attribution strictly against VERIFIED SOURCE TEXT.\n"
                        "- Note: Catalog metadata dates (e.g. arXiv posting date) are valid metadata and should NOT be flagged as unsupported.\n"
                        "- If a survey cites another work's accuracy, it must NOT be attributed as this paper's own experiment.\n"
                        "- If source_mode == 'abstract_only', flag any inferred methodology, experimental setup, or limitations not explicitly in the abstract.\n"
                        'Return JSON: {"verified": true/false, "unsupported_claims": ["claim if unsupported"], '
                        '"sections_to_omit": ["field_key if wholly unsupported"]}'
                    ),
                    system_instruction="You are a strict academic fact-checker verifying source faithfulness.",
                    temperature=0.05,
                    max_output_tokens=600,
                    prefer_fast=True,
                )
                flagged = _clean_list(ver.get("unsupported_claims"))
                omit_keys = [str(k).strip() for k in (ver.get("sections_to_omit") or []) if str(k).strip()]
                if ver.get("verified") is False and (flagged or omit_keys):
                    ver_issues.extend(flagged)
                    needs_regen = True
                    draft["_flagged_omit_keys"] = omit_keys
            except Exception:
                pass

        final_raw = dict(draft)
        if needs_regen:
            regenerated = True
            draft_clean = {k: v for k, v in draft.items() if not str(k).startswith("_")}
            try:
                regen = ai_engine.generate_json(
                    prompt=(
                        f"Title: {meta['title']}\nID: {cid}\nSource Mode: {source_mode}\n"
                        f"=== VERIFIED SOURCE TEXT ===\n{evidence_block[:11500 if ai_engine.is_groq_configured() else 16000]}\n\n"
                        f"=== PREVIOUS DRAFT JSON ===\n{json.dumps(draft_clean, ensure_ascii=False)[:7500 if ai_engine.is_groq_configured() else 14000]}\n\n"
                        "Issues found in the previous draft:\n"
                        + "\n".join(f"- {x}" for x in ver_issues[:6])
                        + "\n\nRepair ONLY the flagged issues and return the COMPLETE JSON object using the EXACT SAME schema keys "
                        "(preserve `executive_summary`, `study_profile`, `experimental_results`, and all verified sections; set ONLY unsupported sections to null or [])."
                    ),
                    system_instruction="You are ResearchX, correcting an academic paper summary while preserving all verified schema fields.",
                    temperature=0.05,
                    max_output_tokens=2800 if ai_engine.is_groq_configured() else 4096,
                )
                draft_sec_count = sum(1 for k, _, _ in INDIVIDUAL_SECTION_DEFS if _is_meaningful(draft_clean.get(k)))
                regen_sec_count = sum(1 for k, _, _ in INDIVIDUAL_SECTION_DEFS if _is_meaningful(regen.get(k))) if isinstance(regen, dict) else 0
                has_valid_body = isinstance(regen, dict) and _is_meaningful(regen.get("executive_summary")) and regen_sec_count > 0
                if has_valid_body:
                    if regen_sec_count >= draft_sec_count and isinstance(regen.get("study_profile"), dict) and regen.get("study_profile"):
                        merged = dict(regen)
                    else:
                        # Never let a shorter/partial regeneration overwrite existing verified sections or study_profile
                        merged = dict(draft_clean)
                        for k, v in regen.items():
                            if _is_meaningful(v):
                                if k == "study_profile" and isinstance(v, dict) and not v:
                                    continue
                                merged[k] = v
                    re_issues, re_cits, re_cit_ok = _audit_local(merged)
                    final_raw = merged
                    clean_cits = re_cits
                    cit_ok = re_cit_ok
                    ver_issues = re_issues
            except Exception:
                pass

        # Safety scrub: drop flagged unsupported keys, enforce abstract_only restriction, scrub ungrounded numbers
        for omit_k in final_raw.pop("_flagged_omit_keys", []):
            if omit_k in final_raw:
                final_raw[omit_k] = None

        if is_abstract_only:
            for k, _, _ in INDIVIDUAL_SECTION_DEFS:
                if k not in ABSTRACT_ONLY_ALLOWED_KEYS:
                    final_raw[k] = None
            clean_cits = []

        # Deduplicate Executive Summary vs Abstract Explanation if repeated nearly verbatim
        ex_txt = str(final_raw.get("executive_summary") or "").strip()
        abs_txt = str(final_raw.get("abstract_explanation") or "").strip()
        if ex_txt and abs_txt:
            ex_words = set(re.findall(r"\w+", ex_txt.lower()))
            abs_words = set(re.findall(r"\w+", abs_txt.lower()))
            if ex_words and len(ex_words & abs_words) / max(len(ex_words), len(abs_words)) > 0.85:
                final_raw["abstract_explanation"] = None

        bad_nums_after = self._find_ungrounded_numbers(json.dumps(final_raw, ensure_ascii=False), source_corpus)
        if bad_nums_after and isinstance(final_raw.get("experimental_results"), list):
            final_raw["experimental_results"] = [
                item for item in final_raw["experimental_results"]
                if not any(bn in str(item) for bn in bad_nums_after)
            ]

        # Claim-level semantic & numeric verification against source chunks (rewards actual support, never raw citation count)
        page_text_map: Dict[int, str] = {}
        for ch in chunks:
            pg_num = ch.get("page_number")
            if pg_num is not None:
                page_text_map[int(pg_num)] = (page_text_map.get(int(pg_num), "") + " " + (ch.get("text") or "")).lower()
        corp_low = source_corpus.lower()
        supported_claims = 0
        unsupported_claim_notes: List[str] = []
        for c in clean_cits:
            claim_txt = c.get("claim", "")
            c_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", claim_txt.lower()) if w not in {"the", "and", "for", "with", "that", "this", "from", "paper"}}
            c_nums = self._find_ungrounded_numbers(claim_txt, source_corpus)
            target_text = corp_low if is_abstract_only else page_text_map.get(int(c.get("page_number") or 1), corp_low)
            overlap_ratio = (sum(1 for t in c_tokens if t in target_text) / len(c_tokens)) if c_tokens else 0.0
            if not c_nums and (overlap_ratio >= 0.35 or (len(c_tokens) > 0 and sum(1 for t in c_tokens if t in corp_low) / len(c_tokens) >= 0.45)):
                supported_claims += 1
            else:
                unsupported_claim_notes.append(claim_txt[:90])
        claim_support_ratio = round(supported_claims / len(clean_cits), 4) if clean_cits else (1.0 if not ver_issues else 0.5)

        final_raw["citations"] = clean_cits
        status = "regenerated_and_verified" if regenerated and not ver_issues else (
            "verified" if not ver_issues else "verified_with_omissions"
        )
        return final_raw, {
            "status": status,
            "source_mode": source_mode,
            "page_citations_allowed": not is_abstract_only,
            "verified_paper_id": cid,
            "verified_document_hash": doc_hash,
            "citation_checks_passed": cit_ok,
            "regenerated": regenerated,
            "claim_verification": {
                "total_claims": len(clean_cits),
                "supported_claims": supported_claims,
                "claim_support_ratio": claim_support_ratio,
                "unsupported_claims": unsupported_claim_notes[:5],
            },
            "issues_detected": ver_issues,
        }

    # -----------------------------------------------------------------------
    # 1. INDIVIDUAL PAPER SUMMARY (Source-Aware + Verification + Dynamic Numbering)
    # -----------------------------------------------------------------------
    def summarize_paper(
        self,
        paper_id: str,
        force_refresh: bool = False,
        force_source_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generates a source-aware academic summary grounded strictly in the paper's PDF
        (Full-Paper Summary) or dataset abstract (Abstract-Based Summary when PDF unavailable).
        Omits unsupported sections, prevents page citations on abstract-only sources,
        and dynamically numbers remaining sections without gaps.
        """
        t0 = time.time()
        cid = DocumentVectorStore._normalize_id(paper_id)
        meta = rag_engine.get_paper_metadata(cid)
        if not meta:
            raise ValueError(f"Paper '{paper_id}' was not found.")

        if force_source_mode == "abstract_only":
            abstract_text = (meta.get("abstract") or "").strip()
            if not abstract_text:
                raise ValueError(f"Abstract unavailable for '{paper_id}'.")
            doc_hash = f"meta_{hash(abstract_text) & 0xFFFFFFFF:08x}"
            source_mode = "abstract_only"
            all_chunks = [{
                "paper_id": cid,
                "arxiv_id": cid,
                "upload_id": None,
                "document_hash": doc_hash,
                "page_number": None,
                "section_name": "Abstract Only (PDF Unavailable)",
                "chunk_id": f"{cid}_abs_c0",
                "text": abstract_text,
                "source_type": "abstract_only",
            }]
        else:
            store = rag_engine.store.ensure_paper_indexed(cid)
            doc_hash = store["document_hash"]
            source_mode = store["source_mode"]
            all_chunks = store["chunks"]

        cache_key = self._summary_cache_key(cid, doc_hash, source_mode)
        if not force_refresh:
            with db_session() as conn:
                row = conn.execute(
                    "SELECT summary_json FROM summary_cache WHERE cache_key = ?", (cache_key,)
                ).fetchone()
                if row:
                    cached = json.loads(row["summary_json"])
                    if source_mode != "pdf_fulltext" or len(cached.get("sections", [])) >= 6:
                        cached["cached"] = True
                        cached["canonical_id"] = cid
                        cached["upload_id"] = meta.get("upload_id")
                        cm = cached.setdefault("paper_metadata", {})
                        cm["canonical_id"] = cid
                        cm["upload_id"] = meta.get("upload_id")
                        cm["is_uploaded"] = bool(meta.get("is_uploaded") or cid.startswith("upload_"))
                        if meta.get("affiliations"):
                            cm["affiliations"] = meta["affiliations"]
                        if meta.get("source_type"):
                            cm["source_type"] = meta["source_type"]
                        if meta.get("sources"):
                            cm["sources"] = meta["sources"]
                        cached["provider_telemetry"] = {
                            "status": "CACHED",
                            "provider_used": "cache",
                            "fallback_used": False,
                            "success": True,
                        }
                        cached["processing_time_ms"] = round((time.time() - t0) * 1000, 1)
                        return cached

        all_chunks = RAGEngine.validate_chunks_belong_to_selection(all_chunks, [cid])
        chunk_budget = 12500 if ai_engine.is_groq_configured() else 26000
        selected_chunks = _select_representative_chunks(all_chunks, max_chars=chunk_budget)
        evidence_block = _build_hierarchical_context(
            all_chunks=all_chunks,
            selected_chunks=selected_chunks,
            title=meta["title"],
            max_total_chars=chunk_budget,
        )

        is_uploaded = bool(meta.get("is_uploaded") or cid.startswith("upload_"))
        arxiv_date = meta.get("publication_date", "Year unavailable")
        author_year = format_author_year(meta.get("authors", ""), arxiv_date)
        canonical_arx = meta.get("arxiv_id") or ("" if cid.startswith("upload_") else cid)
        source_url = f"https://arxiv.org/abs/{canonical_arx}" if canonical_arx else None
        is_abstract_only = source_mode == "abstract_only"
        is_detected_survey = (not is_abstract_only) and _detect_survey_paper(meta["title"], all_chunks)

        if is_abstract_only:
            source_label = "Abstract-Based Summary (Full PDF Unavailable)"
            prompt = f"""Generate a strictly ABSTRACT-BASED summary for this paper using ONLY the metadata and abstract below. Full PDF text is NOT available.

Title: {meta['title']}
Authors: {meta.get('authors', 'Authors unavailable')}
Document ID: {cid}
Posting Date: {arxiv_date}
Source Availability: Abstract Metadata Only (Full PDF Unavailable)

=== AVAILABLE ABSTRACT TEXT ===
{evidence_block}

Return ONLY a valid JSON object matching this schema (use null or [] for ANY field not explicitly stated in the abstract — NEVER extrapolate methodology details, hyperparameters, limitations, or page numbers):
{{
  "study_profile": {{
    "study_type": "Experimental study | Survey / Review | System development (infer only if clear from abstract)",
    "authors_verified": "{meta.get('authors', 'Authors unavailable')}",
    "publication_dates": "{arxiv_date}",
    "research_task": "Task explicitly stated in abstract",
    "dataset_name": "Dataset named in abstract (or null)",
    "dataset_size": "Exact sample/image count if in abstract (or null)",
    "classes": "Number/types of classes if in abstract (or null)",
    "models_evaluated": ["Only models named in abstract (or [])"],
    "experimental_setup": "Only setup details explicitly stated in abstract (or null)",
    "metrics": "Only metrics named in abstract (or null)",
    "main_results_with_context": "Only numbers/results stated in abstract with exact dataset context (or null)",
    "limitations": "Only limitations explicitly stated in abstract (or null)"
  }},
  "executive_summary": "Concise 80-130 word synthesis strictly covering what the abstract states (goal, high-level method, and abstract-reported outcomes). Must NOT invent unstated methods or claim full-paper analysis.",
  "abstract_explanation": "Plain-language explanation defining technical concepts mentioned in the abstract without repeating Executive Summary sentences (or null).",
  "research_problem": ["Problem explicitly stated in abstract (or [])"],
  "research_objectives": ["Objective explicitly stated in abstract (or [])"],
  "models_and_algorithms": [
    {{"name": "Model explicitly named in abstract", "purpose": "Role stated in abstract", "why_used": "Rationale if stated"}}
  ],
  "dataset_description": ["Dataset name/size/classes if explicitly stated in abstract (or [])"],
  "experimental_results": ["Exact abstract-reported metric/outcome with context (or [])"],
  "key_contributions": ["Contribution stated in abstract (or [])"],
  "overall_conclusion": "Concluding takeaway explicitly stated in abstract (or null)",
  "citations": []
}}

CRITICAL RULES:
- Leave citations as [] because full PDF page mapping is unavailable.
- Never claim full-paper verification or invent experimental setup, training splits, architecture layers, or limitations not written in the abstract."""
        else:
            source_label = "Full-Paper Summary (PDF Text Verified)"
            survey_hint = (
                "IMPORTANT CLASSIFICATION NOTICE: Page 1/document markers identify this paper as a Survey / Literature Review. "
                "Set `study_type` to 'Survey / Literature Review'. Treat ALL numerical accuracies/metrics in the text as secondary-source results reported by cited prior studies—NEVER attribute them as primary experiments conducted by these authors.\n"
                if is_detected_survey
                else ""
            )
            prompt = f"""Analyze this scientific paper thoroughly using ONLY the verified PDF excerpts below.
{survey_hint}
Title: {meta['title']}
Catalog Authors: {meta.get('authors', 'Authors unavailable')}
arXiv / Catalog Date: {arxiv_date}
Document ID: {cid}
Source Type: {"Original Uploaded PDF" if is_uploaded else "Full PDF Extracted"}

=== VERIFIED PDF EXCERPTS (INCLUDING LATE TABLES, CONFUSION MATRICES & CONCLUSIONS) ===
{evidence_block}

Return ONLY a valid JSON object matching this exact schema. Populate `executive_summary` and ALL 14 body sections (`research_background` through `technical_terms`), plus `citations` and `study_profile`, using concrete evidence from the excerpts. Keep the ENTIRE JSON compact (under 7,000 characters: 2-3 crisp bullets of <=28 words per list section, 2-3 sentences per prose section, max 4 citations) so all sections fit cleanly without truncation.
CRITICAL ACADEMIC RULES:
- Never equate F1 score with accuracy: if metrics appear, define F1 = 2*(Precision*Recall)/(Precision+Recall) as the harmonic mean of precision and recall, and explain accuracy, precision, recall, and F1 separately.
- Separate internal/controlled benchmark evaluations from external/real-world evaluations whenever both appear, and note any data-leakage precautions or subset restrictions explicitly reported by the authors.
- Never conflate pretrained checkpoint identifiers (e.g., `facebook/bart-large-cnn` trained on CNN/DailyMail news text) with unrelated neural architectures (such as Convolutional Neural Networks) unless explicitly combined in the paper; preserve exact subject/class counts verbatim without inventing unprinted future-work claims.
- Distinguish author-reported findings from system interpretation (`[Interpretation]`). Never repeat identical sentences across sections:
{{
  "executive_summary": "Coherent 120-180 word high-level narrative covering the core research goal, study type, primary datasets/models, key quantitative outcomes with evaluation context (controlled vs external / abstract vs table), and main conclusion.",
  "research_background": "Detailed domain context, prior work motivation, and why the research problem matters WITHOUT repeating Executive Summary wording.",
  "research_problem": ["Specific technical or domain gap addressed by this work [Page X, Section Y]"],
  "research_objectives": ["Specific research objective stated in the paper"],
  "proposed_methodology": ["Detailed numbered workflow step explaining WHY each step is used, including data-leakage handling if reported"],
  "models_and_algorithms": [
    {{"name": "Exact model/architecture/tool name", "purpose": "What it does", "why_used": "Architectural role or transfer-learning vs scratch setup"}}
  ],
  "dataset_description": ["Exact dataset names, total image/sample counts, species/disease class counts, and color/grayscale/segmented modes"],
  "experimental_setup": "Train/test split ratios, image dimensions, epochs, transfer learning vs scratch, optimizers/hardware explicitly reported in text.",
  "architecture_and_workflow": "End-to-end training and evaluation workflow (preprocessing, representation variants, leakage prevention, and evaluation protocol).",
  "experimental_results": ["ALL key quantitative outcomes from text & tables with exact numbers, split/condition context, and [Page X, Section/Table] citations. Clearly distinguish controlled vs external/restricted results and primary vs cited survey results!"],
  "key_contributions": ["Concrete advantages and scientific/engineering contributions claimed by the authors"],
  "limitations": {{
    "author_reported": ["Limitations explicitly acknowledged by the authors in the source text"],
    "evidence_supported": ["Scope or generalization limitation directly observable from dataset/setup, prefixed with 'Interpretation:'"]
  }},
  "future_research_directions": ["Author-stated future scope and directions"],
  "overall_conclusion": "Complete concluding synthesis summarizing verified takeaways and real-world deployment readiness.",
  "technical_terms": ["Term: accurate plain-English definition (e.g., F1 = 2*(Precision*Recall)/(Precision+Recall), harmonic mean distinct from accuracy)"],
  "citations": [
    {{"claim": "Specific verified factual claim", "page_number": 1, "section_name": "Section or Table/Figure", "excerpt": "Short supporting phrase"}}
  ],
  "study_profile": {{
    "study_type": "{'Survey / Literature Review' if is_detected_survey else 'Experimental Study | Survey / Literature Review | System Development & Experimental Study'}",
    "authors_verified": "Exact author names/order as printed on Page 1",
    "publication_dates": "Conference/journal publication & year vs. arXiv date ({arxiv_date})",
    "research_task": "Exact prediction or classification task",
    "dataset_name": "Exact dataset name(s) used by THIS paper",
    "dataset_size": "Verified image/sample counts if reported (or null)",
    "classes": "Number and names/types of classes if reported (or null)",
    "models_evaluated": ["Models ACTUALLY trained/evaluated in THIS paper's own experiments"],
    "experimental_setup": "Train/val/test splits, epochs, image size, parameter counts, or hardware (or null)",
    "metrics": "Exact reported metrics",
    "main_results_with_context": "Exact numbers WITH context across ALL pages/tables (report any Abstract-vs-Table or train-vs-test differences)",
    "discrepancies_or_notes": "Any Abstract-vs-Table or controlled-vs-online gaps found in text (or null if none)",
    "limitations": "Source-supported limitations explicitly stated or observable in setup"
  }}
}}"""

        draft = ai_engine.generate_json(
            prompt=prompt,
            system_instruction="You are ResearchX, an academic analyst returning strictly source-faithful, table-verified structured JSON.",
            temperature=0.1,
            max_output_tokens=2200 if ai_engine.is_groq_configured() else 4096,
        )

        verified_raw, verification_meta = self._verify_and_correct_summary(
            cid=cid,
            doc_hash=doc_hash,
            meta=meta,
            chunks=all_chunks,
            evidence_block=evidence_block,
            draft=draft,
            source_mode=source_mode,
        )

        # Deterministic per-section hydration when full-PDF model returned study_profile fields without populating top-level keys
        if not is_abstract_only and isinstance(verified_raw.get("study_profile"), dict):
            sp = verified_raw["study_profile"]
            if not _is_meaningful(verified_raw.get("research_problem")) and _is_meaningful(sp.get("research_task")):
                verified_raw["research_problem"] = str(sp["research_task"]).strip()
            if not _is_meaningful(verified_raw.get("dataset_description")):
                ds_names = ", ".join(sp["dataset_name"]) if isinstance(sp.get("dataset_name"), list) else str(sp.get("dataset_name") or "")
                ds_desc = f"{ds_names} ({sp.get('dataset_size') or ''}; Classes: {sp.get('classes') or ''})".strip()
                if _is_meaningful(ds_names) or _is_meaningful(sp.get("dataset_size")):
                    verified_raw["dataset_description"] = ds_desc
            if not _is_meaningful(verified_raw.get("experimental_setup")) and _is_meaningful(sp.get("experimental_setup")):
                verified_raw["experimental_setup"] = str(sp["experimental_setup"]).strip()
            if not _is_meaningful(verified_raw.get("architecture_and_workflow")) and _is_meaningful(sp.get("experimental_setup")):
                verified_raw["architecture_and_workflow"] = str(sp["experimental_setup"]).strip()
            if not _is_meaningful(verified_raw.get("models_and_algorithms")) and isinstance(sp.get("models_evaluated"), list) and sp["models_evaluated"]:
                verified_raw["models_and_algorithms"] = [
                    {"name": str(m).strip(), "purpose": "Evaluated architecture in study", "why_used": "Benchmarked in reported experiments"}
                    for m in sp["models_evaluated"]
                    if _is_meaningful(m)
                ]
            if not _is_meaningful(verified_raw.get("experimental_results")) and _is_meaningful(sp.get("main_results_with_context")):
                verified_raw["experimental_results"] = [str(sp["main_results_with_context"]).strip()]
            if not _is_meaningful(verified_raw.get("limitations")) and _is_meaningful(sp.get("limitations")):
                verified_raw["limitations"] = {
                    "author_reported": [str(sp["limitations"]).strip()],
                    "evidence_supported": [],
                }

        # Build dynamically numbered body sections (omitting unsupported sections cleanly)
        visible_sections: List[Dict[str, Any]] = []
        unavailable_sections: List[str] = []
        next_num = 1

        for key, base_title, kind in INDIVIDUAL_SECTION_DEFS:
            val = verified_raw.get(key)
            if kind == "models_table":
                valid_rows = [
                    m for m in (val if isinstance(val, list) else [])
                    if isinstance(m, dict) and _is_meaningful(m.get("name"))
                ]
                if valid_rows:
                    visible_sections.append({
                        "key": key,
                        "number": next_num,
                        "base_title": base_title,
                        "title": f"{next_num}. {base_title}",
                        "kind": kind,
                        "content": valid_rows,
                    })
                    next_num += 1
                else:
                    unavailable_sections.append(key)
            elif kind == "limitations":
                lim_dict = val if isinstance(val, dict) else {}
                cleaned_lim = {
                    "author_reported": _clean_list(lim_dict.get("author_reported")),
                    "evidence_supported": _clean_list(lim_dict.get("evidence_supported")),
                }
                if cleaned_lim["author_reported"] or cleaned_lim["evidence_supported"]:
                    visible_sections.append({
                        "key": key,
                        "number": next_num,
                        "base_title": base_title,
                        "title": f"{next_num}. {base_title}",
                        "kind": kind,
                        "content": cleaned_lim,
                    })
                    next_num += 1
                else:
                    unavailable_sections.append(key)
            elif kind in ("list", "ordered_list"):
                items = _clean_list(val)
                if items:
                    visible_sections.append({
                        "key": key,
                        "number": next_num,
                        "base_title": base_title,
                        "title": f"{next_num}. {base_title}",
                        "kind": kind,
                        "content": items,
                    })
                    next_num += 1
                else:
                    unavailable_sections.append(key)
            elif kind == "prose_or_list":
                if isinstance(val, list):
                    items = _clean_list(val)
                    if items:
                        visible_sections.append({
                            "key": key,
                            "number": next_num,
                            "base_title": base_title,
                            "title": f"{next_num}. {base_title}",
                            "kind": "list",
                            "content": items,
                        })
                        next_num += 1
                    else:
                        unavailable_sections.append(key)
                elif _is_meaningful(val):
                    visible_sections.append({
                        "key": key,
                        "number": next_num,
                        "base_title": base_title,
                        "title": f"{next_num}. {base_title}",
                        "kind": "prose",
                        "content": str(val).strip(),
                    })
                    next_num += 1
                else:
                    unavailable_sections.append(key)
            else:
                if _is_meaningful(val):
                    visible_sections.append({
                        "key": key,
                        "number": next_num,
                        "base_title": base_title,
                        "title": f"{next_num}. {base_title}",
                        "kind": "prose",
                        "content": str(val).strip(),
                    })
                    next_num += 1
                else:
                    unavailable_sections.append(key)

        citations_clean = verified_raw.get("citations") or []
        if not is_abstract_only and not citations_clean and selected_chunks:
            pg0 = next((ch["page_number"] for ch in selected_chunks if ch.get("page_number") is not None), 1)
            citations_clean = [{
                "claim": "Primary verified PDF excerpt",
                "page_number": pg0,
                "section_name": selected_chunks[0]["section_name"],
                "excerpt": selected_chunks[0]["text"][:180],
            }]

        exec_text = str(verified_raw.get("executive_summary") or meta.get("abstract") or "").strip()
        profile = verified_raw.get("study_profile") if isinstance(verified_raw.get("study_profile"), dict) else {}
        if is_detected_survey:
            profile["study_type"] = "Survey / Literature Review"

        tel = ai_engine.get_last_telemetry()
        used_model = (tel.get("model_name") or ai_engine.model_name or config.GEMINI_MODEL)
        result = {
            "paper_id": cid,
            "canonical_id": cid,
            "upload_id": meta.get("upload_id"),
            "document_hash": doc_hash,
            "source_mode": source_mode,
            "source_label": source_label,
            "page_citations_allowed": not is_abstract_only,
            "model_used": used_model,
            "provider_telemetry": tel,
            "cached": False,
            "processing_time_ms": round((time.time() - t0) * 1000, 1),
            "paper_metadata": {
                "title": meta["title"],
                "authors": profile.get("authors_verified") or meta.get("authors", "Authors not reported"),
                "affiliations": meta.get("affiliations", ""),
                "author_year": author_year,
                "paper_id": cid,
                "canonical_id": cid,
                "upload_id": meta.get("upload_id"),
                "arxiv_id": canonical_arx,
                "doi": meta.get("doi", ""),
                "is_uploaded": is_uploaded,
                "publication_year": meta.get("publication_year") or (arxiv_date[:4] if arxiv_date[:4].isdigit() else "Year unavailable"),
                "publication_date": arxiv_date,
                "publication_dates_detail": profile.get("publication_dates") or arxiv_date,
                "study_type": profile.get("study_type") or ("Abstract Only" if is_abstract_only else "Research Paper"),
                "category": meta.get("category") or meta.get("category_code", "Research"),
                "source_type": meta.get("source_type") or ("Original Uploaded PDF" if is_uploaded else ("Full PDF Text" if not is_abstract_only else "Abstract Only")),
                "extraction_status": meta.get("extraction_status") or ("fulltext_ready" if not is_abstract_only else "metadata_only"),
                "sources": meta.get("sources", []),
                "source_url": source_url,
                "pdf_url": f"/api/pdf/{cid}",
                "text_coverage": "Full PDF Text" if not is_abstract_only else "Abstract Only – PDF Unavailable",
            },
            "study_profile": profile,
            "executive_summary": exec_text,
            "sections": visible_sections,
            "unavailable_sections": unavailable_sections,
            "citations": citations_clean,
            "verification": verification_meta,
        }

        if len(visible_sections) >= 6 or is_abstract_only:
            with db_session() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO summary_cache
                    (cache_key, paper_id, document_hash, model_name, summary_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (cache_key, cid, doc_hash, config.GEMINI_MODEL, json.dumps(result), time.time()),
                )

        return result

    def _summarize_papers_concurrently(
        self, paper_ids: List[str], max_workers: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """
        Independently summarizes papers with bounded concurrency while preserving exact input order
        and separating successfully processed papers from failed papers.
        """
        results_by_id: Dict[str, Dict[str, Any]] = {}
        failed_by_id: Dict[str, str] = {}
        # Cap concurrency on Groq free-tier keys to prevent multi-paper burst TPM rate limits.
        eff_workers = max_workers if max_workers is not None else (2 if ai_engine.is_groq_configured() else 4)

        with ThreadPoolExecutor(max_workers=min(eff_workers, max(1, len(paper_ids)))) as pool:
            future_map = {pool.submit(self.summarize_paper, pid): pid for pid in paper_ids}
            for fut in as_completed(future_map):
                pid = future_map[fut]
                try:
                    results_by_id[pid] = fut.result()
                except GeminiAPIError:
                    raise
                except Exception as exc:
                    failed_by_id[pid] = str(exc)

        processed = [results_by_id[pid] for pid in paper_ids if pid in results_by_id]
        failed = [{"paper_id": pid, "reason": failed_by_id[pid]} for pid in paper_ids if pid in failed_by_id]
        return processed, failed

    # -----------------------------------------------------------------------
    # 2. LITERATURE REVIEW (Honest Classification, 12-Col Table, Verification)
    # -----------------------------------------------------------------------
    def _verify_and_correct_literature_review(
        self,
        query: str,
        processed: List[Dict[str, Any]],
        study_digests: List[str],
        comparison_table: List[Dict[str, Any]],
        draft: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Verifies attribution, paper IDs, dataset compatibility, non-ranking rules,
        survey vs. primary experiment separation, and discrepancies across selected studies.
        Performs up to ONE controlled regeneration if errors are detected.
        """
        allowed_ids = {p["paper_id"] for p in processed}
        allowed_base = {re.sub(r"v\d+$", "", pid) for pid in allowed_ids}
        digest_corpus = "\n".join(study_digests) + "\n" + json.dumps(comparison_table, ensure_ascii=False)
        text_blob = json.dumps(draft, ensure_ascii=False)

        issues: List[str] = []
        for fid in re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", text_blob):
            if re.sub(r"v\d+$", "", fid) not in allowed_base and fid not in digest_corpus:
                issues.append(f"Unselected or foreign paper ID '{fid}' appeared in literature review.")

        bad_nums = self._find_ungrounded_numbers(text_blob, digest_corpus)
        if bad_nums:
            issues.append(f"Ungrounded numeric values not in source summaries: {', '.join(bad_nums[:6])}")

        regenerated = False
        if not issues:
            try:
                ver = ai_engine.generate_json(
                    prompt=(
                        f"Topic: {query}\n"
                        f"=== VERIFIED SELECTED STUDY PROFILES ===\n" + "\n---\n".join(study_digests) + "\n\n"
                        f"=== VERIFIED 12-COLUMN TABLE ===\n{json.dumps(comparison_table, ensure_ascii=False)[:4000]}\n\n"
                        f"=== DRAFT LITERATURE REVIEW BODY ===\n{text_blob[:8000]}\n\n"
                        "Audit rigorously for:\n"
                        "1. Survey/Review papers NOT treated as primary experiments (no citing survey numbers as survey author's own test accuracy).\n"
                        "2. Differing datasets/tasks/class counts NOT ranked directly by raw accuracy.\n"
                        "3. In-paper discrepancies preserved cleanly (e.g. abstract vs table values, controlled vs online, conf vs arXiv date).\n"
                        "4. No generic boilerplate or repeated paragraphs across sections.\n"
                        "5. AI-inferred opportunities clearly separated from author claims.\n"
                        'Return JSON: {"verified": true/false, "unsupported_claims": ["issue if any"], "unsupported_sections": ["key"]}'
                    ),
                    system_instruction="You are a strict systematic review peer reviewer verifying factual attribution and non-ranking rules.",
                    temperature=0.05,
                    max_output_tokens=600,
                    prefer_fast=True,
                )
                flagged = _clean_list(ver.get("unsupported_claims"))
                omit_secs = [str(x).strip() for x in (ver.get("unsupported_sections") or []) if str(x).strip()]
                if ver.get("verified") is False and (flagged or omit_secs):
                    issues.extend(flagged)
                    draft["_flagged_omit_secs"] = omit_secs
            except Exception:
                pass

        final_body = dict(draft)
        if issues:
            regenerated = True
            draft_clean = {k: v for k, v in draft.items() if not str(k).startswith("_")}
            try:
                regen = ai_engine.generate_json(
                    prompt=(
                        f"Topic: {query}\n"
                        f"=== VERIFIED SELECTED STUDY PROFILES ===\n" + "\n---\n".join(d[:1100] if ai_engine.is_groq_configured() else d for d in study_digests) + "\n\n"
                        f"=== PREVIOUS DRAFT JSON ===\n{json.dumps(draft_clean, ensure_ascii=False)[:4500 if ai_engine.is_groq_configured() else 7500]}\n\n"
                        "Issues found in the previous draft:\n"
                        + "\n".join(f"- {x}" for x in issues[:6])
                        + "\n\nRepair ONLY the flagged issues and return the COMPLETE JSON object using the EXACT SAME schema keys "
                        "(preserve `executive_summary` and valid sections; set unsupported sections to null or [])."
                    ),
                    system_instruction="You are ResearchX, correcting a literature review while preserving verified schema fields.",
                    temperature=0.05,
                    max_output_tokens=4096,
                )
                if isinstance(regen, dict) and _is_meaningful(regen.get("executive_summary")) and _is_meaningful(regen.get("introduction")):
                    # Merge omitted non-flagged keys from draft_clean so trailing schema sections
                    # are never silently lost if regeneration omits them near token boundaries.
                    merged_body = dict(regen)
                    for orig_k, orig_v in draft_clean.items():
                        if orig_k not in merged_body:
                            merged_body[orig_k] = orig_v
                    final_body = merged_body
                    re_blob = json.dumps(final_body, ensure_ascii=False)
                    issues = self._find_ungrounded_numbers(re_blob, digest_corpus)
            except Exception:
                pass

        for k in final_body.pop("_flagged_omit_secs", []):
            if k in final_body:
                final_body[k] = None

        return final_body, {
            "status": "regenerated_and_verified" if regenerated and not issues else (
                "verified" if not issues else "verified_with_omissions"
            ),
            "verified_study_ids": sorted(allowed_ids),
            "regenerated": regenerated,
            "issues_detected": issues,
        }

    def generate_literature_review(
        self,
        query: str,
        paper_ids: Optional[List[str]] = None,
        top_k: int = 5,
        force_refresh: bool = False,
        search_log: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates a factual, non-repetitive literature review strictly covering the
        selected papers. Honest classification:
        - 'Selected-Paper Literature Review' unless explicit multi-database PRISMA
          `search_log` metadata (databases, dates, screening rules) is supplied.
        """
        t0 = time.time()
        explicit_ids = [DocumentVectorStore._normalize_id(p) for p in (paper_ids or []) if p and str(p).strip()]
        if explicit_ids:
            clean_ids = list(dict.fromkeys(explicit_ids))[:20]
        else:
            search_res = retrieval_engine.hybrid_search(query, top_k=top_k)
            clean_ids = list(dict.fromkeys(
                DocumentVectorStore._normalize_id(item["clean_id"])
                for item in search_res.get("results", [])
            ))[:top_k]

        if not clean_ids:
            raise ValueError(f"No selected or retrieved papers available to generate a literature review for '{query}'.")

        has_systematic_log = bool(
            isinstance(search_log, dict)
            and search_log.get("databases")
            and search_log.get("screening_rules")
        )
        review_type = "Systematic Literature Review" if has_systematic_log else "Selected-Paper Literature Review"

        cache_key = self._lit_cache_key(query, clean_ids, review_type)
        if not force_refresh:
            with db_session() as conn:
                row = conn.execute(
                    "SELECT review_json FROM literature_cache WHERE cache_key = ?", (cache_key,)
                ).fetchone()
                if row:
                    cached = json.loads(row["review_json"])
                    cached["cached"] = True
                    cached["provider_telemetry"] = {
                        "status": "CACHED",
                        "provider_used": "cache",
                        "fallback_used": False,
                        "success": True,
                    }
                    cached["processing_time_ms"] = round((time.time() - t0) * 1000, 1)
                    return cached

        processed, failed = self._summarize_papers_concurrently(clean_ids)
        if not processed:
            raise ValueError("Failed to process any of the selected papers for the literature review.")

        comparison_table = []
        individual_studies = []
        references = []
        study_digests = []

        for p in processed:
            meta = p["paper_metadata"]
            prof = p.get("study_profile") or {}
            sec_map = {s["key"]: s["content"] for s in p["sections"]}
            pid = p["paper_id"]
            is_up = bool(meta.get("is_uploaded"))
            arxiv_year = meta["publication_date"][:4] if meta["publication_date"][:4].isdigit() else "n.d."
            pub_dates_str = prof.get("publication_dates") or arxiv_year
            study_type = prof.get("study_type") or meta.get("study_type") or "Research Study"
            is_survey = any(w in study_type.lower() for w in ("survey", "review"))

            problem_list = sec_map.get("research_problem") or []
            models_tbl = sec_map.get("models_and_algorithms") or []
            models_list = prof.get("models_evaluated") or [m.get("name", "") for m in models_tbl if m.get("name")]
            models_str = ", ".join(str(x) for x in models_list if x) or "Unavailable in inspected source"

            method_steps = sec_map.get("proposed_methodology") or []
            dataset_desc = sec_map.get("dataset_description") or []
            setup_list = sec_map.get("experimental_setup") or []
            metrics_list = sec_map.get("evaluation_metrics") or []
            results_list = sec_map.get("experimental_results") or []
            lim_obj = sec_map.get("limitations") or {}
            lim_items = (lim_obj.get("author_reported") if isinstance(lim_obj, dict) else []) or []

            dataset_val = prof.get("dataset_name") or (dataset_desc[0] if dataset_desc else None)
            if is_survey and not dataset_val:
                dataset_val = "None primary (synthesizes cited external studies)"
            elif not dataset_val:
                dataset_val = "Unavailable in inspected source"

            size_val = prof.get("dataset_size") or ("N/A (Survey)" if is_survey else "Unavailable in inspected source")
            classes_val = prof.get("classes") or ("N/A (Survey)" if is_survey else "Unavailable in inspected source")
            setup_val = prof.get("experimental_setup") or ("; ".join(setup_list[:2]) if setup_list else (
                "Literature survey protocol (no independent experiment)" if is_survey else "Unavailable in inspected source"
            ))
            metrics_val = prof.get("metrics") or (", ".join(metrics_list[:4]) if metrics_list else "Unavailable in inspected source")
            main_res_val = prof.get("main_results_with_context") or (results_list[0] if results_list else "Unavailable in inspected source")
            limits_val = prof.get("limitations") or (lim_items[0] if lim_items else "Unavailable in inspected source")
            task_val = prof.get("research_task") or (problem_list[0] if problem_list else "Plant disease analysis")

            source_tag = "Uploaded PDF" if is_up else f"arXiv:{pid}"
            comparison_table.append({
                "paper": f"{meta['title']} ({source_tag})",
                "paper_id": pid,
                "is_uploaded": is_up,
                "year": str(pub_dates_str),
                "study_type": study_type,
                "research_task": str(task_val),
                "dataset": str(dataset_val),
                "dataset_size": str(size_val),
                "classes": str(classes_val),
                "models": models_str,
                "experimental_setup": str(setup_val),
                "metrics": str(metrics_val),
                "main_results": str(main_res_val),
                "limitations": str(limits_val),
            })

            # Structured non-overlapping Individual Study Analysis (Problem, Method, Dataset/Setup, Results & Context, Limitations)
            individual_studies.append({
                "paper_id": pid,
                "is_uploaded": is_up,
                "source_mode": p["source_mode"],
                "source_label": p["source_label"],
                "study_type": study_type,
                "title": meta["title"],
                "authors": meta["authors"],
                "author_year": meta["author_year"],
                "publication_dates": str(pub_dates_str),
                "source_url": meta.get("source_url"),
                "research_problem": problem_list[:2] or [str(task_val)],
                "methodology": method_steps[:4] or ([prof.get("experimental_setup")] if prof.get("experimental_setup") else []),
                "dataset_and_setup": f"Dataset: {dataset_val} | Size: {size_val} | Classes: {classes_val} | Setup: {setup_val}",
                "models": models_str,
                "experiments_and_results": results_list[:4] or [str(main_res_val)],
                "discrepancies": prof.get("discrepancies_or_notes"),
                "limitations": lim_items[:3] or ([str(limits_val)] if limits_val != "Unavailable in inspected source" else []),
            })

            ref_link = meta.get("source_url") or "Uploaded PDF (local session document)"
            references.append({
                "paper_id": pid,
                "is_uploaded": is_up,
                "citation": f"{meta['authors']} ({pub_dates_str}). {meta['title']}. [{source_tag}] {ref_link}",
                "url": meta.get("source_url"),
            })

            study_digests.append(
                f"ID: {pid} | Source Mode: {p['source_mode']} | Study Type: {study_type} | Dates: {pub_dates_str}\n"
                f"Authors: {meta['authors']} | Title: {meta['title']}\n"
                f"Task: {task_val} | Dataset: {dataset_val} | Size: {size_val} | Classes: {classes_val}\n"
                f"Models: {models_str}\n"
                f"Setup: {setup_val} | Metrics: {metrics_val}\n"
                f"Results & Context: {main_res_val}\n"
                f"Discrepancies/Notes: {prof.get('discrepancies_or_notes')}\n"
                f"Author Limitations: {limits_val}"
            )

        study_type_counts: Dict[str, int] = {}
        for row in comparison_table:
            st = str(row.get("study_type") or "Experimental Study").strip()
            study_type_counts[st] = study_type_counts.get(st, 0) + 1
        counts_summary = ", ".join(f"{k}: {v}" for k, v in study_type_counts.items())

        methodology_fact_str = (
            f"Recorded search protocol: {json.dumps(search_log)} | Verified Study-Type Counts: {counts_summary}"
            if has_systematic_log
            else f"User-selected {len(processed)} paper(s) retrieved in ResearchX on '{query}' "
                 f"({sum(1 for x in processed if x['paper_metadata'].get('is_uploaded'))} uploaded PDF, "
                 f"{sum(1 for x in processed if not x['paper_metadata'].get('is_uploaded'))} catalog papers; {len(failed)} excluded/failed). "
                 f"Verified Study-Type Counts: {counts_summary}. "
                 "No multi-database systematic screening protocol or external exclusion counts were recorded."
        )

        per_digest_cap = 950 if len(study_digests) > 4 else 1050
        digests_str = chr(10).join("---" + chr(10) + (d[:per_digest_cap] if ai_engine.is_groq_configured() and len(study_digests) > 3 else d) for d in study_digests)
        prompt = f"""Write a rigorous, evidence-grounded {review_type} on '{query}' covering ONLY these {len(processed)} verified studies:

{digests_str}

Selection record: {methodology_fact_str}

STRICT ACADEMIC SYNTHESIS RULES (MANDATORY):
1. Study-Type Consistency: Use the EXACT verified study-type counts ({counts_summary}). NEVER treat a Survey / Literature Review as a primary experimental study, and keep primary experimental findings separate from secondary metrics quoted by a survey.
2. Source Percentages & Discrepancies: Report source numbers and percentages verbatim without silent alteration; if any study reports arithmetic discrepancies or abstract-vs-table gaps, preserve both values and note the discrepancy explicitly.
3. Metric Split Separation: Label training, validation, test, and external-test metrics separately. NEVER compare training accuracy directly against independent test accuracy or controlled benchmarks against external evaluations as equivalent.
4. Resource/Latency Claims: Distinguish author-stated targets or design thresholds from actual measured runtime benchmarks and hardware conditions. Never interpret lower loss, perplexity, MAE/RMSE, or inference latency as worse performance, never convert negative reinforcement-learning rewards into percentage cost reductions, and never assign discrete class counts to continuous/unlabeled corpora.
5. No Unverified Generalizations: Never assume shared transfer-learning backbones, pretraining sources, or optimizers across studies unless each individual paper explicitly confirms them. Distinguish original conference/journal publication years from later arXiv upload dates.
6. Cross-Paper Synthesis & Evidence-Backed Gaps: Synthesize methodological evolution, dataset acquisition differences, accuracy-vs-efficiency trade-offs, and cite supporting Paper IDs for every research gap (explaining why unresolved, why it matters, and a realistic direction).

Return ONLY a valid JSON object matching this exact schema (escape any internal double quotes or use single quotes; set null or [] when evidence across these studies is insufficient; NEVER invent external papers, screening numbers, or false cross-dataset rankings):
{{
  "review_scope": "Short 1-2 sentence scope statement clearly specifying that this {review_type} analyzes {len(processed)} selected papers without inventing an unperformed multi-database systematic screening protocol.",
  "executive_summary": "Academic abstract/synthesis paragraph stating the exact verified study-type counts ({counts_summary}), overarching goal, methodological evolution, split-aware empirical contexts, and central limitations.",
  "introduction": "Academic introduction framing '{query}' and the scientific/clinical/agronomic need.",
  "research_background": "Cross-paper domain background explaining how prior techniques evolved across these studies.",
  "research_problem": "Specific technical challenges, domain-shift bottlenecks, and dataset constraints motivating these papers.",
  "thematic_analysis": "Cross-study thematic synthesis comparing shared ideas, dataset conditions, and recurring findings across all {len(processed)} papers.",
  "methodological_comparison": "Compare methodologies across the studies explaining why authors chose different architectures, preprocessing, and evaluation protocols.",
  "dataset_and_experimental_setup_comparison": "Compare exact datasets, sample counts, class counts, splits, and acquisition setups (flagging any source discrepancies verbatim). Note surveys lack primary experimental datasets.",
  "models_and_techniques_comparison": "Compare specific neural/ML models, feature extractors, and stated vs measured parameter/latency trade-offs.",
  "experimental_results_comparison": "Interpret similarities, training-vs-test distinctions, controlled-vs-external domain shifts, and contradictory findings WITHOUT ranking incomparable datasets.",
  "strengths_and_limitations_synthesis": "Joint synthesis of demonstrated strengths vs. author-reported and evidence-supported limitations.",
  "research_gaps": ["[Supporting Paper IDs] Gap description — why unresolved, why it matters, and realistic direction"],
  "emerging_trends": ["Emerging architectural, lightweight edge, or domain-adaptation patterns visible across the studies"],
  "future_research_directions": ["Concrete future directions grounded in the papers"],
  "conclusion": "Definitive scholarly conclusion synthesizing only verified findings from the {len(processed)} studies."
}}"""

        draft_body = ai_engine.generate_json(
            prompt=prompt,
            system_instruction="You are ResearchX, an academic review author strictly enforcing attribution, non-ranking across differing datasets, and source verification.",
            temperature=0.1,
            max_output_tokens=2600 if ai_engine.is_groq_configured() else 4096,
        )

        body, lit_verification = self._verify_and_correct_literature_review(
            query=query,
            processed=processed,
            study_digests=study_digests,
            comparison_table=comparison_table,
            draft=draft_body,
        )

        # Ordered candidate body sections covering all 17 academic literature survey sections
        candidate_defs = [
            ("introduction", "Introduction", "prose", body.get("introduction")),
            ("research_background", "Research Background", "prose", body.get("research_background")),
            ("research_problem", "Research Problem", "prose", body.get("research_problem")),
            ("individual_study_analysis", "Review of Existing Research", "studies", individual_studies),
            ("thematic_analysis", "Thematic Analysis", "prose", body.get("thematic_analysis")),
            ("methodological_comparison", "Comparison of Research Methodologies", "prose", body.get("methodological_comparison")),
            ("dataset_and_experimental_setup_comparison", "Comparison of Datasets", "prose", body.get("dataset_and_experimental_setup_comparison")),
            ("models_and_techniques_comparison", "Comparison of Models and Techniques", "prose", body.get("models_and_techniques_comparison")),
            ("comparative_study_table", "Comparative Study Table", "comparison_table", comparison_table),
            ("experimental_results_comparison", "Comparative Results", "prose", body.get("experimental_results_comparison")),
            ("strengths_and_limitations_synthesis", "Strengths and Limitations", "prose", body.get("strengths_and_limitations_synthesis")),
            ("research_gaps", "Research Gaps", "list", body.get("research_gaps")),
            ("emerging_trends", "Emerging Trends", "list", body.get("emerging_trends")),
            ("future_research_directions", "Future Research Directions", "list", body.get("future_research_directions")),
            ("conclusion", "Conclusion", "prose", body.get("conclusion")),
            ("references", "References", "references", references),
        ]

        def _format_prose_value(val: Any) -> Optional[str]:
            """Converts nested LLM dict/list section payloads cleanly into academic prose rather than Python repr strings."""
            if isinstance(val, str):
                return val.strip() if _is_meaningful(val) else None
            if isinstance(val, list):
                parts = [_format_prose_value(x) for x in val]
                joined = " ".join(p for p in parts if p)
                return joined if _is_meaningful(joined) else None
            if isinstance(val, dict):
                sentences: List[str] = []
                for dk, dv in val.items():
                    label = str(dk).replace("_", " ").strip().capitalize()
                    if isinstance(dv, list):
                        for item in dv:
                            if isinstance(item, dict):
                                desc = "; ".join(
                                    f"{str(sk).replace('_', ' ')}: {sv}"
                                    for sk, sv in item.items()
                                    if _is_meaningful(sv)
                                )
                                if desc:
                                    sentences.append(f"{label}: {desc}.")
                            else:
                                sub_txt = _format_prose_value(item)
                                if sub_txt:
                                    sentences.append(f"{label}: {sub_txt}.")
                    elif isinstance(dv, dict):
                        sub_txt = _format_prose_value(dv)
                        if sub_txt:
                            sentences.append(f"{label}: {sub_txt}")
                    elif _is_meaningful(dv):
                        sentences.append(f"{label}: {str(dv).strip()}.")
                joined = " ".join(sentences).strip()
                return joined if _is_meaningful(joined) else None
            s = str(val or "").strip()
            return s if _is_meaningful(s) else None

        sections_dynamic: List[Dict[str, Any]] = []
        unavailable_sections: List[str] = []
        next_num = 1

        for key, base_title, kind, raw_val in candidate_defs:
            accepted_val = None
            if kind == "prose":
                accepted_val = _format_prose_value(raw_val)
            elif kind == "list":
                items = _clean_list(raw_val)
                if items:
                    accepted_val = items
            elif kind in ("studies", "comparison_table", "references"):
                if raw_val:
                    accepted_val = raw_val

            if accepted_val is not None:
                sections_dynamic.append({
                    "key": key,
                    "number": next_num,
                    "base_title": base_title,
                    "title": f"{next_num}. {base_title}",
                    "kind": kind,
                    "content": accepted_val,
                })
                next_num += 1
            else:
                unavailable_sections.append(key)

        lit_tel = ai_engine.get_last_telemetry()
        lit_model = (lit_tel.get("model_name") or ai_engine.model_name or config.GEMINI_MODEL)
        result = {
            "topic": query,
            "review_type": review_type,
            "title": f"{review_type}: {query.strip()}",
            "review_scope": str(body.get("review_scope") or f"{review_type} analyzing {len(processed)} selected papers.").strip(),
            "generated_date": time.strftime("%Y-%m-%d"),
            "model_used": lit_model,
            "provider_telemetry": lit_tel,
            "cached": False,
            "processing_time_ms": round((time.time() - t0) * 1000, 1),
            "selected_paper_ids": clean_ids,
            "papers_reviewed_count": len(processed),
            "papers_failed_count": len(failed),
            "study_type_counts": study_type_counts,
            "executive_summary": str(body.get("executive_summary") or "").strip(),
            "comparison_table": comparison_table,
            "sections": sections_dynamic,
            "unavailable_sections": unavailable_sections,
            "verification": lit_verification,
        }

        with db_session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO literature_cache
                (cache_key, topic, paper_ids_json, model_name, review_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cache_key, query, json.dumps(clean_ids), config.GEMINI_MODEL, json.dumps(result), time.time()),
            )

        return result

    @staticmethod
    def export_literature_review_markdown(review: Dict[str, Any]) -> str:
        """Converts structured dynamically-numbered literature review JSON into clean Markdown with full parity."""
        lines = [
            f"# {review['title']}",
            f"**Generated:** {review['generated_date']} | **Review Type:** {review.get('review_type', 'Selected-Paper Literature Review')} | **Studies Reviewed:** {review['papers_reviewed_count']}",
            "",
            review.get("review_scope", ""),
            "",
            "## Executive Summary",
            str(review.get("executive_summary") or ""),
            "",
        ]
        for sec in review["sections"]:
            lines.append(f"## {sec['title']}")
            kind = sec["kind"]
            content = sec["content"]
            if kind == "prose":
                lines.append(str(content))
            elif kind == "list":
                lines.extend([f"- {item}" for item in content])
            elif kind == "studies":
                for st in content:
                    tag = "Uploaded PDF" if st.get("is_uploaded") else f"arXiv:{st['paper_id']}"
                    lines.append(f"### {st['title']} ({st['publication_dates']}) [{tag} | {st.get('study_type', '')}]")
                    lines.append(f"- **Research Problem:** {'; '.join(st.get('research_problem') or [])}")
                    if st.get("methodology"):
                        lines.append(f"- **Methodology:** {'; '.join(st['methodology'])}")
                    lines.append(f"- **Dataset & Setup:** {st.get('dataset_and_setup', '')}")
                    lines.append(f"- **Models:** {st.get('models', '')}")
                    lines.append(f"- **Experimental Results:** {'; '.join(st.get('experiments_and_results') or [])}")
                    if st.get("discrepancies"):
                        lines.append(f"- **Source Notes / Discrepancies:** {st['discrepancies']}")
                    if st.get("limitations"):
                        lines.append(f"- **Limitations:** {'; '.join(st['limitations'])}")
                    lines.append("")
            elif kind == "comparison_table":
                lines.extend([
                    "| Paper | Year | Study Type | Research Task | Dataset | Dataset Size | Classes | Models | Experimental Setup | Metrics | Main Results | Limitations |",
                    "|---|---|---|---|---|---|---|---|---|---|---|---|",
                ])
                for row in content:
                    vals = [
                        row.get("paper"), row.get("year"), row.get("study_type"),
                        row.get("research_task"), row.get("dataset"), row.get("dataset_size"),
                        row.get("classes"), row.get("models"), row.get("experimental_setup"),
                        row.get("metrics"), row.get("main_results"), row.get("limitations"),
                    ]
                    lines.append("| " + " | ".join(str(v or "").replace("|", "/").replace("\n", " ")[:140] for v in vals) + " |")
            elif kind == "references":
                lines.extend([f"- {r['citation']}" for r in content])
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def export_literature_review_pdf(review: Dict[str, Any]) -> Path:
        """
        Generates a clean ReportLab PDF with Portrait & Landscape PageTemplates so
        the complete 12-column Comparative Study Table wraps cleanly without clipping
        while matching the webpage and Markdown content identically.
        """
        safe_slug = "".join(c if c.isalnum() else "_" for c in review["topic"])[:40]
        pdf_path = config.GENERATED_DIR / f"Literature_Review_{safe_slug}_{int(time.time())}.pdf"

        port_w, port_h = letter
        land_w, land_h = landscape(letter)
        margin = 40
        bottom_margin = 48

        doc = BaseDocTemplate(str(pdf_path), pagesize=letter)
        portrait_frame = Frame(margin, bottom_margin, port_w - 2 * margin, port_h - 90, id="portrait_frame")
        landscape_frame = Frame(margin, bottom_margin, land_w - 2 * margin, land_h - 90, id="landscape_frame")
        doc.addPageTemplates([
            PageTemplate(id="Portrait", frames=[portrait_frame], pagesize=letter),
            PageTemplate(id="Landscape", frames=[landscape_frame], pagesize=landscape(letter)),
        ])

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("RXTitle", parent=styles["Title"], fontSize=19, leading=25, textColor=colors.HexColor("#0c1a3a"), spaceAfter=12)
        h2_style = ParagraphStyle("RXH2", parent=styles["Heading2"], fontSize=11.5, leading=15, textColor=colors.HexColor("#10204a"), spaceBefore=10, spaceAfter=4)
        body_style = ParagraphStyle("RXBody", parent=styles["Normal"], fontSize=9.2, leading=13.2, textColor=colors.HexColor("#1e293b"), spaceAfter=4)
        cell_style = ParagraphStyle("RXCell", parent=styles["Normal"], fontSize=6.4, leading=8.4, wordWrap="CJK")
        hdr_cell_style = ParagraphStyle("RXHdrCell", parent=styles["Normal"], fontSize=6.6, leading=8.6, textColor=colors.white, wordWrap="CJK")

        def _esc(text: Any) -> str:
            """Strips simple Markdown markers and escapes XML entities for ReportLab Paragraphs."""
            s = str(text or "").replace("**", "").replace("### ", "").replace("## ", "")
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        elements = [
            Spacer(1, 50),
            Paragraph("ResearchX Academic Literature Review", ParagraphStyle("Sub", parent=body_style, textColor=colors.HexColor("#1d6ef5"), fontSize=11)),
            Spacer(1, 8),
            Paragraph(_esc(review["title"]), title_style),
            Paragraph(_esc(review.get("review_scope", "")), body_style),
            Spacer(1, 8),
            Paragraph(f"<b>Topic:</b> {_esc(review['topic'])}", body_style),
            Paragraph(f"<b>Review Classification:</b> {_esc(review.get('review_type', 'Selected-Paper Literature Review'))}", body_style),
            Paragraph(f"<b>Generated Date:</b> {_esc(review['generated_date'])}", body_style),
            Paragraph(f"<b>Studies Reviewed:</b> {review['papers_reviewed_count']}", body_style),
            Spacer(1, 14),
            Paragraph("Executive Summary", h2_style),
            Paragraph(_esc(review.get("executive_summary", "")), body_style),
            PageBreak(),
        ]

        for sec in review["sections"]:
            kind = sec["kind"]
            content = sec["content"]
            if kind == "comparison_table":
                # Switch cleanly to Landscape page for crisp 12-column wrapped comparison matrix
                elements.append(NextPageTemplate("Landscape"))
                elements.append(PageBreak())
                elements.append(Paragraph(_esc(sec["title"]), h2_style))
                cols = [
                    "Paper", "Year", "Study Type", "Research Task", "Dataset",
                    "Dataset Size", "Classes", "Models", "Experimental Setup",
                    "Metrics", "Main Results", "Limitations",
                ]
                tdata = [[Paragraph(f"<b>{c}</b>", hdr_cell_style) for c in cols]]
                for r in content[:20]:
                    tdata.append([
                        Paragraph(_esc(str(r.get("paper", ""))[:90]), cell_style),
                        Paragraph(_esc(str(r.get("year", ""))[:35]), cell_style),
                        Paragraph(_esc(str(r.get("study_type", ""))[:40]), cell_style),
                        Paragraph(_esc(str(r.get("research_task", ""))[:85]), cell_style),
                        Paragraph(_esc(str(r.get("dataset", ""))[:75]), cell_style),
                        Paragraph(_esc(str(r.get("dataset_size", ""))[:60]), cell_style),
                        Paragraph(_esc(str(r.get("classes", ""))[:60]), cell_style),
                        Paragraph(_esc(str(r.get("models", ""))[:95]), cell_style),
                        Paragraph(_esc(str(r.get("experimental_setup", ""))[:85]), cell_style),
                        Paragraph(_esc(str(r.get("metrics", ""))[:65]), cell_style),
                        Paragraph(_esc(str(r.get("main_results", ""))[:135]), cell_style),
                        Paragraph(_esc(str(r.get("limitations", ""))[:100]), cell_style),
                    ])
                # Usable landscape width = 792 - 80 = 712 pt
                col_w = [76, 40, 44, 62, 56, 48, 46, 68, 62, 48, 92, 70]
                tbl = Table(tdata, colWidths=col_w, repeatRows=1)
                tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c1a3a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fbff")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ]))
                elements.append(tbl)
                elements.append(NextPageTemplate("Portrait"))
                elements.append(PageBreak())
                continue

            elements.append(Paragraph(_esc(sec["title"]), h2_style))
            if kind == "prose":
                elements.append(Paragraph(_esc(content), body_style))
            elif kind == "list":
                for item in content:
                    elements.append(Paragraph(f"&bull; {_esc(item)}", body_style))
            elif kind == "studies":
                for st in content:
                    tag = "Uploaded PDF" if st.get("is_uploaded") else f"arXiv:{st['paper_id']}"
                    elements.append(Paragraph(f"<b>{_esc(st['title'])}</b> ({_esc(st['publication_dates'])}) [{_esc(tag)} | {_esc(st.get('study_type', ''))}]", body_style))
                    elements.append(Paragraph(f"<b>Problem:</b> {_esc('; '.join(st.get('research_problem') or []))}", body_style))
                    if st.get("methodology"):
                        elements.append(Paragraph(f"<b>Method:</b> {_esc('; '.join(st['methodology']))}", body_style))
                    elements.append(Paragraph(f"<b>Dataset &amp; Setup:</b> {_esc(st.get('dataset_and_setup', ''))}", body_style))
                    elements.append(Paragraph(f"<b>Models:</b> {_esc(st.get('models', ''))}", body_style))
                    elements.append(Paragraph(f"<b>Results:</b> {_esc('; '.join(st.get('experiments_and_results') or []))}", body_style))
                    if st.get("discrepancies"):
                        elements.append(Paragraph(f"<b>Source Notes:</b> {_esc(st['discrepancies'])}", body_style))
                    if st.get("limitations"):
                        elements.append(Paragraph(f"<b>Limitations:</b> {_esc('; '.join(st['limitations']))}", body_style))
                    elements.append(Spacer(1, 5))
            elif kind == "references":
                for r in content:
                    elements.append(Paragraph(f"&bull; {_esc(r['citation'])}", body_style))

        doc.build(elements, canvasmaker=NumberedCanvas)
        return pdf_path


analysis_service = AnalysisService()
