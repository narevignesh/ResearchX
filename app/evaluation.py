"""
ResearchX Standalone CLI Evaluation & PDF Report Generator.

Evaluates genuine dataset quality, retrieval performance (BM25 vs. Hybrid),
summary quality, RAG isolation & chat quality, literature review quality,
system performance, and automated pytest test results.

Honesty guarantee:
- Missing benchmark files or unexecuted checks are explicitly reported as "Not Evaluated".
- Ground-truth benchmark IDs are verified against SQLite (`data/researchx.db`) before scoring.
- Never fabricates metrics, scores, or test counts.

Usage:
    python -m app.evaluation --export-pdf
    python -m app.evaluation --export-pdf --skip-llm
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app import config
from app.ai_engine import ai_engine
from app.database import db_session
from app.dataset import clean_arxiv_id, dataset_manager
from app.rag import DocumentIsolationError, rag_engine
from app.retrieval import retrieval_engine


def _base_id(paper_id: str) -> str:
    return re.sub(r"v\d+$", "", clean_arxiv_id(paper_id or ""))


def _dcg_at_k(rels: List[int], k: int) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]) if r > 0)


def _compute_ranking_metrics(
    ranked_ids: List[str],
    relevant_set: set,
    ks: Tuple[int, ...] = (5, 10),
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    rels = [1 if pid in relevant_set else 0 for pid in ranked_ids]
    # MRR over retrieved list
    out["mrr"] = next((1.0 / (i + 1) for i, r in enumerate(rels) if r == 1), 0.0)

    for k in ks:
        top_rels = rels[:k]
        hits = sum(top_rels)
        denom_p = max(min(k, len(ranked_ids)), 1) if ranked_ids else k
        prec = hits / denom_p if ranked_ids else 0.0
        rec = hits / len(relevant_set) if relevant_set else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ideal_rels = [1] * min(len(relevant_set), k)
        idcg = _dcg_at_k(ideal_rels, k)
        ndcg = (_dcg_at_k(top_rels, k) / idcg) if idcg > 0 else 0.0
        out[f"p@{k}"] = prec
        out[f"r@{k}"] = rec
        out[f"f1@{k}"] = f1
        out[f"ndcg@{k}"] = ndcg
    return out


class EvaluationService:
    """Standalone backend evaluation runner and ReportLab PDF exporter."""

    def __init__(self, benchmark_path: Optional[Path] = None):
        self.benchmark_path = benchmark_path or (config.GENERATED_DIR / "retrieval_benchmark.json")
        self.qa_benchmark_path = config.GENERATED_DIR / "qa_benchmark.json"
        self.summary_benchmark_path = config.GENERATED_DIR / "summary_benchmark.json"

    def evaluate_dataset_quality(self) -> Dict[str, Any]:
        """Section A: Actual dataset & vector index statistics."""
        stats = dataset_manager.get_dataset_stats()
        stats["status"] = "Evaluated"
        return stats

    def _load_db_verified_retrieval_queries(self, max_queries: int = 25) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        if not self.benchmark_path.exists():
            return [], f"Benchmark file missing: {self.benchmark_path.name}"
        try:
            raw = json.loads(self.benchmark_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [], f"Failed to parse benchmark file: {exc}"

        all_ids = sorted({_base_id(pid) for item in raw for pid in item.get("relevant_paper_ids", []) if pid})
        if not all_ids:
            return [], "No ground-truth IDs defined in benchmark."

        clauses = " OR ".join(["clean_id LIKE ?" for _ in all_ids])
        with db_session() as conn:
            rows = conn.execute(
                f"SELECT clean_id FROM papers WHERE {clauses}",
                [f"{pid}%" for pid in all_ids],
            ).fetchall()
        present_base_ids = {_base_id(r["clean_id"]) for r in rows}

        verified: List[Dict[str, Any]] = []
        for item in raw:
            valid_rel = [_base_id(pid) for pid in item.get("relevant_paper_ids", []) if _base_id(pid) in present_base_ids]
            if valid_rel:
                verified.append({
                    "query_id": item.get("query_id", f"Q_{len(verified)+1}"),
                    "query": item["query"],
                    "relevant_ids": set(valid_rel),
                })
            if len(verified) >= max_queries:
                break

        if not verified:
            return [], "0 benchmark ground-truth paper IDs found in SQLite database."
        return verified, None

    def evaluate_retrieval_quality(self, max_queries: int = 25) -> Dict[str, Any]:
        """Section B: Evaluates BM25 vs. Hybrid retrieval on DB-verified benchmark queries."""
        ds_stats = dataset_manager.get_dataset_stats()
        verified_queries, reason = self._load_db_verified_retrieval_queries(max_queries=max_queries)
        if not verified_queries:
            return {
                "status": "Not Evaluated",
                "reason": reason,
                "bm25": {"status": "Not Evaluated"},
                "semantic_full_corpus": {"status": "Not Evaluated", "reason": "Full FAISS index not built."},
                "hybrid": {"status": "Not Evaluated"},
                "domain_guard_checks": {"status": "Not Evaluated"},
            }

        bm_acc = {"p@5": [], "p@10": [], "r@5": [], "r@10": [], "f1@5": [], "f1@10": [], "mrr": [], "ndcg@5": [], "ndcg@10": [], "ms": []}
        hyb_acc = {"p@5": [], "p@10": [], "r@5": [], "r@10": [], "f1@5": [], "f1@10": [], "mrr": [], "ndcg@5": [], "ndcg@10": [], "ms": []}

        for item in verified_queries:
            q = item["query"]
            rel_set = item["relevant_ids"]

            t0 = time.perf_counter()
            bm_hits = retrieval_engine.bm25_search(q, top_k=10)
            bm_ms = (time.perf_counter() - t0) * 1000.0
            bm_ids = [_base_id(h["paper"]["clean_id"]) for h in bm_hits]
            bm_m = _compute_ranking_metrics(bm_ids, rel_set, ks=(5, 10))
            for k, v in bm_m.items():
                bm_acc[k].append(v)
            bm_acc["ms"].append(bm_ms)

            t1 = time.perf_counter()
            hyb_res = retrieval_engine.hybrid_search(q, top_k=10, use_gemini_fallback=False, bypass_cache=True)
            hyb_ms = (time.perf_counter() - t1) * 1000.0
            hyb_ids = [_base_id(h["paper"]["clean_id"]) for h in hyb_res.get("results", [])]
            hyb_m = _compute_ranking_metrics(hyb_ids, rel_set, ks=(5, 10))
            for k, v in hyb_m.items():
                hyb_acc[k].append(v)
            hyb_acc["ms"].append(hyb_ms)

        def _summarize(acc: Dict[str, List[float]]) -> Dict[str, Any]:
            return {
                "status": "Evaluated",
                "precision@5": round(sum(acc["p@5"]) / len(acc["p@5"]), 4),
                "precision@10": round(sum(acc["p@10"]) / len(acc["p@10"]), 4),
                "recall@5": round(sum(acc["r@5"]) / len(acc["r@5"]), 4),
                "recall@10": round(sum(acc["r@10"]) / len(acc["r@10"]), 4),
                "f1@5": round(sum(acc["f1@5"]) / len(acc["f1@5"]), 4),
                "f1@10": round(sum(acc["f1@10"]) / len(acc["f1@10"]), 4),
                "mrr": round(sum(acc["mrr"]) / len(acc["mrr"]), 4),
                "ndcg@10": round(sum(acc["ndcg@10"]) / len(acc["ndcg@10"]), 4),
                "avg_latency_ms": round(sum(acc["ms"]) / len(acc["ms"]), 2),
            }

        # Domain disambiguation check on ambiguous terms
        guard_queries = [
            ("plant disease detection", ["solar power", "plantar pressure"]),
            ("blood cancer detection using deep learning", ["power plant", "plantar"]),
        ]
        guard_results = []
        for gq, forbidden in guard_queries:
            res = retrieval_engine.hybrid_search(gq, top_k=5, use_gemini_fallback=False, bypass_cache=True)
            hits = res.get("results", [])
            contaminated = [
                h["paper"]["title"]
                for h in hits
                if any(bad in f"{h['paper']['title']} {h['paper']['abstract']}".lower() for bad in forbidden)
            ]
            guard_results.append({
                "query": gq,
                "returned": len(hits),
                "off_domain_hits": len(contaminated),
                "passed": len(hits) > 0 and len(contaminated) == 0,
            })

        faiss_status = (
            {"status": "Evaluated", "vectors": ds_stats["faiss_indexed_records"]}
            if ds_stats.get("faiss_indexed_records", 0) > 0
            else {
                "status": "Not Evaluated",
                "reason": "Full 287,421-paper FAISS index not built on disk; Sentence-Transformer semantic reranking runs over BM25 candidate pool inside Hybrid Retrieval.",
            }
        )

        return {
            "status": "Evaluated",
            "queries_evaluated": len(verified_queries),
            "note": "Ground-truth IDs verified directly against data/researchx.db before scoring.",
            "bm25": _summarize(bm_acc),
            "semantic_full_corpus": faiss_status,
            "hybrid": _summarize(hyb_acc),
            "domain_guard_checks": guard_results,
        }

    def evaluate_summary_quality(self, run_llm: bool = True) -> Dict[str, Any]:
        """Section C: Overall multi-paper summary quality, source verification, and cache metrics."""
        if not run_llm or not ai_engine.is_configured():
            return {
                "status": "Not Evaluated",
                "reason": "LLM summary evaluation skipped or Gemini API key unavailable.",
                "rouge_l": "Not Evaluated",
            }
        try:
            from app.analysis import analysis_service

            target_ids = ["1604.03169v2", "2508.10817v1", "2508.08317v1", "2601.17290v1", "2509.12274v1"]
            sample_hits = retrieval_engine.hybrid_search("plant disease detection", top_k=5, use_gemini_fallback=False)
            candidate_ids = [
                pid for pid in target_ids if dataset_manager.get_paper_by_id(pid)
            ] or [h["paper"]["clean_id"] for h in sample_hits.get("results", [])]
            if not candidate_ids:
                return {"status": "Not Evaluated", "reason": "No sample papers retrieved for live summary evaluation."}

            results = []
            warm_latencies = []
            for pid in candidate_ids:
                t_w = time.perf_counter()
                res = analysis_service.summarize_paper(pid, force_refresh=False)
                warm_latencies.append(round((time.perf_counter() - t_w) * 1000.0, 1))
                results.append(res)

            # Check abstract-only behavior cleanly on cached/live path as well
            abs_res = None
            try:
                abs_res = analysis_service.summarize_paper(candidate_ids[0], force_refresh=False, force_source_mode="abstract_only")
            except Exception:
                abs_res = None

            n = len(results)
            full_pdf_count = sum(1 for r in results if r.get("source_mode") == "pdf_fulltext")
            abs_only_count = sum(1 for r in results if r.get("source_mode") == "abstract_only")
            avg_sections = round(sum(len(r.get("sections", [])) for r in results) / n, 1)
            total_suppressed = sum(len(r.get("unavailable_sections", [])) for r in results)
            dyn_valid_all = all(
                all(s.get("number") == i + 1 for i, s in enumerate(r.get("sections", [])))
                for r in results
            )
            exec_single_all = all(
                len([p for p in (r.get("executive_summary") or "").split("\n\n") if p.strip()]) == 1
                for r in results
            )
            verified_cnt = sum(
                1 for r in results if str((r.get("verification") or {}).get("status", "")).startswith("verified") or "regenerated" in str((r.get("verification") or {}).get("status", ""))
            )
            cit_passed_cnt = sum(
                1 for r in results if (r.get("verification") or {}).get("citation_checks_passed") is True
            )

            return {
                "status": "Evaluated",
                "papers_evaluated": n,
                "evaluated_paper_ids": candidate_ids,
                "full_pdf_summaries": full_pdf_count,
                "abstract_only_summaries": abs_only_count,
                "abstract_only_guard_verified": bool(abs_res and abs_res.get("page_citations_allowed") is False and abs_res.get("citations") == []),
                "avg_rendered_sections": avg_sections,
                "total_suppressed_empty_sections": total_suppressed,
                "dynamic_numbering_valid_all": dyn_valid_all,
                "executive_summary_single_paragraph_all": exec_single_all,
                "verification_pass_rate": f"{verified_cnt}/{n} ({round(100 * verified_cnt / n, 1)}%)",
                "citation_checks_pass_rate": f"{cit_passed_cnt}/{n} ({round(100 * cit_passed_cnt / n, 1)}%)",
                "avg_cached_retrieval_latency_ms": round(sum(warm_latencies) / len(warm_latencies), 1),
                "rouge_l": "Not Evaluated (reference summaries in summary_benchmark.json use unindexed external IDs)",
            }
        except Exception as exc:
            return {"status": "Not Evaluated", "reason": str(exc)}

    def evaluate_chat_and_rag_quality(self, run_llm: bool = True) -> Dict[str, Any]:
        """Section D: Cross-paper isolation check and live 3-mode chat verification."""
        isolation_ok = False
        try:
            # Verify store isolates chunks by paper_id + document_hash and rejects foreign chunks
            sample_hits = retrieval_engine.bm25_search("leukemia deep learning", top_k=2)
            if sample_hits:
                pid = sample_hits[0]["paper"]["clean_id"]
                store = rag_engine.store.ensure_paper_indexed(pid)
                chunks = store.get("chunks", [])
                isolation_ok = (
                    store.get("paper_id") == pid
                    and len(chunks) > 0
                    and all(c.get("paper_id") == pid and c.get("document_hash") == store.get("document_hash") for c in chunks)
                )
        except Exception:
            isolation_ok = False

        if not run_llm or not ai_engine.is_configured():
            return {
                "status": "Partially Evaluated",
                "rag_chunk_isolation_verified": isolation_ok,
                "general_mode": "Not Evaluated",
                "selected_paper_mode": "Not Evaluated",
                "qa_benchmark": "Not Evaluated",
            }

        try:
            t0 = time.perf_counter()
            gen = rag_engine.chat("What does leukemia mean in hematology?", mode="general")
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            sample_hits = retrieval_engine.bm25_search("acute myeloid leukemia", top_k=1)
            pid = sample_hits[0]["paper"]["clean_id"] if sample_hits else None
            paper_res = (
                rag_engine.chat("What problem does this paper address?", mode="individual", paper_ids=[pid])
                if pid else None
            )
            paper_ver = (paper_res or {}).get("verification") or {}
            return {
                "status": "Evaluated",
                "rag_chunk_isolation_verified": isolation_ok,
                "general_mode_answered": bool(gen.get("answer")) and "not specified" not in gen.get("answer", "").lower(),
                "general_mode_latency_ms": gen_ms,
                "selected_paper_mode_answered": bool(paper_res and paper_res.get("answer")),
                "selected_paper_has_sources": bool(paper_res and paper_res.get("sources")),
                "chat_verification_status": paper_ver.get("status"),
                "chat_citation_checks_passed": paper_ver.get("citation_checks_passed"),
                "qa_benchmark": "Not Evaluated (qa_benchmark.json PDF pages unavailable locally)",
            }
        except Exception as exc:
            return {
                "status": "Partially Evaluated",
                "rag_chunk_isolation_verified": isolation_ok,
                "error": str(exc),
            }

    def evaluate_literature_review_quality(self, run_llm: bool = True) -> Dict[str, Any]:
        """Section E: Systematic literature review synthesis and PDF/Markdown export check."""
        if not run_llm or not ai_engine.is_configured():
            return {"status": "Not Evaluated", "reason": "LLM literature review evaluation skipped or key missing."}
        try:
            from app.analysis import analysis_service

            five_ids = ["1604.03169v2", "2508.10817v1", "2508.08317v1", "2601.17290v1", "2509.12274v1"]
            rev = analysis_service.generate_literature_review(
                query="plant disease detection",
                paper_ids=five_ids,
                top_k=5,
                force_refresh=False,
            )
            md_text = analysis_service.export_literature_review_markdown(rev)
            pdf_path = analysis_service.export_literature_review_pdf(rev)
            pdf_ok = pdf_path.exists() and pdf_path.stat().st_size > 1000
            if pdf_path.exists():
                pdf_path.unlink(missing_ok=True)
            lit_secs = rev.get("sections", [])
            lit_ver = rev.get("verification") or {}
            comp_rows = rev.get("comparison_table", [])
            required_12 = {
                "paper", "year", "study_type", "research_task", "dataset", "dataset_size",
                "classes", "models", "experimental_setup", "metrics", "main_results", "limitations",
            }
            cols_complete = all(required_12.issubset(r.keys()) for r in comp_rows)
            return {
                "status": "Evaluated",
                "review_type": rev.get("review_type"),
                "papers_reviewed": rev.get("papers_reviewed_count", 0),
                "sections_rendered": len(lit_secs),
                "suppressed_empty_sections": len(rev.get("unavailable_sections", [])),
                "dynamic_numbering_valid": all(s.get("number") == i + 1 for i, s in enumerate(lit_secs)),
                "verification_status": lit_ver.get("status"),
                "comparison_table_rows": len(comp_rows),
                "comparison_table_12_columns_verified": cols_complete,
                "markdown_bytes": len(md_text.encode("utf-8")),
                "pdf_export_valid": pdf_ok,
            }
        except Exception as exc:
            return {"status": "Not Evaluated", "reason": str(exc)}

    def evaluate_system_performance(self, run_remote_check: bool = True) -> Dict[str, Any]:
        """Section F: Startup check + cold & warm retrieval timing."""
        startup = ai_engine.validate_startup(check_remote=run_remote_check)

        t0 = time.perf_counter()
        retrieval_engine.hybrid_search("transformer medical imaging", top_k=5, use_gemini_fallback=False, bypass_cache=True)
        cold_search_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        retrieval_engine.hybrid_search("transformer medical imaging", top_k=5, use_gemini_fallback=False, bypass_cache=False)
        warm_search_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        return {
            "status": "Evaluated",
            "gemini_model": startup.get("model"),
            "gemini_startup_status": startup.get("status"),
            "cold_hybrid_search_ms": cold_search_ms,
            "warm_cached_search_ms": warm_search_ms,
        }

    def evaluate_test_results(self, run_pytest: bool = True) -> Dict[str, Any]:
        """Section G: Captures pytest execution results safely (avoids recursive pytest runs)."""
        if not run_pytest or os.getenv("PYTEST_CURRENT_TEST"):
            return {
                "status": "Not Evaluated",
                "reason": "Skipped inside active pytest process or disabled by flag.",
            }
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=short"],
                cwd=str(config.BASE_DIR),
                capture_output=True,
                text=True,
                timeout=300,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            summary_line = [ln.strip() for ln in out.splitlines() if ln.strip()][-1] if out.strip() else "No output"
            return {
                "status": "Evaluated",
                "exit_code": proc.returncode,
                "passed": proc.returncode == 0,
                "summary": summary_line,
            }
        except Exception as exc:
            return {"status": "Not Evaluated", "reason": str(exc)}

    def run_full_evaluation(self, run_llm: bool = True, run_pytest: bool = True, max_queries: int = 25) -> Dict[str, Any]:
        """Executes Sections A through G and writes JSON cache to data/generated/evaluation_metrics.json."""
        report = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "A_dataset_quality": self.evaluate_dataset_quality(),
            "B_retrieval_quality": self.evaluate_retrieval_quality(max_queries=max_queries),
            "C_summary_quality": self.evaluate_summary_quality(run_llm=run_llm),
            "D_chat_and_rag_quality": self.evaluate_chat_and_rag_quality(run_llm=run_llm),
            "E_literature_review_quality": self.evaluate_literature_review_quality(run_llm=run_llm),
            "F_system_performance": self.evaluate_system_performance(run_remote_check=run_llm),
            "G_test_results": self.evaluate_test_results(run_pytest=run_pytest),
        }
        config.EVALUATION_CACHE_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def export_evaluation_pdf(self, report: Dict[str, Any], output_path: Optional[Path] = None) -> Path:
        """Generates a clean, well-wrapped ReportLab PDF evaluation report (Sections A-G)."""
        out = output_path or (config.GENERATED_DIR / "ResearchX_Evaluation_Report.pdf")
        out.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(out),
            pagesize=A4,
            leftMargin=1.8 * cm,
            rightMargin=1.8 * cm,
            topMargin=1.8 * cm,
            bottomMargin=1.8 * cm,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("EvalTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#1e1b4b"), spaceAfter=6)
        h2_style = ParagraphStyle("EvalH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#312e81"), spaceBefore=12, spaceAfter=5)
        body_style = ParagraphStyle("EvalBody", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=4)
        cell_style = ParagraphStyle("EvalCell", parent=styles["Normal"], fontSize=8.5, leading=11, wordWrap="CJK")
        cell_hdr = ParagraphStyle("EvalHdr", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.white, wordWrap="CJK")

        def _p(val: Any) -> Paragraph:
            txt = str(val if val is not None else "Not Evaluated").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            return Paragraph(txt, cell_style)

        def _kv_table(rows: List[Tuple[str, Any]]) -> Table:
            data = [[Paragraph("Metric", cell_hdr), Paragraph("Measured Value", cell_hdr)]]
            for k, v in rows:
                data.append([_p(k), _p(v)])
            tbl = Table(data, colWidths=[6.2 * cm, 11.0 * cm], repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e1b4b")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            return tbl

        story: List[Any] = [
            Paragraph("ResearchX Technical Evaluation Report", title_style),
            Paragraph(f"Generated: {report.get('generated_at', '')} | Standalone Backend Evaluation (No Unverified Claims)", body_style),
            Spacer(1, 8),
        ]

        # Section A
        ds = report.get("A_dataset_quality", {})
        story.append(Paragraph("A. Dataset Quality", h2_style))
        story.append(_kv_table([
            ("Status", ds.get("status", "Not Evaluated")),
            ("Original CSV Rows", ds.get("original_rows")),
            ("Valid Records", ds.get("valid_records")),
            ("Unique Papers in SQLite", ds.get("unique_papers")),
            ("FTS5 Indexed Records", ds.get("fts5_indexed_records")),
            ("FAISS Indexed Records", ds.get("faiss_indexed_records")),
            ("Missing Titles / Missing Abstracts", f"{ds.get('missing_titles')} / {ds.get('missing_abstracts')}"),
            ("Unique Categories", ds.get("number_of_categories")),
        ]))

        # Section B
        ret = report.get("B_retrieval_quality", {})
        story.append(Paragraph("B. Retrieval Quality (BM25 vs. Hybrid)", h2_style))
        if ret.get("status") != "Evaluated":
            story.append(_kv_table([("Status", ret.get("status")), ("Reason", ret.get("reason"))]))
        else:
            bm = ret["bm25"]
            hyb = ret["hybrid"]
            sem = ret["semantic_full_corpus"]
            story.append(Paragraph(
                f"Queries Evaluated: {ret.get('queries_evaluated')} ({ret.get('note')}). Full-Corpus FAISS Semantic: {sem.get('status')} — {sem.get('reason', '')}",
                body_style,
            ))
            comp = [
                [Paragraph(h, cell_hdr) for h in ["Method", "P@5", "P@10", "R@5", "R@10", "F1@5", "F1@10", "MRR", "NDCG@10", "Latency"]],
                [_p("BM25 (FTS5)"), _p(bm["precision@5"]), _p(bm["precision@10"]), _p(bm["recall@5"]), _p(bm["recall@10"]), _p(bm["f1@5"]), _p(bm["f1@10"]), _p(bm["mrr"]), _p(bm["ndcg@10"]), _p(f"{bm['avg_latency_ms']} ms")],
                [_p("Hybrid (BM25+Emb+RRF)"), _p(hyb["precision@5"]), _p(hyb["precision@10"]), _p(hyb["recall@5"]), _p(hyb["recall@10"]), _p(hyb["f1@5"]), _p(hyb["f1@10"]), _p(hyb["mrr"]), _p(hyb["ndcg@10"]), _p(f"{hyb['avg_latency_ms']} ms")],
            ]
            rtbl = Table(comp, colWidths=[3.3*cm, 1.4*cm, 1.4*cm, 1.4*cm, 1.4*cm, 1.4*cm, 1.4*cm, 1.5*cm, 1.8*cm, 2.2*cm], repeatRows=1)
            rtbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e1b4b")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(rtbl)

        # Sections C through G
        sections = [
            ("C. Summary Quality", report.get("C_summary_quality", {})),
            ("D. Chat & RAG Quality", report.get("D_chat_and_rag_quality", {})),
            ("E. Literature Review Quality", report.get("E_literature_review_quality", {})),
            ("F. System Performance", report.get("F_system_performance", {})),
            ("G. Automated Test Results", report.get("G_test_results", {})),
        ]
        for heading, sec_dict in sections:
            story.append(Paragraph(heading, h2_style))
            rows = [(k.replace("_", " ").title(), v) for k, v in sec_dict.items()]
            story.append(_kv_table(rows or [("Status", "Not Evaluated")]))

        doc.build(story)
        return out


evaluation_service = EvaluationService()


def main():
    parser = argparse.ArgumentParser(description="ResearchX Standalone CLI Evaluation & PDF Report")
    parser.add_argument("--export-pdf", action="store_true", help="Generate PDF evaluation report")
    parser.add_argument("--output", type=str, default=None, help="Custom output PDF path")
    parser.add_argument("--skip-llm", action="store_true", help="Skip live Gemini LLM checks")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip running pytest inside evaluation")
    parser.add_argument("--max-queries", type=int, default=25, help="Max DB-verified benchmark queries to score")
    args = parser.parse_args()

    report = evaluation_service.run_full_evaluation(
        run_llm=not args.skip_llm,
        run_pytest=not args.skip_pytest,
        max_queries=max(1, args.max_queries),
    )
    print(json.dumps(report, indent=2))
    if args.export_pdf:
        out_path = Path(args.output) if args.output else None
        pdf_file = evaluation_service.export_evaluation_pdf(report, output_path=out_path)
        print(f"PDF Report exported to: {pdf_file}")


if __name__ == "__main__":
    main()
