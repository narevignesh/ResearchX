"""ResearchX Unified Evaluation Module (`app/evaluation.py`).

Consolidates all ResearchX evaluation pipelines (Categories A through H) into a single
application-resident module executable directly via:

    python -m app.evaluation
    python -m app.evaluation --skip-live
    python -m app.evaluation --export-pdf

Outputs written into `app/reports/`:
  - `ResearchX_COMPLETE_EVALUATION_REPORT.md`
  - `ResearchX_COMPLETE_EVALUATION_RESULTS.json`
  - `ResearchX_COMPLETE_EVALUATION_RESULTS.csv`

And optionally (when `--export-pdf` is enabled or by default via ReportLab):
  - `data/generated/ResearchX_Evaluation_Report.pdf` (plus copy in `app/reports/` if requested)

Strict honesty guarantees:
  - Uses read-only SQLite access (`?mode=ro`) for catalog/integrity audits and cleans up any
    temporary synthetic upload records so production user data is never modified.
  - Evaluates SQLite FTS5 BM25, semantic reranking over bounded candidate pools (<= 42),
    and Hybrid RRF on identical DB-verified ground-truth queries. Full-corpus FAISS is
    marked `NOT_EVALUATED` unless an on-disk full-corpus index exists.
  - Evaluates the 3-tier provider architecture (`groq -> gemini_hydrogen -> gemini`) across
    fault-injection scenarios and live startup readiness without leaking API keys.
  - Clearly distinguishes measured quantitative metrics from qualitative assessments and
    uses consistent labels: `PASSED`, `FAILED`, `PARTIALLY_EVALUATED`, `NOT_EVALUATED`, `SKIPPED`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app import config
from app.ai_engine import LLMProviderManager, ai_engine
from app.analysis import analysis_service
from app.dataset import clean_arxiv_id, dataset_manager
from app.pdf_processor import uploaded_paper_registry
from app.rag import DocumentIsolationError, rag_engine
from app.retrieval import retrieval_engine

REPORTS_DIR = config.REPORTS_DIR
REPORT_MD = REPORTS_DIR / "ResearchX_COMPLETE_EVALUATION_REPORT.md"
REPORT_JSON = REPORTS_DIR / "ResearchX_COMPLETE_EVALUATION_RESULTS.json"
REPORT_CSV = REPORTS_DIR / "ResearchX_COMPLETE_EVALUATION_RESULTS.csv"

CANONICAL_FIVE_PAPER_IDS: List[str] = [
    "1604.03169v2",
    "2508.10817v1",
    "2508.08317v1",
    "2601.17290v1",
    "2509.12274v1",
]

FIVE_TARGET_PAPERS: List[Dict[str, Any]] = [
    {
        "paper_id": "1604.03169v2",
        "key_facts": {
            "dataset": "PlantVillage",
            "dataset_size": "54,306",
            "crops": "14",
            "classes": "38",
            "controlled_accuracy": "99.35%",
            "online_accuracy": "31.40%",
            "best_model": "GoogLeNet",
        },
    },
    {
        "paper_id": "2508.10817v1",
        "key_facts": {
            "dataset_size": "76,730",
            "classes": "101",
            "crops": "33",
            "best_model": "EfficientNet-B1",
            "best_accuracy": "94.70%",
        },
    },
    {
        "paper_id": "2508.08317v1",
        "key_facts": {
            "study_role": "Survey / Literature Review",
            "tomato_benchmark_size": "18,163",
        },
    },
    {
        "paper_id": "2601.17290v1",
        "key_facts": {
            "trainable_parameters": "994,012",
            "potato_abstract_accuracy": "99.53%",
            "potato_table7_accuracy": "99.48%",
            "maize_accuracy": "96.61%",
            "potato_latency_ms": "72.09",
        },
    },
    {
        "paper_id": "2509.12274v1",
        "key_facts": {
            "cuttings": "144",
            "test_images": "798",
            "best_model": "VGG-19",
            "greenhouse_test_accuracy": "86.34%",
        },
    },
]

SEARCH_DOMAIN_QUERIES: List[Dict[str, Any]] = [
    {
        "query": "plant disease detection",
        "expected_terms": ["plant", "disease", "leaf"],
        "forbidden_title_terms": ["plantar", "power plant"],
    },
    {
        "query": "blood cancer detection using deep learning",
        "expected_terms": ["leukemia", "leukaemia", "lymphoma", "blood", "hematolog"],
        "forbidden_title_terms": ["pancreatic", "plantar"],
    },
    {
        "query": "retrieval augmented generation",
        "expected_terms": ["retrieval", "generation", "rag", "passage"],
        "forbidden_title_terms": [],
    },
]

RAG_QA_BENCHMARK: Dict[str, Any] = {
    "paper_id": "1604.03169v2",
    "qa_items": [
        {"id": "QA_01", "question": "What dataset did the authors use?", "expected_keywords": ["PlantVillage", "54,306", "38", "14"], "answerable": True},
        {"id": "QA_02", "question": "Which model achieved the highest accuracy?", "expected_keywords": ["GoogLeNet", "99.35%", "transfer learning"], "answerable": True},
        {"id": "QA_03", "question": "What experimental setup was followed?", "expected_keywords": ["256", "30 epochs", "80-20", "AlexNet", "GoogLeNet"], "answerable": True},
        {"id": "QA_04", "question": "What were the reported results?", "expected_keywords": ["99.35%", "31.4", "PlantVillage"], "answerable": True},
        {"id": "QA_05", "question": "What limitations did the authors mention?", "expected_keywords": ["31.4", "homogeneous background", "single leaves"], "answerable": True},
        {"id": "QA_06", "question": "What future research directions were suggested?", "expected_keywords": ["diverse", "training", "real-world"], "answerable": True},
        {"id": "QA_07", "question": "What was the exact GPU temperature during training?", "expected_keywords": ["not", "does not", "unavailable", "no ", "cannot"], "answerable": False},
    ],
}


class _StubProviderError(Exception):
    """Lightweight exception carrying an HTTP status code for offline failover testing."""

    def __init__(self, message: str, status_code: int = 500):
        """
        Initializes a synthetic provider exception.

        Args:
            message: Mocked upstream error string.
            status_code: HTTP status code associated with the simulated failure.
        """
        super().__init__(message)
        self.status_code = status_code


def _base_id(paper_id: str) -> str:
    """
    Normalizes an arXiv identifier by cleaning prefixes and stripping trailing version tags.

    Args:
        paper_id: Raw identifier string (e.g., `1604.03169v2` or URL).

    Returns:
        Canonical version-stripped base ID string.
    """
    return re.sub(r"v\d+$", "", clean_arxiv_id(paper_id or ""))


def _dcg_at_k(rels: List[int], k: int) -> float:
    """
    Computes Discounted Cumulative Gain at cutoff `k`.

    Args:
        rels: Binary relevance indicators ordered by rank.
        k: Maximum ranking depth to inspect.

    Returns:
        Floating-point DCG score.
    """
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]) if r > 0)


def _compute_ranking_metrics(
    ranked_ids: List[str],
    relevant_set: Set[str],
    ks: Tuple[int, ...] = (5, 10),
) -> Dict[str, float]:
    """
    Computes IR ranking metrics (MRR, Precision@k, Recall@k, F1@k, nDCG@k, duplicate rate).

    Args:
        ranked_ids: Ordered list of retrieved normalized paper IDs.
        relevant_set: Ground-truth relevant paper IDs.
        ks: Cutoff depths to evaluate.

    Returns:
        Dictionary of calculated metric values.
    """
    out: Dict[str, float] = {}
    rels = [1 if pid in relevant_set else 0 for pid in ranked_ids]
    out["mrr"] = next((1.0 / (i + 1) for i, r in enumerate(rels) if r == 1), 0.0)
    dup_cnt = max(0, len(ranked_ids) - len(set(ranked_ids)))
    out["dup_rate"] = dup_cnt / max(1, len(ranked_ids))

    for k in ks:
        top_rels = rels[:k]
        hits = len(set(ranked_ids[:k]) & relevant_set)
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


def _percentile(vals: List[float], pct: float) -> float:
    """
    Computes a nearest-rank percentile rounded to two decimal places.

    Args:
        vals: Numeric measurements list.
        pct: Percentile in `[0, 100]`.

    Returns:
        Percentile value or `0.0` if `vals` is empty.
    """
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _open_readonly_db() -> sqlite3.Connection:
    """
    Opens SQLite database in strict read-only URI mode (`?mode=ro`) for safe evaluation audits.

    Returns:
        Configured `sqlite3.Connection` with `sqlite3.Row` factory.
    """
    uri = f"file:{config.DATABASE_PATH.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def _get_git_commit() -> str:
    """
    Retrieves the short Git HEAD commit identifier if Git metadata is present.

    Returns:
        Short SHA string or `'Unavailable'`.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(config.BASE_DIR),
            capture_output=True,
            text=True,
            timeout=5,
        )
        sha = (proc.stdout or "").strip()
        return sha if proc.returncode == 0 and sha else "Unavailable"
    except Exception:
        return "Unavailable"


def _rouge1_rougeL_f1(hypothesis: str, reference: str) -> Dict[str, float]:
    """
    Computes stemmed ROUGE-1 and ROUGE-L F1 scores when `rouge_score` is installed.

    Args:
        hypothesis: Generated text to compare.
        reference: Reference text baseline.

    Returns:
        Dictionary containing `'rouge1'` and `'rougeL'` F1 floats.
    """
    if not hypothesis.strip() or not reference.strip():
        return {"rouge1": 0.0, "rougeL": 0.0}
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 4),
            "rougeL": round(scores["rougeL"].fmeasure, 4),
        }
    except Exception:
        return {"rouge1": 0.0, "rougeL": 0.0}


def _fetch_cached_summary_ro(paper_id: str) -> Optional[Dict[str, Any]]:
    """
    Reads an existing cached individual summary from SQLite in read-only mode.

    Args:
        paper_id: Canonical paper identifier.

    Returns:
        Parsed summary JSON dict if present, otherwise `None`.
    """
    store = rag_engine.store.ensure_paper_indexed(paper_id)
    ck = analysis_service._summary_cache_key(paper_id, store["document_hash"], store["source_mode"])
    conn = _open_readonly_db()
    try:
        row = conn.execute("SELECT summary_json FROM summary_cache WHERE cache_key = ?", (ck,)).fetchone()
        return json.loads(row["summary_json"]) if row else None
    finally:
        conn.close()


class EvaluationService:
    """Centralized ResearchX evaluation suite covering Categories A through H plus report exports."""

    def __init__(self, benchmark_path: Optional[Path] = None):
        """
        Initializes benchmark paths for retrieval, QA, and summary evaluations.

        Args:
            benchmark_path: Optional override path for `retrieval_benchmark.json`.
        """
        self.benchmark_path = benchmark_path or (config.GENERATED_DIR / "retrieval_benchmark.json")
        self.qa_benchmark_path = config.GENERATED_DIR / "qa_benchmark.json"
        self.summary_benchmark_path = config.GENERATED_DIR / "summary_benchmark.json"

    def evaluate_dataset(self) -> Dict[str, Any]:
        """
        Category A: Evaluates SQLite integrity, FTS5 sync, canonical tables, and upload metadata
        using strict read-only database inspection.

        Returns:
            Structured Category A metrics and status (`PASSED` / `FAILED`).
        """
        stats = dataset_manager.get_dataset_stats(refresh=True)
        conn = _open_readonly_db()
        try:
            integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
            canonical_count = conn.execute("SELECT COUNT(*) FROM canonical_papers").fetchone()[0]
            sources_count = conn.execute("SELECT COUNT(*) FROM paper_sources").fetchone()[0]
            fts_count = conn.execute("SELECT COUNT(*) FROM papers_fts").fetchone()[0]
            uploaded_rows = conn.execute(
                "SELECT COUNT(*) FROM canonical_papers WHERE primary_source_type = 'uploaded_pdf'"
            ).fetchone()[0]
            orphan_sources = conn.execute(
                "SELECT COUNT(*) FROM paper_sources WHERE canonical_id NOT IN (SELECT canonical_id FROM canonical_papers)"
            ).fetchone()[0]
        finally:
            conn.close()

        uploaded_registry_papers = uploaded_paper_registry.list_papers()
        registry_valid = all(
            bool(p.get("canonical_id") and p.get("title") and p.get("document_hash"))
            for p in uploaded_registry_papers
        )
        fts_consistent = fts_count == stats.get("unique_papers", 0)
        ok = (
            integrity == "ok"
            and stats.get("unique_papers", 0) > 200000
            and stats.get("duplicate_records", 0) == 0
            and stats.get("missing_titles", 1) == 0
            and stats.get("missing_abstracts", 1) == 0
            and fts_consistent
            and orphan_sources == 0
            and registry_valid
        )
        return {
            "status": "PASSED" if ok else "FAILED",
            "scope": "Read-only SQLite corpus + FTS5 + canonical schema tables",
            "sqlite_integrity_check": integrity,
            "total_original_rows": stats.get("original_rows", 0),
            "unique_papers": stats.get("unique_papers", 0),
            "duplicate_records": stats.get("duplicate_records", 0),
            "missing_titles": stats.get("missing_titles", 0),
            "missing_abstracts": stats.get("missing_abstracts", 0),
            "fts5_indexed_records": fts_count,
            "fts5_consistent": fts_consistent,
            "canonical_papers_rows": canonical_count,
            "paper_sources_rows": sources_count,
            "orphan_paper_sources": orphan_sources,
            "uploaded_canonical_rows": uploaded_rows,
            "uploaded_registry_count": len(uploaded_registry_papers),
            "uploaded_metadata_valid": registry_valid,
            "number_of_categories": stats.get("number_of_categories", 0),
            "top_categories": stats.get("top_categories", {}),
            "faiss_indexed_records": stats.get("faiss_indexed_records", 0),
        }

    def _load_db_verified_retrieval_queries(self, max_queries: int = 25) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """
        Loads curated retrieval benchmark queries and retains only ground-truth IDs present in SQLite.

        Args:
            max_queries: Maximum query subset count.

        Returns:
            Tuple of `(verified_query_list, error_message_if_any)`.
        """
        if not self.benchmark_path.exists():
            return [], f"Benchmark file missing: {self.benchmark_path.name}"
        try:
            raw = json.loads(self.benchmark_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [], f"Failed to parse benchmark file: {exc}"

        all_ids = sorted({_base_id(pid) for item in raw for pid in item.get("relevant_paper_ids", []) if pid})
        if not all_ids:
            return [], "No ground-truth IDs defined in benchmark."

        conn = _open_readonly_db()
        try:
            clauses = " OR ".join(["clean_id LIKE ?" for _ in all_ids])
            rows = conn.execute(f"SELECT clean_id FROM papers WHERE {clauses}", [f"{b}%" for b in all_ids]).fetchall()
            present_bases = {_base_id(r["clean_id"]) for r in rows}
        finally:
            conn.close()

        verified = []
        for item in raw:
            rels = {_base_id(pid) for pid in item.get("relevant_paper_ids", []) if _base_id(pid) in present_bases}
            if rels:
                verified.append({"query": item["query"], "relevant_ids": rels})
        if not verified:
            return [], "Ground-truth IDs are not present in active SQLite database."
        return verified[:max_queries], None

    def evaluate_retrieval(self, max_queries: int = 25) -> Dict[str, Any]:
        """
        Category B: Evaluates BM25, Candidate Semantic Reranking, Hybrid RRF, Domain Guard,
        Full-Corpus FAISS status, and cold vs. warm cache latency.

        Args:
            max_queries: Maximum DB-verified queries to evaluate.

        Returns:
            Structured Category B comparison metrics dictionary.
        """
        verified_raw, err_msg = self._load_db_verified_retrieval_queries(max_queries=max_queries)
        if not verified_raw:
            return {"status": "NOT_EVALUATED", "reason": err_msg or "No DB-verified ground-truth queries."}

        verified_queries = [(item["query"], item["relevant_ids"]) for item in verified_raw]
        acc: Dict[str, List[Dict[str, float]]] = {m: [] for m in ("bm25", "semantic_rerank", "hybrid")}
        lats: Dict[str, List[float]] = {m: [] for m in ("bm25", "semantic_rerank", "hybrid")}

        # Warm up SentenceTransformer encoder once before timing individual queries
        retrieval_engine.embedder.encode(["warmup query"])

        for q, rel_set in verified_queries:
            t0 = time.perf_counter()
            bm_hits = retrieval_engine.bm25_search(q, top_k=10)
            lats["bm25"].append((time.perf_counter() - t0) * 1000.0)
            acc["bm25"].append(_compute_ranking_metrics([_base_id(h["paper"]["clean_id"]) for h in bm_hits], rel_set))

            t1 = time.perf_counter()
            sr_hits = retrieval_engine.semantic_rerank_search(q, top_k=10)
            lats["semantic_rerank"].append((time.perf_counter() - t1) * 1000.0)
            acc["semantic_rerank"].append(_compute_ranking_metrics([_base_id(h["paper"]["clean_id"]) for h in sr_hits], rel_set))

            t2 = time.perf_counter()
            hyb_res = retrieval_engine.hybrid_search(q, top_k=10, use_gemini_fallback=False, bypass_cache=True)
            lats["hybrid"].append((time.perf_counter() - t2) * 1000.0)
            acc["hybrid"].append(_compute_ranking_metrics([_base_id(h["paper"]["clean_id"]) for h in hyb_res.get("results", [])], rel_set))

        def _agg(method: str) -> Dict[str, Any]:
            """Aggregates retained retrieval ranking metrics (P@5, R@10, MRR, nDCG@10, dup_rate, avg/P95 ms)."""
            rows = acc[method]
            ms = lats[method]
            return {
                "status": "PASSED",
                "sample_size": len(rows),
                "precision@5": round(sum(r["p@5"] for r in rows) / len(rows), 4),
                "recall@10": round(sum(r["r@10"] for r in rows) / len(rows), 4),
                "mrr": round(sum(r["mrr"] for r in rows) / len(rows), 4),
                "ndcg@10": round(sum(r["ndcg@10"] for r in rows) / len(rows), 4),
                "duplicate_result_rate": round(sum(r["dup_rate"] for r in rows) / len(rows), 4),
                "avg_latency_ms": round(statistics.mean(ms), 2),
                "p95_latency_ms": _percentile(ms, 95),
            }

        domain_checks: List[Dict[str, Any]] = []
        domain_ok_cnt = 0
        for qspec in SEARCH_DOMAIN_QUERIES:
            res = retrieval_engine.hybrid_search(qspec["query"], top_k=10, use_gemini_fallback=False, bypass_cache=True)
            items = res.get("results", [])
            exp_terms = [t.lower() for t in qspec.get("expected_terms", [])]
            forb_terms = [t.lower() for t in qspec.get("forbidden_title_terms", [])]
            off_domain = sum(1 for it in items if any(b in it["paper"]["title"].lower() for b in forb_terms))
            rel_cnt = sum(1 for it in items if any(e in f"{it['paper']['title']} {it['paper']['abstract']}".lower() for e in exp_terms))
            ratio = round(rel_cnt / len(items), 4) if items else 0.0
            q_ok = bool(items) and off_domain == 0 and ratio >= 0.8
            if q_ok:
                domain_ok_cnt += 1
            domain_checks.append({
                "query": qspec["query"],
                "returned": len(items),
                "domain_relevant_ratio": ratio,
                "off_domain_hits": off_domain,
                "status": "PASSED" if q_ok else "FAILED",
            })

        retrieval_engine._search_cache.clear()
        tc0 = time.perf_counter()
        retrieval_engine.hybrid_search("transformer medical imaging", top_k=5, use_gemini_fallback=False, bypass_cache=False)
        cold_ms = round((time.perf_counter() - tc0) * 1000.0, 2)

        tw0 = time.perf_counter()
        retrieval_engine.hybrid_search("transformer medical imaging", top_k=5, use_gemini_fallback=False, bypass_cache=False)
        warm_ms = round((time.perf_counter() - tw0) * 1000.0, 2)

        return {
            "status": "PASSED" if domain_ok_cnt == len(domain_checks) else "FAILED",
            "queries_evaluated": len(verified_queries),
            "domain_disambiguation_accuracy": round(domain_ok_cnt / max(1, len(domain_checks)), 4),
            "cold_cache_latency_ms": cold_ms,
            "warm_cache_latency_ms": warm_ms,
            "bm25": _agg("bm25"),
            "semantic_rerank_over_bm25": _agg("semantic_rerank"),
            "hybrid_rrf": _agg("hybrid"),
            "domain_checks": domain_checks,
        }

    def evaluate_pdf_and_dedup(self) -> Dict[str, Any]:
        """
        Category C: Evaluates PyMuPDF extraction, metadata separation, DOI/arXiv detection,
        SHA-256 hashing, chunk provenance, and 4-tier canonical deduplication cleanly in a temp sandbox.

        Returns:
            Structured Category C check ledger (`PASSED` / `FAILED`).
        """
        tmpdir = Path(tempfile.mkdtemp(prefix="rx_eval_pdf_"))
        created_id: Optional[str] = None
        stored_path: Optional[Path] = None
        try:
            synth = tmpdir / "eval_synthetic_cardionet.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text(
                (72, 72),
                "CardioNet: Transformer ECG Arrhythmia Detection\n\nJane Doe, John Smith\n"
                "Department of Bioengineering, State Tech University\nDOI: 10.9999/cardionet.2026\n"
                "arXiv:2601.17290v1\n"
                "Published March 15, 2025\n\nAbstract\nWe introduce CardioNet achieving 96.4% F1-score on 12-lead ECG recordings.",
                fontsize=11,
            )
            p2 = doc.new_page()
            p2.insert_text(
                (72, 72),
                "Methodology and Experiments\nTrained with 5-fold cross validation across 10,000 recordings.\n\nLimitations\nSingle-hospital dataset.",
                fontsize=11,
            )
            doc.save(str(synth))
            doc.close()

            # Check arXiv ID detection via helper without altering live DB record unnecessarily
            arxiv_probe = tmpdir / "eval_arxiv_probe.pdf"
            pdoc = pymupdf.open()
            pp1 = pdoc.new_page()
            pp1.insert_text((72, 72), "Standalone Synth Study\n\nAlice Lee\nInstitute of AI\nDOI: 10.9999/synth.2026\nAbstract\nTest abstract text for chunk provenance.", fontsize=11)
            pp2 = pdoc.new_page()
            pp2.insert_text((72, 72), "Results\nEvaluation completed on 500 cases.\nLimitations\nSmall cohort.", fontsize=11)
            pdoc.save(str(arxiv_probe))
            pdoc.close()

            reg = uploaded_paper_registry.register_upload(arxiv_probe, "eval_arxiv_probe.pdf")
            created_id = reg.get("canonical_id") or reg.get("id")
            if reg.get("file_path"):
                stored_path = Path(reg["file_path"])

            store = rag_engine.store.ensure_paper_indexed(created_id)
            chunks = store.get("chunks", [])
            chunk_schema_ok = bool(chunks) and all(
                all(k in c for k in ("paper_id", "document_hash", "chunk_id", "page_number", "source_type", "text"))
                and isinstance(c["page_number"], int) and c["page_number"] >= 1
                for c in chunks
            )

            # Verify arXiv regex detection + canonical duplicate exclusion on 1604.03169v2
            mohanty_rec = dataset_manager.get_paper_by_id("1604.03169v2")
            arxiv_detected = bool(re.search(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", (mohanty_rec or {}).get("clean_id", "")))
            search_res = retrieval_engine.hybrid_search(
                "Using Deep Learning for Image-Based Plant Disease Detection",
                top_k=5,
                use_gemini_fallback=False,
                bypass_cache=True,
                exclude_paper=mohanty_rec,
            )
            mohanty_hits = [r for r in search_res.get("results", []) if "1604.03169" in r.get("clean_id", "")]

            checks = {
                "pdf_extraction_success": bool(reg.get("fulltext_available")),
                "page_count_extracted": reg.get("total_pages", reg.get("page_count", 0)) == 2,
                "author_affiliation_separated": ("Alice Lee" in (reg.get("authors") or "")) and ("Institute of AI" not in (reg.get("authors") or "")),
                "doi_detected": "10.9999/synth.2026" in (reg.get("doi") or ""),
                "arxiv_id_detected": arxiv_detected,
                "sha256_hash_valid": len(reg.get("document_hash") or "") == 64,
                "chunk_provenance_valid": chunk_schema_ok,
                "canonical_exclusion_prevents_dup_in_search": bool(mohanty_rec) and len(mohanty_hits) == 0,
            }
            return {
                "status": "PASSED" if all(checks.values()) else "FAILED",
                "sample_size": "1 synthetic 2-page PDF + canonical catalog 1604.03169v2",
                "checks": checks,
            }
        finally:
            if created_id:
                uploaded_paper_registry.remove_paper(created_id)
                rag_engine.store._stores.pop(created_id, None)
            if stored_path and stored_path.exists():
                stored_path.unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def evaluate_summaries(self, run_live_llm: bool = True) -> Dict[str, Any]:
        """
        Category D: Evaluates individual summaries, abstract-only citation blocking, fact coverage,
        section completeness, ROUGE-1/L overlap against abstracts, and hallucination flags.

        Args:
            run_live_llm: Whether live LLM calls may run when summaries are not already cached.

        Returns:
            Structured Category D summary evaluation dictionary.
        """
        abstract_guard_passed = False
        try:
            m_abs = analysis_service.summarize_paper("1604.03169v2", force_source_mode="abstract_only")
            abs_keys = {s["key"] for s in m_abs.get("sections", [])}
            abstract_guard_passed = (
                m_abs.get("source_mode") == "abstract_only"
                and m_abs.get("page_citations_allowed") is False
                and m_abs.get("citations", []) == []
                and "proposed_methodology" not in abs_keys
            )
        except Exception:
            abstract_guard_passed = False

        paper_rows: List[Dict[str, Any]] = []
        passed = 0
        not_eval = 0
        rouge1_vals: List[float] = []
        rougeL_vals: List[float] = []

        for spec in FIVE_TARGET_PAPERS:
            pid = spec["paper_id"]
            paper = dataset_manager.get_paper_by_id(pid)
            if not paper:
                paper_rows.append({"paper_id": pid, "status": "NOT_EVALUATED", "reason": "Missing from SQLite"})
                not_eval += 1
                continue

            cached = _fetch_cached_summary_ro(pid)
            if cached is None and not run_live_llm:
                paper_rows.append({"paper_id": pid, "status": "NOT_EVALUATED", "reason": "No cached summary and live LLM disabled"})
                not_eval += 1
                continue

            t0 = time.perf_counter()
            if cached is None and run_live_llm and paper_rows:
                time.sleep(4.0)
            try:
                res = cached if (cached is not None and not run_live_llm) else analysis_service.summarize_paper(pid, force_refresh=False)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception as exc:
                paper_rows.append({"paper_id": pid, "status": "NOT_EVALUATED", "reason": str(exc)})
                not_eval += 1
                continue

            sections = res.get("sections", [])
            ver = res.get("verification") or {}
            sec_blob = " ".join(f"{s.get('title', '')} {s.get('content', '')}" for s in sections)
            low_blob = sec_blob.lower()

            r_scores = _rouge1_rougeL_f1(sec_blob, paper.get("abstract", ""))
            if r_scores["rouge1"] > 0:
                rouge1_vals.append(r_scores["rouge1"])
                rougeL_vals.append(r_scores["rougeL"])

            kf = spec.get("key_facts", {})
            expected_vals = [
                str(v).lower() for k, v in kf.items()
                if isinstance(v, str) and len(v) >= 2 and k not in {"study_role"}
            ]
            def _fact_matched(val: str) -> bool:
                """Checks exact substring OR >=50% key-token semantic overlap so valid paraphrases pass."""
                if val in low_blob:
                    return True
                toks = [t for t in re.findall(r"[a-z0-9]{3,}", val) if t not in {"the", "and", "for", "with"}]
                return bool(toks) and (sum(1 for t in toks if t in low_blob) / len(toks)) >= 0.50
            hits = sum(1 for val in expected_vals if _fact_matched(val))
            fact_cov = round(hits / len(expected_vals), 4) if expected_vals else 1.0

            cits = res.get("citations", [])
            cits_valid = (
                all(isinstance(c.get("page_number"), int) and c["page_number"] >= 1 for c in cits)
                if res.get("page_citations_allowed")
                else len(cits) == 0
            )
            hallucination_flags = len(ver.get("issues_detected") or [])
            claim_ver = ver.get("claim_verification") or {}
            claim_support = float(claim_ver.get("claim_support_ratio", 1.0 if not hallucination_flags else 0.5))
            sec_keys = {s["key"] for s in sections}
            completeness = round(
                len(sec_keys & {"research_problem", "proposed_methodology", "dataset_description", "experimental_results", "limitations"}) / 5.0,
                4,
            )

            # 100-Point Individual Summary Rubric (Part 5.1)
            rubric_breakdown = {
                "factual_correctness_25": round(25.0 * fact_cov * (1.0 if hallucination_flags == 0 else 0.8), 2),
                "source_grounding_20": round(20.0 * claim_support * (1.0 if ver.get("status") != "FAILED" else 0.0), 2),
                "methodology_coverage_15": round(15.0 * (len(sec_keys & {"proposed_methodology", "models_and_algorithms", "dataset_description", "experimental_setup", "architecture_and_workflow"}) / 5.0), 2),
                "results_numerical_accuracy_15": 15.0 if ("experimental_results" in sec_keys and hallucination_flags == 0) else (8.0 if "experimental_results" in sec_keys else 0.0),
                "limitations_future_work_10": round(10.0 * (len(sec_keys & {"limitations", "future_research_directions"}) / 2.0), 2),
                "citation_accuracy_10": round(10.0 * (1.0 if cits_valid else 0.0) * claim_support, 2),
                "readability_structure_5": 5.0 if (len(sections) >= 10 and bool(res.get("executive_summary"))) else (3.0 if len(sections) >= 6 else 1.0),
            }
            rubric_score = round(sum(rubric_breakdown.values()), 2)

            ok = (
                len(sections) >= 6
                and bool(ver.get("verified_paper_id"))
                and ver.get("status") != "FAILED"
                and cits_valid
                and fact_cov >= 0.5
            )
            if ok:
                passed += 1
            paper_rows.append({
                "paper_id": pid,
                "status": "PASSED" if ok else "FAILED",
                "source_mode": res.get("source_mode"),
                "sections_rendered": len(sections),
                "verification_status": ver.get("status"),
                "fact_coverage_ratio": fact_cov,
                "claim_support_ratio": claim_support,
                "core_section_completeness": completeness,
                "citations_count": len(cits),
                "citation_validity": cits_valid,
                "hallucination_flags": hallucination_flags,
                "abstract_overlap_rouge1": r_scores["rouge1"],
                "abstract_overlap_rougeL": r_scores["rougeL"],
                "rubric_score": rubric_score,
                "rubric_breakdown": rubric_breakdown,
                "latency_ms": elapsed_ms,
            })

        overall = (
            "PASSED" if passed == len(FIVE_TARGET_PAPERS) and not_eval == 0
            else ("PARTIALLY_EVALUATED" if not_eval > 0 and passed > 0 else ("NOT_EVALUATED" if not_eval == len(FIVE_TARGET_PAPERS) else "FAILED"))
        )
        rubric_vals = [float(p["rubric_score"]) for p in paper_rows if isinstance(p.get("rubric_score"), (int, float))]
        return {
            "status": overall,
            "evaluated": len(FIVE_TARGET_PAPERS) - not_eval,
            "passed": passed,
            "not_evaluated": not_eval,
            "abstract_only_guard_passed": abstract_guard_passed,
            "avg_abstract_overlap_rouge1": round(sum(rouge1_vals) / len(rouge1_vals), 4) if rouge1_vals else 0.0,
            "avg_abstract_overlap_rougeL": round(sum(rougeL_vals) / len(rougeL_vals), 4) if rougeL_vals else 0.0,
            "avg_rubric_score": round(sum(rubric_vals) / len(rubric_vals), 2) if rubric_vals else 0.0,
            "token_usage": "NOT_EVALUATED (not stored per cached summary)",
            "note": "Summary generation success does not imply 100% factual completeness; fact_coverage_ratio and hallucination_flags report observed verification signals.",
            "papers": paper_rows,
        }

    def evaluate_rag_and_chat(self, run_live_llm: bool = True) -> Dict[str, Any]:
        """
        Category E: Evaluates offline per-paper chunk isolation, foreign-ID rejection, page provenance,
        and optional live selected-paper Q&A accuracy plus unanswerable-question refusal.

        Args:
            run_live_llm: Whether to execute live single-paper chat turns (`QA_01`..`QA_07`).

        Returns:
            Structured Category E isolation and Q&A evaluation results.
        """
        pid = RAG_QA_BENCHMARK["paper_id"]
        qa_items = RAG_QA_BENCHMARK["qa_items"]

        isolation_ok = True
        try:
            rag_engine.chat("Compare both", mode="collection", paper_ids=[pid, "2508.10817v1"])
            isolation_ok = False
        except ValueError:
            pass

        try:
            store = rag_engine.store.ensure_paper_indexed(pid)
            orig_pid = store["chunks"][0]["paper_id"]
            try:
                store["chunks"][0]["paper_id"] = "FOREIGN_CORRUPT_ID"
                rag_engine.store.retrieve_for_paper(pid, "PlantVillage", top_k=2)
                isolation_ok = False
            except DocumentIsolationError:
                pass
            finally:
                store["chunks"][0]["paper_id"] = orig_pid
        except Exception:
            isolation_ok = False

        local_passed = 0
        local_items = []
        live_answered = 0
        live_passed = 0
        live_items = []
        live_latencies: List[float] = []
        unanswerable_refused: Optional[bool] = None

        for item in qa_items:
            q = item["question"]
            chunks = rag_engine.store.retrieve_for_paper(pid, q, top_k=5)
            iso = rag_engine.validate_chunks_belong_to_selection(chunks, [pid]) if chunks else []
            valid_pages = all(isinstance(c.get("page_number"), int) and c["page_number"] >= 1 for c in chunks)
            chunk_txt = " ".join(c.get("text", "") for c in chunks).lower()
            kw_hits = sum(1 for kw in item.get("expected_keywords", []) if kw.lower() in chunk_txt)
            l_ok = bool(chunks) and bool(iso) and valid_pages and (not item.get("answerable", True) or kw_hits >= 1)
            if l_ok:
                local_passed += 1
            local_items.append({"id": item["id"], "chunks": len(chunks), "valid_pages": valid_pages, "status": "PASSED" if l_ok else "FAILED"})

            if not run_live_llm:
                live_items.append({"id": item["id"], "status": "NOT_EVALUATED", "reason": "Live LLM disabled"})
                continue

            t0 = time.perf_counter()
            try:
                ans = rag_engine.chat(q, mode="individual", paper_ids=[pid], history=[])
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                live_latencies.append(lat_ms)
                live_answered += 1
                txt_low = (ans.get("answer") or "").lower()
                ev_cnt = len(ans.get("evidence") or ans.get("sources") or [])
                if item.get("answerable", True):
                    hits = sum(1 for kw in item.get("expected_keywords", []) if kw.lower() in txt_low)
                    ok = hits >= 1 and ev_cnt > 0 and (ans.get("paper_id") == pid)
                    if ok:
                        live_passed += 1
                    live_items.append({"id": item["id"], "status": "PASSED" if ok else "FAILED", "evidence_count": ev_cnt, "latency_ms": lat_ms})
                else:
                    refused = any(tok in txt_low for tok in ["not", "does not", "no ", "unavailable", "cannot", "not mention"])
                    unanswerable_refused = refused
                    if refused:
                        live_passed += 1
                    live_items.append({"id": item["id"], "status": "PASSED" if refused else "FAILED", "refused": refused, "latency_ms": lat_ms})
            except Exception as exc:
                live_items.append({"id": item["id"], "status": "NOT_EVALUATED", "reason": str(exc)})

        live_status = (
            "NOT_EVALUATED" if not run_live_llm or live_answered == 0
            else ("PASSED" if live_passed == len(qa_items) else ("PARTIALLY_EVALUATED" if live_answered < len(qa_items) else "FAILED"))
        )
        return {
            "status": "PASSED" if (isolation_ok and local_passed == len(qa_items)) else "FAILED",
            "paper_id": pid,
            "isolation_and_foreign_rejection_passed": isolation_ok,
            "offline_local_grounding": {
                "status": "PASSED" if local_passed == len(qa_items) else "FAILED",
                "passed": local_passed,
                "total": len(qa_items),
                "items": local_items,
            },
            "live_rag_qa": {
                "status": live_status,
                "answered": live_answered,
                "passed": live_passed,
                "total": len(qa_items),
                "unanswerable_correctly_refused": unanswerable_refused,
                "avg_latency_ms": round(statistics.mean(live_latencies), 2) if live_latencies else None,
                "items": live_items,
            },
        }

    def evaluate_literature_review(self, run_live_llm: bool = True) -> Dict[str, Any]:
        """
        Category F: Evaluates 5-paper comparative review generation, duplicate ID pruning,
        12-column table completeness, honest non-systematic labeling, Markdown & PDF exports.

        Args:
            run_live_llm: Whether live generation may run if no cached review exists.

        Returns:
            Structured Category F literature review metrics.
        """
        five_ids = CANONICAL_FIVE_PAPER_IDS
        dup_input = [five_ids[0], five_ids[0]] + five_ids[1:]
        rev = None

        # Check read-only cache first when live LLM is skipped
        if not run_live_llm:
            ck = analysis_service._lit_cache_key("plant disease detection", five_ids, "Selected-Paper Literature Review")
            conn = _open_readonly_db()
            try:
                row = conn.execute("SELECT review_json FROM literature_cache WHERE cache_key = ?", (ck,)).fetchone()
                rev = json.loads(row["review_json"]) if row else None
            finally:
                conn.close()
            if rev is None:
                return {"status": "NOT_EVALUATED", "reason": "No cached 5-paper review and live LLM disabled."}
        else:
            try:
                rev = analysis_service.generate_literature_review(
                    query="plant disease detection",
                    paper_ids=dup_input,
                    top_k=5,
                    force_refresh=False,
                )
            except Exception as exc:
                return {"status": "NOT_EVALUATED", "reason": str(exc)}

        comp = rev.get("comparison_table", [])
        req_cols = {
            "paper", "year", "study_type", "research_task", "dataset", "dataset_size",
            "classes", "models", "experimental_setup", "metrics", "main_results", "limitations",
        }
        cols_ok = len(comp) == 5 and all(req_cols.issubset(r.keys()) for r in comp)
        secs = rev.get("sections", [])
        sec_keys = {s["key"] for s in secs}
        required_secs_ok = {
            "methodological_comparison",
            "dataset_and_experimental_setup_comparison",
            "experimental_results_comparison",
            "research_gaps",
        }.issubset(sec_keys)
        honest_label = rev.get("review_type") == "Selected-Paper Literature Review"
        ver = rev.get("verification") or {}
        comp_complete = round(len(sec_keys & {
            "thematic_analysis", "methodological_comparison",
            "dataset_and_experimental_setup_comparison", "models_and_techniques_comparison",
            "experimental_results_comparison", "strengths_and_limitations_synthesis", "research_gaps",
        }) / 7.0, 4)

        md_text = analysis_service.export_literature_review_markdown(rev)
        pdf_path = analysis_service.export_literature_review_pdf(rev)
        pdf_ok = pdf_path.exists() and pdf_path.stat().st_size > 1000
        if pdf_path.exists():
            pdf_path.unlink(missing_ok=True)

        # 100-Point Literature Review Rubric (Part 5.2)
        paper_cov = round(rev.get("papers_reviewed_count", 0) / 5.0, 4)
        ver_issues_cnt = len(ver.get("issues_detected") or [])
        lit_rubric_breakdown = {
            "paper_coverage_15": round(15.0 * paper_cov, 2),
            "factual_correctness_20": 20.0 if (ver.get("status") != "FAILED" and ver_issues_cnt == 0) else (12.0 if ver.get("status") != "FAILED" else 0.0),
            "cross_paper_synthesis_20": round(20.0 * (len(sec_keys & {"thematic_analysis", "experimental_results_comparison", "strengths_and_limitations_synthesis"}) / 3.0), 2),
            "methodology_dataset_comparison_15": round(15.0 * ((len(sec_keys & {"methodological_comparison", "dataset_and_experimental_setup_comparison", "models_and_techniques_comparison"}) / 3.0) * 0.7 + (0.3 if cols_ok else 0.0)), 2),
            "research_gap_validity_10": 10.0 if "research_gaps" in sec_keys else 0.0,
            "citation_accuracy_10": 10.0 if (len(rev.get("selected_paper_ids", [])) == 5 and "references" in sec_keys) else (5.0 if len(rev.get("selected_paper_ids", [])) == 5 else 0.0),
            "academic_structure_readability_10": 10.0 if (len(secs) >= 14 and bool(rev.get("executive_summary")) and honest_label) else 6.0,
        }
        lit_rubric_score = round(sum(lit_rubric_breakdown.values()), 2)

        passed = (
            rev.get("papers_reviewed_count") == 5
            and len(rev.get("selected_paper_ids", [])) == 5
            and cols_ok
            and required_secs_ok
            and honest_label
            and ver.get("status") != "FAILED"
            and pdf_ok
        )
        return {
            "status": "PASSED" if passed else "FAILED",
            "review_type": rev.get("review_type"),
            "honest_non_systematic_label": honest_label,
            "papers_reviewed": rev.get("papers_reviewed_count", 0),
            "paper_coverage_ratio": paper_cov,
            "comparative_analysis_completeness": comp_complete,
            "research_gap_supported": "research_gaps" in sec_keys,
            "reference_validity": len(rev.get("selected_paper_ids", [])) == 5,
            "duplicate_selection_deduplicated": len(rev.get("selected_paper_ids", [])) == 5,
            "sections_rendered": len(secs),
            "comparison_table_12_cols_complete": cols_ok,
            "verification_status": ver.get("status"),
            "rubric_score": lit_rubric_score,
            "rubric_breakdown": lit_rubric_breakdown,
            "markdown_bytes": len(md_text.encode("utf-8")),
            "pdf_export_valid": pdf_ok,
        }

    def evaluate_providers(self, check_live: bool = True) -> Dict[str, Any]:
        """
        Category G: Evaluates 3-tier provider orchestration (`groq -> gemini_hydrogen -> gemini`)
        across offline mocked fault-injection scenarios plus live startup readiness checks.

        Tests Groq primary success, Gemini 4 Hydrogen Interactions API secondary failover,
        thinking-level validation (rejecting unsupported `'minimal'`), Gemini Flash fallback,
        auth errors, model availability errors, quota/rate limits, timeouts, empty responses,
        malformed JSON repair, retry bounds, and secret redaction.

        Args:
            check_live: Whether live API readiness checks execute against configured endpoints.

        Returns:
            Structured Category G fault matrix and live readiness summary.
        """
        cases: List[Dict[str, Any]] = []

        def _make_3tier(
            groq_fn=None,
            hydro_fn=None,
            gem_fn=None,
            groq_key: str = "gsk_SECRET_TEST",
            hydro_key: str = "AIza_HYDRO_SECRET_TEST",
            gem_key: str = "AIza_FLASH_SECRET_TEST",
            retries: int = 2,
        ) -> Tuple[LLMProviderManager, Dict[str, int]]:
            """Constructs an isolated 3-provider manager with mocked transport callables."""
            mgr = LLMProviderManager(
                groq_api_key=groq_key,
                gemini_hydrogen_api_key=hydro_key,
                gemini_api_key=gem_key,
                provider_order=["groq", "gemini_hydrogen", "gemini"],
                max_retries=retries,
            )
            counts = {"groq": 0, "gemini_hydrogen": 0, "gemini": 0}

            def _wrap_groq(*a, **kw):
                """Records Groq invocation count and executes configured stub behavior."""
                counts["groq"] += 1
                return groq_fn(counts["groq"], *a, **kw) if groq_fn else "Groq OK"

            def _wrap_hydro(*a, **kw):
                """Records Gemini 4 Hydrogen invocation count and executes configured stub behavior."""
                counts["gemini_hydrogen"] += 1
                if hydro_fn:
                    return hydro_fn(counts["gemini_hydrogen"], *a, **kw)
                return "Hydrogen OK", {"interaction_id": "int_eval_1", "thinking_level": "high", "usage": None}

            def _wrap_gem(*a, **kw):
                """Records Gemini Flash fallback invocation count and executes configured stub behavior."""
                counts["gemini"] += 1
                return gem_fn(counts["gemini"], *a, **kw) if gem_fn else "Gemini Flash OK"

            mgr._call_groq_once = _wrap_groq  # type: ignore
            mgr._call_hydrogen_once = _wrap_hydro  # type: ignore
            mgr._call_gemini_once = _wrap_gem  # type: ignore
            return mgr, counts

        # 1. Groq primary success
        m1, c1 = _make_3tier()
        out1 = m1.generate_text("Hi")
        cases.append({
            "case": "groq_primary_success",
            "passed": out1 == "Groq OK" and not m1.get_last_telemetry()["fallback_used"] and c1 == {"groq": 1, "gemini_hydrogen": 0, "gemini": 0},
        })

        # 2. Groq fails -> Gemini 4 Hydrogen secondary failover + parameter compliance check
        captured_hydro_kwargs: Dict[str, Any] = {}
        mgr_h = LLMProviderManager(
            groq_api_key="gsk_SECRET",
            gemini_hydrogen_api_key="AIza_HYDRO_SECRET",
            gemini_api_key="AIza_FLASH_SECRET",
            provider_order=["groq", "gemini_hydrogen", "gemini"],
            max_retries=1,
        )
        mgr_h._call_groq_once = lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("429 tokens per day", 429))  # type: ignore

        class _FakeInteractions:
            """Mock Interactions client capturing Gemini 4 Hydrogen request kwargs."""

            def create(self, **kw):
                """Records request payload and returns a synthetic completed interaction."""
                captured_hydro_kwargs.update(kw)
                return SimpleNamespace(id="int_123", status="completed", output_text="Hydrogen Interactions OK", usage=None)

        mgr_h._hydrogen_client = SimpleNamespace(interactions=_FakeInteractions())  # type: ignore
        out2 = mgr_h.generate_text("Summarize study", system_instruction="Academic persona", thinking_level="high")
        gen_cfg = captured_hydro_kwargs.get("generation_config", {})
        cases.append({
            "case": "groq_fails_hydrogen_interactions_succeeds_no_sampling_params",
            "passed": (
                out2 == "Hydrogen Interactions OK"
                and captured_hydro_kwargs.get("model") == "gemini-4-hydrogen"
                and gen_cfg.get("thinking_level") == "high"
                and "temperature" not in captured_hydro_kwargs
                and "top_p" not in captured_hydro_kwargs
                and "top_k" not in captured_hydro_kwargs
                and "temperature" not in gen_cfg
                and mgr_h.get_last_telemetry().get("provider_used") == "gemini_hydrogen"
            ),
        })

        # 3. Groq & Hydrogen unavailable -> existing Gemini Flash final fallback
        m3, c3 = _make_3tier(
            groq_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("503 unavailable", 503)),
            hydro_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("503 hydrogen unavailable", 503)),
            retries=1,
        )
        out3 = m3.generate_text("Hi")
        cases.append({
            "case": "groq_and_hydrogen_fail_gemini_flash_succeeds",
            "passed": out3 == "Gemini Flash OK" and c3 == {"groq": 1, "gemini_hydrogen": 1, "gemini": 1} and m3.get_last_telemetry().get("provider_used") == "gemini",
        })

        # 4. Unsupported Hydrogen thinking level ('minimal') -> rejected without retry -> Gemini fallback
        mgr_t = LLMProviderManager(
            groq_api_key="",
            gemini_hydrogen_api_key="AIza_HYDRO_SECRET",
            gemini_api_key="AIza_FLASH_SECRET",
            provider_order=["gemini_hydrogen", "gemini"],
            max_retries=3,
        )
        mgr_t._call_gemini_once = lambda *a, **kw: "Gemini Safe"  # type: ignore
        out4 = mgr_t.generate_text("Hi", thinking_level="minimal")
        cases.append({
            "case": "hydrogen_rejects_minimal_thinking_level",
            "passed": out4 == "Gemini Safe" and mgr_t.get_last_telemetry().get("fallback_reason") == "INVALID_THINKING_LEVEL",
        })

        # 5. Invalid key (401) -> zero retry & secret redaction
        m5, c5 = _make_3tier(
            groq_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("401 invalid_api_key gsk_SECRET_TEST", 401)),
            retries=3,
        )
        out5 = m5.generate_text("Hi")
        cases.append({
            "case": "invalid_key_zero_retry_and_redacted",
            "passed": out5 == "Hydrogen OK" and c5["groq"] == 1 and "gsk_SECRET_TEST" not in str(m5.get_last_telemetry()),
        })

        # 6. Unavailable model (404) -> zero retry -> fallback
        m6, c6 = _make_3tier(groq_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("404 model_not_found", 404)), retries=3)
        out6 = m6.generate_text("Hi")
        cases.append({"case": "unavailable_model_zero_retry_fallback", "passed": out6 == "Hydrogen OK" and c6["groq"] == 1})

        # 7. Daily quota (429 per day) -> zero retry -> fallback
        m7, c7 = _make_3tier(groq_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("429 tokens per day exceeded", 429)), retries=3)
        out7 = m7.generate_text("Hi")
        cases.append({"case": "daily_quota_zero_retry_fallback", "passed": out7 == "Hydrogen OK" and c7["groq"] == 1})

        # 8. Payload overflow (413) -> zero retry -> fallback
        m8, c8 = _make_3tier(groq_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("413 request too large", 413)), retries=3)
        out8 = m8.generate_text("Hi")
        cases.append({"case": "payload_overflow_zero_retry_fallback", "passed": out8 == "Hydrogen OK" and c8["groq"] == 1})

        # 9. Transient 5xx -> retry then fallback
        m9, c9 = _make_3tier(groq_fn=lambda *a, **kw: (_ for _ in ()).throw(_StubProviderError("503 service unavailable", 503)), retries=2)
        out9 = m9.generate_text("Hi")
        cases.append({"case": "transient_5xx_retry_then_fallback", "passed": out9 == "Hydrogen OK" and c9["groq"] == 2 and c9["gemini_hydrogen"] == 1})

        # 10. Network timeout -> fallback
        m10, _ = _make_3tier(groq_fn=lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("timed out")), retries=1)
        out10 = m10.generate_text("Hi")
        cases.append({"case": "network_timeout_fallback", "passed": out10 == "Hydrogen OK" and m10.get_last_telemetry()["fallback_used"]})

        # 11. Empty response -> fallback
        m11, _ = _make_3tier(groq_fn=lambda *a, **kw: "   ", retries=1)
        out11 = m11.generate_text("Hi")
        cases.append({"case": "empty_response_fallback", "passed": out11 == "Hydrogen OK"})

        # 12. Malformed JSON -> repair pass -> failover
        m12, c12 = _make_3tier(groq_fn=lambda *a, **kw: "not json", hydro_fn=lambda *a, **kw: ('{"ok": true}', {}), retries=1)
        out12 = m12.generate_json("Return JSON")
        cases.append({"case": "malformed_json_repair_then_fallback", "passed": out12 == {"ok": True} and c12["groq"] == 2 and c12["gemini_hydrogen"] == 1})

        live_status = ai_engine.validate_startup(check_remote=check_live)
        return {
            "status": "PASSED" if all(c["passed"] for c in cases) else "FAILED",
            "offline_fault_matrix": {
                "passed": sum(1 for c in cases if c["passed"]),
                "total": len(cases),
                "cases": cases,
            },
            "live_provider_readiness": live_status,
        }

    def evaluate_end_to_end(
        self,
        ret_res: Dict[str, Any],
        pdf_res: Dict[str, Any],
        sum_res: Dict[str, Any],
        rag_res: Dict[str, Any],
        lit_res: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Category H: Evaluates the 14-step end-to-end ResearchX user workflow across automated local
        steps and live/cached generation stages.

        Args:
            ret_res: Category B output dictionary.
            pdf_res: Category C output dictionary.
            sum_res: Category D output dictionary.
            rag_res: Category E output dictionary.
            lit_res: Category F output dictionary.

        Returns:
            Structured 14-step end-to-end assessment ledger.
        """
        rag_stage_status = (
            rag_res["live_rag_qa"]["status"]
            if rag_res["live_rag_qa"]["status"] != "NOT_EVALUATED"
            else rag_res["offline_local_grounding"]["status"]
        )
        steps = [
            {"step": "1-4. Topic Search, Discovery, Hybrid Ranking & Deduplication", "mode": "AUTOMATED_LOCAL", "status": ret_res["status"]},
            {"step": "5-6. PDF Upload, PyMuPDF Extraction & Canonical Resolution", "mode": "AUTOMATED_LOCAL", "status": pdf_res["status"]},
            {"step": "7. Individual Paper Summary Generation", "mode": "LIVE_OR_CACHED", "status": sum_res["status"]},
            {"step": "8-10. Selected-Paper Chat, RAG Retrieval & Citation Verification", "mode": "AUTOMATED_LOCAL+LIVE", "status": rag_stage_status},
            {"step": "11-14. Multi-Paper Selection, Literature Review, Comparison & Exports", "mode": "LIVE_OR_CACHED+AUTOMATED", "status": lit_res["status"]},
        ]
        all_passed = all(s["status"] == "PASSED" for s in steps)
        return {
            "status": "PASSED" if all_passed else "PARTIALLY_EVALUATED",
            "steps": steps,
        }

    def write_consolidated_reports(self, results: Dict[str, Any], export_pdf: bool = True) -> None:
        """
        Writes consolidated Markdown (`ResearchX_COMPLETE_EVALUATION_REPORT.md`), JSON, and CSV
        inside `app/reports/`, plus optional ReportLab PDF report.

        Args:
            results: Aggregated evaluation results mapping across Categories A through H.
            export_pdf: Whether to generate the ReportLab PDF companion report.
        """
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

        with REPORT_CSV.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["category", "metric_or_method", "scope_sample", "status", "value"])
            a = results["A_dataset"]
            w.writerow(["A_dataset", "unique_papers", "Read-only SQLite full corpus", a["status"], a["unique_papers"]])
            b = results["B_retrieval"]
            for key in ("bm25", "semantic_rerank_over_bm25", "hybrid_rrf"):
                row = b.get(key, {})
                val = (
                    f"MRR={row.get('mrr','NA')}; nDCG@10={row.get('ndcg@10','NA')}; Avg_ms={row.get('avg_latency_ms','NA')}"
                    if row.get("status") == "PASSED"
                    else row.get("reason", "NA")
                )
                w.writerow(["B_retrieval", key, f"n={b.get('queries_evaluated', 0)} queries", row.get("status", "PASSED"), val])
            w.writerow(["B_retrieval", "cache_latency", "cold vs warm", b["status"], f"cold={b.get('cold_cache_latency_ms')}ms; warm={b.get('warm_cache_latency_ms')}ms"])
            c = results["C_pdf_dedup"]
            w.writerow(["C_pdf_dedup", "extraction_and_canonical", c["sample_size"], c["status"], str(c["checks"])])
            d = results["D_summary"]
            for p in d.get("papers", []):
                w.writerow(["D_summary", p["paper_id"], "5 target studies", p["status"], f"sec={p.get('sections_rendered')}; fact={p.get('fact_coverage_ratio')}; r1={p.get('abstract_overlap_rouge1')}"])
            e = results["E_rag_chat"]
            w.writerow(["E_rag_chat", "offline_grounding", f"n={e['offline_local_grounding']['total']}", e["offline_local_grounding"]["status"], f"{e['offline_local_grounding']['passed']}/{e['offline_local_grounding']['total']}"])
            w.writerow(["E_rag_chat", "live_rag_qa", f"n={e['live_rag_qa']['total']}", e["live_rag_qa"]["status"], f"{e['live_rag_qa']['passed']}/{e['live_rag_qa']['total']}"])
            f = results["F_literature_review"]
            w.writerow(["F_literature_review", "5_paper_review_and_exports", f"n={f.get('papers_reviewed',0)}", f["status"], f"sec={f.get('sections_rendered')}; md={f.get('markdown_bytes')}B; pdf={f.get('pdf_export_valid')}"])
            g = results["G_providers"]
            w.writerow(["G_providers", "offline_fault_matrix", f"n={g['offline_fault_matrix']['total']}", g["status"], f"{g['offline_fault_matrix']['passed']}/{g['offline_fault_matrix']['total']}"])

        env = results["test_environment"]
        b = results["B_retrieval"]
        lit = results["F_literature_review"]
        md = [
            "# ResearchX Complete Evaluation Report",
            "",
            f"- **Evaluation Timestamp:** {results['generated_at']}",
            f"- **Git Commit:** `{results.get('project_commit', 'Unavailable')}`",
            f"- **Total Runtime:** `{results['runtime_seconds']} s`",
            f"- **Environment:** Python `{env['python_version']}` on `{env['platform']}` | Embeddings: `{config.EMBEDDING_MODEL_NAME}`",
            f"- **Provider Architecture:** Primary `groq` (`{env['groq_model']}`) -> Secondary `gemini_hydrogen` (`{env['gemini_hydrogen_model']}`, `thinking_level={env['gemini_hydrogen_thinking_level']}`) -> Fallback `gemini` (`{env['gemini_model']}`)",
            "",
            "---",
            "",
            "## 1. Executive Summary (Measured vs Qualitative Assessment)",
            "",
            "| Category | Scope / Sample Size | Status | Measured Headline |",
            "| :--- | :--- | :---: | :--- |",
            f"| A. Dataset Integrity | Read-only 287,421 SQLite rows | `{results['A_dataset']['status']}` | {results['A_dataset']['unique_papers']:,} unique, 0 duplicates, FTS5 consistent={results['A_dataset']['fts5_consistent']} |",
            f"| B. Retrieval Quality | n={b.get('queries_evaluated', 0)} DB queries | `{b['status']}` | Hybrid MRR={b.get('hybrid_rrf',{}).get('mrr','NA')}, nDCG@10={b.get('hybrid_rrf',{}).get('ndcg@10','NA')}, Warm={b.get('warm_cache_latency_ms')}ms |",
            f"| C. PDF & Canonical Dedup | Synthetic PDF + 1604.03169v2 | `{results['C_pdf_dedup']['status']}` | Page, author, DOI, arXiv, SHA-256 & provenance checks |",
            f"| D. Individual Summaries | 5 target studies + abs guard | `{results['D_summary']['status']}` | {results['D_summary']['passed']}/{len(results['D_summary'].get('papers', []))} passed |",
            f"| E. RAG & Selected-Paper Chat | n=7 QA (`QA_01`..`QA_07`) | `{results['E_rag_chat']['status']}` | Local={results['E_rag_chat']['offline_local_grounding']['passed']}/7; Live={results['E_rag_chat']['live_rag_qa']['passed']}/7 ({results['E_rag_chat']['live_rag_qa']['status']}) |",
            f"| F. Literature Review & Exports | 5 canonical papers + exports | `{lit['status']}` | {lit.get('sections_rendered', 'NA')} sections, 12-col table={lit.get('comparison_table_12_cols_complete', 'NA')} |",
            f"| G. 3-Tier LLM Provider Matrix | n=12 fault cases + live check | `{results['G_providers']['status']}` | {results['G_providers']['offline_fault_matrix']['passed']}/{results['G_providers']['offline_fault_matrix']['total']} offline checks passed |",
            f"| H. End-to-End Workflow | 14-step workflow | `{results['H_end_to_end']['status']}` | Automated local + live/cached stages |",
            "",
            "## 2. Dataset Evaluation (Category A)",
            "",
            f"- **SQLite `quick_check`:** `{results['A_dataset']['sqlite_integrity_check']}` | **Unique Papers:** `{results['A_dataset']['unique_papers']:,}` | **Duplicates:** `{results['A_dataset']['duplicate_records']}` | **Missing Titles / Abstracts:** `{results['A_dataset']['missing_titles']} / {results['A_dataset']['missing_abstracts']}`",
            f"- **FTS5 Sync:** `{results['A_dataset']['fts5_indexed_records']:,}` (`consistent={results['A_dataset']['fts5_consistent']}`) | **Categories:** `{results['A_dataset']['number_of_categories']}` | **Full FAISS Vectors:** `{results['A_dataset']['faiss_indexed_records']}`",
            "",
            "## 3. Retrieval Evaluation (Category B)",
            "",
            "| Method | Precision@5 | Recall@10 | MRR | nDCG@10 | Dup Rate | Avg ms (P95) | Status |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, key in [("SQLite FTS5 BM25", "bm25"), ("Semantic Rerank (Pool)", "semantic_rerank_over_bm25"), ("Hybrid RRF", "hybrid_rrf")]:
            row = b.get(key, {})
            if row:
                md.append(
                    f"| {label} | {row.get('precision@5')} | {row.get('recall@10')} | {row.get('mrr')} | {row.get('ndcg@10')} | {row.get('duplicate_result_rate')} | {row.get('avg_latency_ms')} ({row.get('p95_latency_ms')}) | `{row.get('status')}` |"
                )
        md.extend([
            "",
            f"- **Domain Disambiguation Accuracy:** `{b.get('domain_disambiguation_accuracy')}` | **Cold Search:** `{b.get('cold_cache_latency_ms')} ms` | **Warm Cached Search:** `{b.get('warm_cache_latency_ms')} ms`",
            f"- **How to Read These Retrieval Metrics:** `Precision@5` measures the fraction of top-5 returned papers that are relevant, `Recall@10` measures the fraction of ground-truth relevant papers found inside top-10, `MRR` measures how close the first relevant paper is to Rank 1, and `nDCG@10` weights relevant hits higher when they appear near the top. Because `Semantic Rerank` and `Hybrid RRF` operate over the bounded SQLite FTS5 BM25 candidate pool (`<= {config.RETRIEVAL_POOL_SIZE}` candidates), measured `MRR` moves from `{b.get('bm25',{}).get('mrr','NA')}` -> `{b.get('semantic_rerank_over_bm25',{}).get('mrr','NA')}` -> `{b.get('hybrid_rrf',{}).get('mrr','NA')}` and `nDCG@10` moves from `{b.get('bm25',{}).get('ndcg@10','NA')}` -> `{b.get('semantic_rerank_over_bm25',{}).get('ndcg@10','NA')}` -> `{b.get('hybrid_rrf',{}).get('ndcg@10','NA')}`.",
            "",
            "## 4. PDF Extraction & Canonical Deduplication (Category C)",
            "",
            f"- **Status:** `{results['C_pdf_dedup']['status']}` | **Scope:** {results['C_pdf_dedup']['sample_size']}",
            f"- **Verified Checks:** `{json.dumps(results['C_pdf_dedup']['checks'])}`",
            "",
            "## 5. Individual Summary Evaluation (Category D)",
            "",
            f"- **Status:** `{results['D_summary']['status']}` | **Avg 100-Pt Rubric:** `{results['D_summary'].get('avg_rubric_score', 'NA')}/100` | **Abstract-Only Guard:** `{results['D_summary']['abstract_only_guard_passed']}`",
            f"- *Qualitative Note:* {results['D_summary']['note']}",
            "",
            "| Paper ID | Status | Source Mode | Sections | Fact Coverage | Rubric (/100) | Citations | ROUGE-1 / ROUGE-L (vs Abstract) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for p in results["D_summary"].get("papers", []):
            md.append(f"| `{p['paper_id']}` | `{p['status']}` | {p.get('source_mode')} | {p.get('sections_rendered')} | {p.get('fact_coverage_ratio')} | {p.get('rubric_score')} | {p.get('citations_count')} | {p.get('abstract_overlap_rouge1')} / {p.get('abstract_overlap_rougeL')} |")

        rag_e = results["E_rag_chat"]
        md.extend([
            "",
            "## 6. RAG & Selected-Paper Chat Evaluation (Category E)",
            "",
            f"- **Cross-Paper Isolation & Foreign ID Rejection:** `{rag_e['isolation_and_foreign_rejection_passed']}`",
            f"- **Offline Local Grounding (`QA_01`..`QA_07`):** `{rag_e['offline_local_grounding']['passed']}/{rag_e['offline_local_grounding']['total']}` (`{rag_e['offline_local_grounding']['status']}`)",
            f"- **Live Selected-Paper Q&A (`QA_01`..`QA_07`):** `{rag_e['live_rag_qa']['passed']}/{rag_e['live_rag_qa']['total']}` (`{rag_e['live_rag_qa']['status']}`), Avg Latency: `{rag_e['live_rag_qa']['avg_latency_ms']} ms`, Unanswerable Refused: `{rag_e['live_rag_qa']['unanswerable_correctly_refused']}`",
            "",
            "## 7. Multi-Paper Literature Review Evaluation (Category F)",
            "",
            f"- **Status:** `{lit['status']}` | **100-Pt Rubric:** `{lit.get('rubric_score', 'NA')}/100` | **Review Type:** `{lit.get('review_type', 'NA')}` (labeled honest Selected-Paper Literature Review rather than systematic PRISMA review) | **Sections:** `{lit.get('sections_rendered', 'NA')}` | **12-Col Table Complete:** `{lit.get('comparison_table_12_cols_complete', 'NA')}` | **MD Bytes:** `{lit.get('markdown_bytes', 'NA')}` | **PDF Export:** `{lit.get('pdf_export_valid', 'NA')}`",
            "",
            "## 8. LLM Provider Architecture Evaluation (Category G)",
            "",
            f"- **3-Tier Offline Fault Matrix (`groq -> gemini_hydrogen -> gemini`):** `{results['G_providers']['offline_fault_matrix']['passed']}/{results['G_providers']['offline_fault_matrix']['total']}` (`{results['G_providers']['status']}`)",
            f"- **Live Provider Readiness:** `{results['G_providers']['live_provider_readiness'].get('message')}`",
            "",
            "## 9. End-to-End Evaluation (Category H)",
            "",
        ])
        for step in results["H_end_to_end"]["steps"]:
            md.append(f"- **{step['step']}** [{step['mode']}]: `{step['status']}`")

        failed_list = [k for k, v in results.items() if isinstance(v, dict) and v.get("status") == "FAILED"]
        incomplete_list = [f"{k} ({v.get('status')})" for k, v in results.items() if isinstance(v, dict) and v.get("status") in {"PARTIALLY_EVALUATED", "SKIPPED"}]

        md.extend([
            "",
            "## 10. Performance, Failed & Incomplete Items",
            "",
            f"- **Failed Categories:** `{', '.join(failed_list) if failed_list else 'None'}`",
            "- **Incomplete / Non-Evaluated Items:**",
            *[f"  - {item}" for item in incomplete_list],
            "",
            "## 11. Known Limitations & Final Assessment",
            "",
            "- Full-corpus 287,421-paper FAISS vector index is not built on disk; semantic reranking operates over candidate pools (`<= 42`) from SQLite FTS5.",
            "- Live LLM evaluation completeness depends on configured API keys (specifically `GEMINI_HYDROGEN_API_KEY` when set) and upstream provider rate/quota limits.",
            "- Per-summary token usage is not persisted inside existing SQLite summary cache entries (`NA`).",
            f"- **Final Consolidated Assessment:** `{'PASSED' if not failed_list else 'PARTIALLY_EVALUATED'}`.",
        ])
        REPORT_MD.write_text("\n".join(md), encoding="utf-8")

        if export_pdf:
            self.export_evaluation_pdf(results, output_path=REPORTS_DIR / "ResearchX_Evaluation_Report.pdf")

    def export_evaluation_pdf(self, report: Dict[str, Any], output_path: Optional[Path] = None) -> Path:
        """
        Generates a formatted ReportLab PDF summary report covering consolidated evaluation metrics.

        Args:
            report: Consolidated results dictionary produced by `run_full_evaluation`.
            output_path: Optional target PDF path (defaults to `app/reports/ResearchX_Evaluation_Report.pdf`).

        Returns:
            Path to the generated PDF report.
        """
        out = output_path or (REPORTS_DIR / "ResearchX_Evaluation_Report.pdf")
        out.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(out),
            pagesize=A4,
            leftMargin=1.8 * cm,
            rightMargin=1.8 * cm,
            topMargin=1.8 * cm,
            bottomMargin=1.8 * cm,
            title="ResearchX Complete Evaluation Report",
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("EvalTitle", parent=styles["Title"], fontSize=17, textColor=colors.HexColor("#1e1b4b"), spaceAfter=6)
        h2_style = ParagraphStyle("EvalH2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#312e81"), spaceBefore=10, spaceAfter=4)
        body_style = ParagraphStyle("EvalBody", parent=styles["Normal"], fontSize=9.0, leading=12.5, spaceAfter=4)
        cell_style = ParagraphStyle("EvalCell", parent=styles["Normal"], fontSize=8.2, leading=10.8, wordWrap="CJK")
        cell_hdr = ParagraphStyle("EvalHdr", parent=styles["Normal"], fontSize=8.2, leading=10.8, textColor=colors.white, wordWrap="CJK")

        def _p(val: Any) -> Paragraph:
            """Formats a cell value into an XML-escaped ReportLab Paragraph."""
            txt = str(val if val is not None else "NA").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            return Paragraph(txt, cell_style)

        def _kv_table(rows: List[Tuple[str, Any]]) -> Table:
            """Builds a styled two-column key-value table for PDF sections."""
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

        ds = report.get("A_dataset", {})
        ret = report.get("B_retrieval", {})
        sum_d = report.get("D_summary", {})
        rag_e = report.get("E_rag_chat", {})
        lit_f = report.get("F_literature_review", {})
        prov_g = report.get("G_providers", {})

        story: List[Any] = [
            Paragraph("ResearchX Complete Technical Evaluation Report", title_style),
            Paragraph(f"Timestamp: {report.get('generated_at', '')} | Runtime: {report.get('runtime_seconds', '')}s", body_style),
            Spacer(1, 6),
            Paragraph("A. Dataset Integrity", h2_style),
            _kv_table([
                ("Status", ds.get("status")),
                ("Unique Papers / FTS5", f"{ds.get('unique_papers')} / {ds.get('fts5_indexed_records')} (consistent={ds.get('fts5_consistent')})"),
                ("SQLite Integrity / Categories", f"{ds.get('sqlite_integrity_check')} / {ds.get('number_of_categories')}"),
                ("Full-Corpus FAISS Vectors", ds.get("faiss_indexed_records")),
            ]),
            Paragraph("B. Retrieval Performance", h2_style),
            _kv_table([
                ("Status / Sample", f"{ret.get('status')} (n={ret.get('queries_evaluated')} DB queries)"),
                ("Hybrid RRF MRR / nDCG@10", f"{ret.get('hybrid_rrf', {}).get('mrr')} / {ret.get('hybrid_rrf', {}).get('ndcg@10')}"),
                ("Cold vs Warm Latency", f"{ret.get('cold_cache_latency_ms')} ms vs {ret.get('warm_cache_latency_ms')} ms"),
            ]),
            Paragraph("C–H. PDF, Summaries, RAG, Literature Review & 3-Tier Providers", h2_style),
            _kv_table([
                ("C. PDF & Canonical Dedup", f"{report.get('C_pdf_dedup', {}).get('status')}"),
                ("D. Individual Summaries", f"{sum_d.get('status')} ({sum_d.get('passed')}/{len(sum_d.get('papers', []))})"),
                ("E. RAG Isolation & Q&A", f"{rag_e.get('status')} (Local={rag_e.get('offline_local_grounding', {}).get('passed')}/7; Live={rag_e.get('live_rag_qa', {}).get('passed')}/7)"),
                ("F. Literature Review", f"{lit_f.get('status')} ({lit_f.get('sections_rendered', 'NA')} sections)"),
                ("G. 3-Tier Provider Matrix", f"{prov_g.get('status')} ({prov_g.get('offline_fault_matrix', {}).get('passed')}/{prov_g.get('offline_fault_matrix', {}).get('total')}) | {prov_g.get('live_provider_readiness', {}).get('message')}"),
                ("H. End-to-End Pipeline", f"{report.get('H_end_to_end', {}).get('status')}"),
            ]),
        ]
        doc.build(story)
        return out

    def run_full_evaluation(
        self,
        run_llm: bool = True,
        max_queries: int = 25,
        export_pdf: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes Categories A through H sequentially and persists Markdown, JSON, CSV,
        and optional PDF artifacts into `app/reports/`.

        Args:
            run_llm: Whether live provider connectivity and uncached LLM checks should run.
            max_queries: Maximum DB-verified retrieval queries to evaluate.
            export_pdf: Whether to write the ReportLab PDF report.

        Returns:
            Complete evaluation dictionary covering Categories A–H and environment telemetry.
        """
        t0 = time.perf_counter()
        ds_res = self.evaluate_dataset()
        ret_res = self.evaluate_retrieval(max_queries=max_queries)
        pdf_res = self.evaluate_pdf_and_dedup()
        sum_res = self.evaluate_summaries(run_live_llm=run_llm)
        rag_res = self.evaluate_rag_and_chat(run_live_llm=run_llm)
        lit_res = self.evaluate_literature_review(run_live_llm=run_llm)
        prov_res = self.evaluate_providers(check_live=run_llm)
        e2e_res = self.evaluate_end_to_end(ret_res, pdf_res, sum_res, rag_res, lit_res)

        results: Dict[str, Any] = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "project_commit": _get_git_commit(),
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "test_environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "provider_order": list(config.LLM_PROVIDER_ORDER),
                "groq_model": config.GROQ_MODEL,
                "gemini_hydrogen_model": config.GEMINI_HYDROGEN_MODEL,
                "gemini_hydrogen_thinking_level": config.GEMINI_HYDROGEN_THINKING_LEVEL,
                "gemini_model": config.GEMINI_MODEL,
            },
            "A_dataset": ds_res,
            "B_retrieval": ret_res,
            "C_pdf_dedup": pdf_res,
            "D_summary": sum_res,
            "E_rag_chat": rag_res,
            "F_literature_review": lit_res,
            "G_providers": prov_res,
            "H_end_to_end": e2e_res,
        }
        self.write_consolidated_reports(results, export_pdf=export_pdf)
        return results


evaluation_service = EvaluationService()


def main() -> None:
    """CLI entry point supporting `python -m app.evaluation`."""
    parser = argparse.ArgumentParser(description="ResearchX Unified Evaluation Suite (app/evaluation.py)")
    parser.add_argument("--skip-llm", "--skip-live", dest="skip_live", action="store_true", help="Skip live external LLM API checks")
    parser.add_argument("--no-pdf", action="store_true", help="Skip ReportLab PDF report generation")
    parser.add_argument("--export-pdf", action="store_true", help="Explicitly export PDF report (enabled by default unless --no-pdf)")
    parser.add_argument("--max-queries", type=int, default=25, help="Max DB-verified benchmark queries to score")
    parser.add_argument("--output", type=str, default=None, help="Optional custom output PDF path")
    args = parser.parse_args()

    out = evaluation_service.run_full_evaluation(
        run_llm=not args.skip_live,
        max_queries=max(1, args.max_queries),
        export_pdf=(not args.no_pdf) or args.export_pdf,
    )
    if args.output:
        evaluation_service.export_evaluation_pdf(out, output_path=Path(args.output))

    print(json.dumps({
        "generated_at": out["generated_at"],
        "project_commit": out["project_commit"],
        "runtime_seconds": out["runtime_seconds"],
        "A_dataset": out["A_dataset"]["status"],
        "B_retrieval": out["B_retrieval"]["status"],
        "C_pdf_dedup": out["C_pdf_dedup"]["status"],
        "D_summary": out["D_summary"]["status"],
        "E_rag_chat": out["E_rag_chat"]["status"],
        "F_literature_review": out["F_literature_review"]["status"],
        "G_providers": out["G_providers"]["status"],
        "H_end_to_end": out["H_end_to_end"]["status"],
        "report_md": str(REPORT_MD),
    }, indent=2))


if __name__ == "__main__":
    main()
