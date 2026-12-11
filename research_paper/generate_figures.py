"""Generate IEEE publication-quality Figure 1 and Figure 2 for ResearchX.

Outputs both 300-DPI PNG (for crisp embedding into the Word `.docx`) and
scalable vector PDF/SVG sources inside `research_paper/`:
  - `fig1_system_architecture.{png,pdf,svg}`
  - `fig2_workflow_evaluation.{png,pdf,svg}`
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "none"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#F8FAFC",
    ec: str = "#1E293B",
    lw: float = 1.3,
    title_size: float = 9.2,
    sub_size: float = 7.6,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    radius: float = 0.08,
) -> Tuple[float, float, float, float]:
    """Draws a crisp rounded IEEE architecture block with centered title and subtitle."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx, y + h * 0.65, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=4,
        )
        ax.text(
            cx, y + h * 0.30, subtitle,
            ha="center", va="center", fontsize=sub_size,
            color=sub_color, zorder=4,
        )
    else:
        ax.text(
            cx, y + h / 2.0, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=4,
        )
    return (x, y, w, h)


def _arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    color: str = "#1E293B",
    lw: float = 1.3,
    rad: float = 0.0,
    style: str = "-",
) -> None:
    """Draws a clean directional arrow between component boundaries."""
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=style,
        zorder=2,
    )
    ax.add_patch(patch)


def generate_fig1() -> None:
    """Builds Figure 1: Overall ResearchX System Architecture (two-column wide IEEE diagram)."""
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Tier 1: User -> Web Frontend -> FastAPI Backend (Top row, left to right)
    _draw_box(ax, 0.35, 7.15, 1.85, 0.80, "Researcher / User", "Browser Client", fc="#EFF6FF", ec="#1D4ED8")
    _draw_box(ax, 2.65, 7.15, 3.10, 0.80, "Web Frontend (Bootstrap 5)", "HTML5 / CSS / JS + sessionStorage\n(Home, Search, Summary & Chat, Review)", fc="#F8FAFC", ec="#1E293B", sub_size=6.7)
    _draw_box(ax, 6.20, 7.15, 5.45, 0.80, "FastAPI Backend & REST API Layer (app/main.py)", "/api/search  |  /api/upload  |  /api/summary/individual\n/api/chat  |  /api/literature-review  |  PDF & Markdown Export", fc="#F1F5F9", ec="#0F172A", sub_size=6.7)

    _arrow(ax, (2.25, 7.55), (2.60, 7.55))
    _arrow(ax, (5.80, 7.55), (6.15, 7.55))

    # Tier 2: Data, PDF Ingestion & Operational Hybrid Search Container
    group_ret = FancyBboxPatch(
        (0.35, 4.18), 11.30, 2.55,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#FAFAFA", edgecolor="#94A3B8", linewidth=1.1, linestyle="--", zorder=1,
    )
    ax.add_patch(group_ret)
    ax.text(0.55, 6.56, "Operational Document Management, Indexing & Hybrid Discovery Layer (Preserved Runtime Engine)",
            fontsize=8.3, fontweight="bold", color="#334155", va="center", ha="left", zorder=2)

    _draw_box(ax, 0.58, 5.46, 3.30, 0.82, "Document & Paper Management", "app/dataset.py & app/pdf_processor.py\n4-Tier Canonical Dedup (DOI, arXiv, SHA-256, Title)", fc="#FFFFFF", ec="#334155", sub_size=6.6)
    _draw_box(ax, 4.35, 5.46, 3.35, 0.82, "SQLite Paper Catalogue (WAL)", "data/researchx.db (287,421 records)\nFTS5 Virtual Table + Canonical Tables", fc="#FFFFFF", ec="#334155", sub_size=6.6)
    _draw_box(ax, 8.15, 5.46, 3.25, 0.82, "PDF Ingestion & Chunking", "PyMuPDF (sort=True) Page Extraction\n800-Char Chunks / 150-Char Overlap", fc="#FFFFFF", ec="#334155", sub_size=6.6)

    _draw_box(ax, 0.58, 4.35, 3.30, 0.82, "Embedding Generation", "Sentence-Transformers (all-MiniLM-L6-v2)\n384-D Normalized Dense Vectors", fc="#FFFFFF", ec="#334155", sub_size=6.6)
    _draw_box(ax, 4.35, 4.35, 7.05, 0.82, "Operational Hybrid Search Engine (app/retrieval.py)", "FAISS Full-Corpus Dense Retrieval (287,421 vectors, Pool=150) + SQLite FTS5/BM25 (Pool=100)\nCalibrated Fusion + Acronym Expansion + Domain Guards -> Ranked Unique Papers", fc="#EFF6FF", ec="#1D4ED8", sub_size=6.7)

    _arrow(ax, (9.02, 7.10), (9.02, 6.33))
    _arrow(ax, (7.75, 5.87), (8.10, 5.87))
    _arrow(ax, (3.93, 5.87), (4.30, 5.87))
    _arrow(ax, (2.23, 5.41), (2.23, 5.22))
    _arrow(ax, (3.93, 4.76), (4.30, 4.76))
    _arrow(ax, (6.02, 5.41), (6.02, 5.22))

    # Tier 3: Selected-Paper Context Layer -> Three Independent Analysis Modules
    _draw_box(ax, 0.90, 2.98, 10.20, 0.82, "Selected-Paper Context & Isolation Layer",
              "Per-Paper Isolated Vector Store (FAISS IndexFlatIP + BM25Okapi) | DocumentIsolationError Guard\nPage-Stratified Budget Selection | Parallel Downstream Branching via Centralized LLM Engine (app/ai_engine.py)",
              fc="#FEF3C7", ec="#B45309", title_color="#78350F", sub_color="#78350F", sub_size=6.8)
    _arrow(ax, (7.80, 4.30), (7.80, 3.85))
    _arrow(ax, (11.45, 5.87), (11.15, 3.39), rad=-0.28)

    _draw_box(ax, 0.45, 1.62, 3.45, 0.88, "Module 1: RAG Question Answering", "app/rag.py — Single-Paper Grounded Chat\nStrict Chunk Citations & Abstention", fc="#ECFDF5", ec="#047857", title_color="#064E3B", sub_color="#065F46", sub_size=6.8)
    _draw_box(ax, 4.28, 1.62, 3.45, 0.88, "Module 2: Paper Summarization", "app/analysis.py — 17-Part Summary Schema\nFull-Paper vs. Abstract-Only Guard", fc="#ECFDF5", ec="#047857", title_color="#064E3B", sub_color="#065F46", sub_size=6.8)
    _draw_box(ax, 8.10, 1.62, 3.45, 0.88, "Module 3: Literature Review", "app/analysis.py — Multi-Paper Synthesis\n17 Sections + 12-Column Comparison Table", fc="#ECFDF5", ec="#047857", title_color="#064E3B", sub_color="#065F46", sub_size=6.8)

    _arrow(ax, (3.20, 2.93), (2.18, 2.55))
    _arrow(ax, (6.00, 2.93), (6.00, 2.55))
    _arrow(ax, (8.80, 2.93), (9.82, 2.55))

    # Tier 4: Verification -> Export & UI Output
    _draw_box(ax, 1.40, 0.65, 4.50, 0.68, "Evidence & Citation Verification Layer", "Numeric Grounding | Foreign arXiv ID Block | Quote-Page Alignment", fc="#F1F5F9", ec="#0F172A", sub_size=7.0)
    _draw_box(ax, 6.35, 0.65, 4.45, 0.68, "Validated Outputs & Document Exports", "UI Responses | SQLite Cache | Markdown & ReportLab PDF", fc="#EFF6FF", ec="#1D4ED8", sub_size=7.0)

    _arrow(ax, (2.18, 1.60), (2.90, 1.38))
    _arrow(ax, (6.00, 1.60), (4.20, 1.38))
    _arrow(ax, (9.82, 1.60), (4.80, 1.38))
    _arrow(ax, (5.95, 0.99), (6.30, 0.99))

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig1_system_architecture.{ext}", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig2() -> None:
    """Builds Figure 2: ResearchX Operational Workflow vs. Three-Module Evaluation Pipeline."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    # Flow 1 Box: Operational End-to-End Runtime Workflow (Top half)
    op_bg = FancyBboxPatch(
        (0.25, 3.60), 11.50, 2.75,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.2, zorder=1,
    )
    ax.add_patch(op_bg)
    ax.text(0.45, 6.12, "(a) Operational Runtime Workflow (End-to-End Execution Pipeline)",
            fontsize=9.2, fontweight="bold", color="#0F172A", va="center", ha="left")

    # Top row (6 stages L->R)
    op_row1 = [
        (0.45, 4.95, 1.65, 0.80, "1. PDF Ingestion", "50MB + SHA-256"),
        (2.35, 4.95, 1.65, 0.80, "2. Extraction", "PyMuPDF sort=True"),
        (4.25, 4.95, 1.65, 0.80, "3. Cleaning", "Author/DOI/arXiv"),
        (6.15, 4.95, 1.65, 0.80, "4. Chunking", "800ch / 150 ovlp"),
        (8.05, 4.95, 1.65, 0.80, "5. Metadata DB", "SQLite + 4-Tier"),
        (9.95, 4.95, 1.60, 0.80, "6. Embeddings", "MiniLM 384-D"),
    ]
    for x, y, w, h, t, s in op_row1:
        _draw_box(ax, x, y, w, h, t, s, fc="#FFFFFF", ec="#1E293B", title_size=8.2, sub_size=6.8)
    for i in range(len(op_row1) - 1):
        x1, y1, w1, h1, *_ = op_row1[i]
        x2, *_ = op_row1[i + 1]
        _arrow(ax, (x1 + w1 + 0.04, y1 + h1 / 2), (x2 - 0.04, y1 + h1 / 2))

    # Bottom row of Operational Flow (5 stages R->L or L->R clearly aligned under 6)
    op_row2 = [
        (9.50, 3.82, 2.05, 0.80, "7. Search & Selection", "FTS5 BM25 + FAISS", "#EFF6FF", "#1D4ED8"),
        (7.15, 3.82, 2.10, 0.80, "8. Context Build", "Isolated Store / Budget", "#FFFFFF", "#1E293B"),
        (4.85, 3.82, 2.05, 0.80, "9. LLM Processing", "Structured JSON Gen", "#FFFFFF", "#1E293B"),
        (2.60, 3.82, 2.00, 0.80, "10. Verification", "Numeric / Citation", "#FFFFFF", "#1E293B"),
        (0.45, 3.82, 1.90, 0.80, "11. User Output", "UI / Markdown / PDF", "#EFF6FF", "#1D4ED8"),
    ]
    _arrow(ax, (10.75, 4.90), (10.75, 4.67))
    for x, y, w, h, t, s, fc, ec in op_row2:
        _draw_box(ax, x, y, w, h, t, s, fc=fc, ec=ec, title_size=8.2, sub_size=6.8)
    for i in range(len(op_row2) - 1):
        x1, y1, w1, h1, *_ = op_row2[i]
        x2, _, w2, *_ = op_row2[i + 1]
        _arrow(ax, (x1 - 0.04, y1 + h1 / 2), (x2 + w2 + 0.04, y1 + h1 / 2))

    # Flow 2 Box: Three-Module Evaluation Framework (Bottom half)
    ev_bg = FancyBboxPatch(
        (0.25, 0.25), 11.50, 3.05,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#FFFFFF", edgecolor="#047857", linewidth=1.3, zorder=1,
    )
    ax.add_patch(ev_bg)
    ax.text(0.45, 3.06, "(b) Three-Module Evaluation Flow (Operational Search & Retrieval Excluded from Evaluation Benchmarks)",
            fontsize=8.8, fontweight="bold", color="#064E3B", va="center", ha="left")

    # Left: Outputs -> Right: Verified Metric Targets
    _draw_box(ax, 0.50, 2.00, 3.15, 0.72, "Module 1: RAG Q&A Output", "24 Questions / 12 Real PDFs", fc="#ECFDF5", ec="#047857", title_size=8.4, sub_size=6.9)
    _draw_box(ax, 4.20, 2.00, 7.35, 0.72, "Module 1 Evaluation: Faithfulness & Citation Accuracy",
              "Retrieved-Chunk Support: Faithfulness = 0.8952 (94/105)\nValid Paper/Page & Quote Support: Citation Accuracy = 0.9459 (35/37) | 12/12 Abstention",
              fc="#F8FAFC", ec="#0F172A", title_size=8.2, sub_size=6.5)
    _arrow(ax, (3.70, 2.36), (4.15, 2.36), color="#047857")

    _draw_box(ax, 0.50, 1.15, 3.15, 0.72, "Module 2: Summary Output", "10 Multi-Domain PDFs", fc="#ECFDF5", ec="#047857", title_size=8.4, sub_size=6.9)
    _draw_box(ax, 4.20, 1.15, 7.35, 0.72, "Module 2 Evaluation: Factual Accuracy",
              "Atomic Claim Audit vs. Full PyMuPDF Source Text: Factual Accuracy = 0.9322 (344/369)\nNumeric Consistency, Split Qualification & Attribution Verification",
              fc="#F8FAFC", ec="#0F172A", title_size=8.2, sub_size=6.5)
    _arrow(ax, (3.70, 1.51), (4.15, 1.51), color="#047857")

    _draw_box(ax, 0.50, 0.35, 3.15, 0.70, "Module 3: Review Output", "2 Five-Paper Reviews (10 PDFs)", fc="#ECFDF5", ec="#047857", title_size=8.4, sub_size=6.9)
    _draw_box(ax, 4.20, 0.35, 7.35, 0.70, "Module 3 Evaluation: Faithfulness, Citation Accuracy & Factual Accuracy",
              "Faithfulness = 0.9806 (101/103) | Citation Accuracy = 0.9726 (71/73) | Factual Accuracy = 0.9223 (95/103)",
              fc="#F8FAFC", ec="#0F172A", title_size=8.2, sub_size=6.5)
    _arrow(ax, (3.70, 0.70), (4.15, 0.70), color="#047857")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig2_workflow_evaluation.{ext}", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1()
    generate_fig2()
    print(f"Generated Fig 1 and Fig 2 (PNG/PDF/SVG) inside {OUT_DIR}")
