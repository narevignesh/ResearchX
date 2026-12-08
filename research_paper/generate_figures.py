"""Generate 6 high-resolution publication-grade IEEE diagrams for ResearchX.

Also refreshes `app/static/images/system_architecture_flow.png` so documentation
diagrams remain 100% consistent with the Groq-first + Gemini-fallback architecture.
"""

import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIG_DIR = Path(__file__).resolve().parent / "figures"
APP_FLOW_IMG = Path(__file__).resolve().parents[1] / "app" / "static" / "images" / "system_architecture_flow.png"


def _box(ax, x, y, w, h, title, subtitle="", facecolor="#f8fafc", edgecolor="#1e3a8a", title_color="#0f172a", lw=1.6, title_fs=9.6, sub_fs=8.0):
    patch = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * 0.66, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, family="DejaVu Sans", zorder=4)
        ax.text(cx, y + h * 0.28, subtitle, ha="center", va="center", fontsize=sub_fs, color="#334155", family="DejaVu Sans", zorder=4)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, family="DejaVu Sans", zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", color="#1e293b", rad=0.0, lw=1.5, lx=None, ly=None):
    kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=lw, mutation_scale=12, zorder=2)
    if rad:
        kw["connectionstyle"] = f"arc3,rad={rad}"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=kw)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#e2e8f0", alpha=0.95), family="DejaVu Sans", zorder=5)


def _new_canvas(w_in=11.5, h_in=6.2, title=""):
    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    if title:
        ax.text(0.5, 0.968, title, ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0f172a", family="DejaVu Sans")
    return fig, ax


def draw_fig1_overall_architecture():
    fig, ax = _new_canvas(12.2, 7.8, "ResearchX Layered System Architecture (FastAPI, Hybrid Retrieval & Multi-Provider LLM)")

    # Layer 1: Presentation (y=0.77..0.93)
    ax.add_patch(patches.Rectangle((0.02, 0.77), 0.96, 0.16, fc="#eff6ff", ec="#93c5fd", lw=1.2, ls="--", zorder=1))
    ax.text(0.50, 0.912, "1. Presentation Layer (4-Page Responsive Web UI)", ha="center", fontsize=9.0, fontweight="bold", color="#1d4ed8", zorder=4)
    _box(ax, 0.04, 0.79, 0.20, 0.098, "Home (/)", "Topic Input & PDF Upload", "#ffffff", "#2563eb")
    _box(ax, 0.27, 0.79, 0.21, 0.098, "Search (/search)", "Unique Selection (5/10/20)", "#ffffff", "#2563eb")
    _box(ax, 0.51, 0.79, 0.22, 0.098, "Summary & Chat", "Sectioned Summary + Q&A", "#ffffff", "#2563eb")
    _box(ax, 0.76, 0.79, 0.20, 0.098, "Literature Review", "12-Col Table, MD & PDF", "#ffffff", "#2563eb")

    # Layer 2: Core FastAPI Services (y=0.49..0.71)
    ax.add_patch(patches.Rectangle((0.02, 0.49), 0.96, 0.22, fc="#f8fafc", ec="#cbd5e1", lw=1.2, ls="--", zorder=1))
    ax.text(0.50, 0.692, "2. Core FastAPI Services Layer (app/main.py REST Endpoints)", ha="center", fontsize=9.0, fontweight="bold", color="#0f172a", zorder=4)
    _box(ax, 0.04, 0.515, 0.17, 0.145, "Hybrid Retrieval", "FTS5 BM25 Top-42\n+ MiniLM RRF Fusion", "#ecfeff", "#0e7490", title_fs=9.0, sub_fs=7.6)
    _box(ax, 0.23, 0.515, 0.17, 0.145, "PDF & Dedup Engine", "PyMuPDF Extractor\n4-Tier Canonical Match", "#ecfeff", "#0e7490", title_fs=9.0, sub_fs=7.6)
    _box(ax, 0.42, 0.515, 0.17, 0.145, "Isolated RAG Chat", "Per-Paper Chunks\nIsolation Guard", "#ecfeff", "#0e7490", title_fs=9.0, sub_fs=7.6)
    _box(ax, 0.61, 0.515, 0.17, 0.145, "Analysis & Review", "Source-Aware Summary\nVerifier & Exports", "#ecfeff", "#0e7490", title_fs=9.0, sub_fs=7.6)
    _box(ax, 0.80, 0.515, 0.16, 0.145, "Evaluation Suite", "app/evaluation.py\nJSON, CSV, MD & PDF", "#ecfeff", "#0e7490", title_fs=9.0, sub_fs=7.6)

    # Layer 3: AI & Embeddings Layer (y=0.24..0.43)
    ax.add_patch(patches.Rectangle((0.02, 0.24), 0.96, 0.19, fc="#fefce8", ec="#fde047", lw=1.2, ls="--", zorder=1))
    ax.text(0.50, 0.412, "3. AI Orchestration & Local Embeddings Layer", ha="center", fontsize=9.0, fontweight="bold", color="#854d0e", zorder=4)
    _box(ax, 0.04, 0.26, 0.27, 0.125, "Local Semantic Embedder", "all-MiniLM-L6-v2 (384-d)\nUnified Query+Doc Batch Encode", "#ffffff", "#ca8a04", title_fs=9.2, sub_fs=7.8)
    _box(ax, 0.34, 0.26, 0.62, 0.125, "Centralized LLMProviderManager (app/ai_engine.py)", "1. Groq (openai/gpt-oss-120b) -> 2. Gemini 4 Hydrogen -> 3. Gemini Flash Fallback\nInteractions API | JSON Repair | Zero-Retry on Auth/Daily Quota | Telemetry", "#fff7ed", "#c2410c", title_fs=9.2, sub_fs=7.8)

    # Layer 4: Storage Layer (y=0.02..0.18)
    ax.add_patch(patches.Rectangle((0.02, 0.02), 0.96, 0.16, fc="#f0fdf4", ec="#86efac", lw=1.2, ls="--", zorder=1))
    ax.text(0.50, 0.162, "4. Persistence & Knowledge Storage Layer", ha="center", fontsize=9.0, fontweight="bold", color="#166534", zorder=4)
    _box(ax, 0.04, 0.038, 0.28, 0.098, "SQLite WAL + FTS5 Index", "287,421 Unique Papers\n0 Duplicate Clean IDs", "#ffffff", "#15803d", title_fs=9.0, sub_fs=7.8)
    _box(ax, 0.36, 0.038, 0.28, 0.098, "Canonical & Upload Cache", "Uploaded PDF Metadata\nCached Summaries & Reviews", "#ffffff", "#15803d", title_fs=9.0, sub_fs=7.8)
    _box(ax, 0.68, 0.038, 0.28, 0.098, "Local PDF & RAG Stores", "data/uploads/*.pdf\nPage-Tagged Chunk JSONs", "#ffffff", "#15803d", title_fs=9.0, sub_fs=7.8)

    # Clean inter-layer connectors routed through empty horizontal/side spaces (no crossing labels!)
    _arrow(ax, 0.14, 0.782, 0.14, 0.715)
    _arrow(ax, 0.86, 0.782, 0.86, 0.715)
    _arrow(ax, 0.125, 0.508, 0.125, 0.435)
    _arrow(ax, 0.695, 0.508, 0.695, 0.435)
    _arrow(ax, 0.03, 0.58, 0.03, 0.11, rad=0.06)
    _arrow(ax, 0.97, 0.58, 0.97, 0.11, rad=-0.06)
    _arrow(ax, 0.50, 0.252, 0.50, 0.185)

    out_fig1 = FIG_DIR / "fig1_overall_architecture.png"
    fig.savefig(out_fig1, bbox_inches="tight", dpi=300)
    shutil.copy2(out_fig1, APP_FLOW_IMG)
    plt.close(fig)


def draw_fig2_discovery_workflow():
    fig, ax = _new_canvas(11.8, 4.9, "Hybrid Scientific Paper Discovery & RRF Reranking Workflow")
    _box(ax, 0.025, 0.59, 0.155, 0.23, "1. Query Input", "Normalized Text\n+ Spelling Fix", "#eff6ff", "#1d4ed8", title_fs=9.2, sub_fs=7.8)
    _box(ax, 0.215, 0.59, 0.17, 0.23, "2. SQLite FTS5", "BM25 Phrase + OR\nTop-42 Pool", "#ecfeff", "#0e7490", title_fs=9.2, sub_fs=7.8)
    _box(ax, 0.42, 0.59, 0.185, 0.23, "3. Domain Guards", "Disambiguation\nNoise Filter", "#fefce8", "#ca8a04", title_fs=9.2, sub_fs=7.8)
    _box(ax, 0.64, 0.59, 0.175, 0.23, "4. Batch MiniLM", "1 Forward Pass:\nQuery + Pool", "#f5f3ff", "#6d28d9", title_fs=9.2, sub_fs=7.8)
    _box(ax, 0.85, 0.59, 0.125, 0.23, "5. RRF Fusion", "Rank Blend\n+ Exact Boost", "#f0fdf4", "#15803d", title_fs=9.2, sub_fs=7.8)

    _arrow(ax, 0.185, 0.705, 0.21, 0.705)
    _arrow(ax, 0.39, 0.705, 0.415, 0.705)
    _arrow(ax, 0.61, 0.705, 0.635, 0.705)
    _arrow(ax, 0.82, 0.705, 0.845, 0.705)

    _box(ax, 0.12, 0.12, 0.29, 0.25, "Normalized Search Cache", "In-Memory Lookup / Store\nSub-Millisecond Warm Hit", "#ffffff", "#475569", title_fs=9.3, sub_fs=8.0)
    _box(ax, 0.51, 0.12, 0.43, 0.25, "Verified Top-K Output (5 / 10 / 20)", "0 Duplicate Canonical IDs | No Padding\nUploaded PDF Excluded from Related List", "#ecfdf5", "#047857", title_fs=9.3, sub_fs=8.0)

    _arrow(ax, 0.10, 0.58, 0.21, 0.378, "Cache Lookup")
    _arrow(ax, 0.912, 0.58, 0.79, 0.378, "Top-K Ranked")
    _arrow(ax, 0.418, 0.245, 0.502, 0.245, "Warm Hit")

    fig.savefig(FIG_DIR / "fig2_discovery_workflow.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def draw_fig3_pdf_processing():
    fig, ax = _new_canvas(11.6, 5.4, "PDF Upload, Structural Extraction & 4-Tier Canonical Deduplication")
    _box(ax, 0.03, 0.62, 0.18, 0.23, "Uploaded PDF File", "Binary Validation\n& SHA-256 Hash", "#eff6ff", "#1d4ed8")
    _box(ax, 0.255, 0.62, 0.21, 0.23, "PyMuPDF Extraction", "Page-by-Page Text,\nHeader/Noise Filter", "#ecfeff", "#0e7490")
    _box(ax, 0.51, 0.62, 0.22, 0.23, "Metadata Separation", "Title | Authors | Affil.\nDate | Abstract | Body", "#fefce8", "#ca8a04")
    _box(ax, 0.775, 0.62, 0.195, 0.23, "Page-Tagged Chunks", "Section Classifier\nchunk_id + doc_hash", "#f5f3ff", "#6d28d9")

    _arrow(ax, 0.215, 0.735, 0.248, 0.735)
    _arrow(ax, 0.47, 0.735, 0.503, 0.735)
    _arrow(ax, 0.735, 0.735, 0.768, 0.735)

    _box(ax, 0.04, 0.12, 0.43, 0.28, "4-Tier Canonical Deduplication Priority", "1. Normalized DOI   ->   2. Normalized arXiv ID\n3. Exact SHA-256 Hash   ->   4. Title + Authors", "#fff7ed", "#c2410c", title_fs=9.3, sub_fs=8.0)
    _box(ax, 0.59, 0.12, 0.37, 0.28, "Canonical Paper Outcome", "Single Canonical ID Assigned\nUploaded PDF Set as Primary Full-Text\nPreserves External Ref | No Duplicates", "#f0fdf4", "#15803d", title_fs=9.3, sub_fs=8.0)

    _arrow(ax, 0.58, 0.612, 0.31, 0.408, "Match vs DB")
    _arrow(ax, 0.478, 0.26, 0.582, 0.26, "Match / New")
    _arrow(ax, 0.87, 0.612, 0.83, 0.408, "Link Store")

    fig.savefig(FIG_DIR / "fig3_pdf_processing.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def draw_fig4_rag_workflow():
    fig, ax = _new_canvas(11.6, 5.4, "Isolated Single-Paper RAG & Citation Verification Pipeline")
    _box(ax, 0.03, 0.62, 0.185, 0.23, "User Question", "Individual Paper Mode\nTarget canonical_id", "#eff6ff", "#1d4ed8")
    _box(ax, 0.255, 0.62, 0.225, 0.23, "Per-Paper Store Lock", "Strict paper_id + hash\nIsolationError Guard", "#fef2f2", "#b91c1c")
    _box(ax, 0.52, 0.62, 0.21, 0.23, "Hybrid Chunk Scorer", "Lexical Overlap +\nMiniLM Cosine Top-K", "#ecfeff", "#0e7490")
    _box(ax, 0.77, 0.62, 0.20, 0.23, "Source Mode Check", "PDF Full-Text vs\nAbstract-Only Rules", "#fefce8", "#ca8a04")

    _arrow(ax, 0.22, 0.735, 0.248, 0.735)
    _arrow(ax, 0.485, 0.735, 0.513, 0.735)
    _arrow(ax, 0.735, 0.735, 0.763, 0.735)

    _box(ax, 0.06, 0.12, 0.38, 0.27, "LLMProviderManager Generation", "Groq -> Hydrogen -> Gemini Flash\nStrict Evidence-Only JSON Schema", "#fff7ed", "#c2410c")
    _box(ax, 0.56, 0.12, 0.39, 0.27, "Citation & Numeric Verifier", "Rejects Foreign IDs & Ungrounded Numbers\nBlocks Page Citations in Abstract Mode", "#f0fdf4", "#15803d")

    _arrow(ax, 0.87, 0.612, 0.34, 0.398, "Grounded Evidence")
    _arrow(ax, 0.448, 0.255, 0.552, 0.255, "Draft JSON")

    fig.savefig(FIG_DIR / "fig4_rag_workflow.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def draw_fig5_groq_gemini_fallback():
    fig, ax = _new_canvas(12.2, 6.2, "3-Tier Provider Failover: Groq -> Gemini 4 Hydrogen -> Gemini Flash")
    # Row 1 (y=0.69..0.88): Request -> Groq Primary -> JSON/Text Check -> Verified Output
    _box(ax, 0.025, 0.69, 0.175, 0.19, "LLM Request", "generate_text()\nor generate_json()", "#eff6ff", "#1d4ed8", title_fs=9.4, sub_fs=7.8)
    _box(ax, 0.245, 0.69, 0.22, 0.19, "1. Primary: Groq API", "openai/gpt-oss-120b\nKey & Quota Check", "#fff7ed", "#c2410c", title_fs=9.4, sub_fs=7.8)
    _box(ax, 0.52, 0.69, 0.185, 0.19, "JSON Repair Check", "Fence Strip &\nSchema Check", "#f5f3ff", "#6d28d9", title_fs=9.4, sub_fs=7.8)
    _box(ax, 0.755, 0.69, 0.22, 0.19, "Verified Output", "Backend Telemetry Only\n(Hidden in Web UI)", "#f0fdf4", "#15803d", title_fs=9.4, sub_fs=7.8)

    # Row 2 (y=0.36..0.55): Error Classifier -> Secondary Gemini 4 Hydrogen -> Fallback Gemini Flash
    _box(ax, 0.245, 0.36, 0.22, 0.19, "Error Classifier", "Transient Retry (5xx)\nZero-Retry (401/Quota)", "#fefce8", "#ca8a04", title_fs=9.4, sub_fs=7.8)
    _box(ax, 0.52, 0.36, 0.225, 0.19, "2. Gemini 4 Hydrogen", "Interactions API\nthinking_level=high", "#ecfeff", "#0e7490", title_fs=9.4, sub_fs=7.8)
    _box(ax, 0.77, 0.36, 0.205, 0.19, "3. Gemini Flash", "gemini-3.5-flash-lite\nFinal Fallback", "#e0e7ff", "#3730a3", title_fs=9.4, sub_fs=7.8)

    # Row 3 (y=0.05..0.22): ALL_PROVIDERS_FAILED
    _box(ax, 0.52, 0.05, 0.225, 0.17, "ALL_PROVIDERS_FAILED", "Clean LLMProviderError\nSurface Real Cause", "#fef2f2", "#b91c1c", title_fs=9.2, sub_fs=7.8)

    # Clean non-overlapping arrows
    _arrow(ax, 0.205, 0.785, 0.238, 0.785)
    _arrow(ax, 0.47, 0.785, 0.513, 0.785, "Raw OK")
    _arrow(ax, 0.71, 0.785, 0.748, 0.785, "Valid")
    _arrow(ax, 0.355, 0.682, 0.355, 0.558, "Fail")
    _arrow(ax, 0.585, 0.682, 0.43, 0.558, "Bad JSON")
    _arrow(ax, 0.47, 0.455, 0.513, 0.455, "Tier 2")
    _arrow(ax, 0.75, 0.455, 0.766, 0.455, "Tier 3")
    _arrow(ax, 0.69, 0.558, 0.83, 0.682, "OK")
    _arrow(ax, 0.87, 0.558, 0.87, 0.682, "OK")
    _arrow(ax, 0.63, 0.352, 0.63, 0.228, "All Failed")

    fig.savefig(FIG_DIR / "fig5_groq_gemini_fallback.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def draw_fig6_e2e_evaluation():
    fig, ax = _new_canvas(11.4, 5.4, "ResearchX Unified Evaluation Architecture (app/evaluation.py Categories A-H)")
    _box(ax, 0.04, 0.65, 0.24, 0.21, "A & C. Data / PDF Dedup", "287,421 Read-Only Rows\nPyMuPDF & 4-Tier Dedup", "#eff6ff", "#1d4ed8")
    _box(ax, 0.33, 0.65, 0.30, 0.21, "B. Retrieval Benchmarks", "25 DB-Verified Queries\nBM25 vs Pool vs Hybrid RRF", "#ecfeff", "#0e7490")
    _box(ax, 0.68, 0.65, 0.28, 0.21, "D–H. RAG, Review & E2E", "5-Paper Summary/Review\nQA_01..QA_07 & 3-Tier LLM", "#fefce8", "#ca8a04")

    _arrow(ax, 0.285, 0.755, 0.323, 0.755)
    _arrow(ax, 0.635, 0.755, 0.673, 0.755)

    _box(ax, 0.08, 0.14, 0.36, 0.27, "Strict Honesty & Read-Only Rules", "Full-Corpus FAISS = NOT_EVALUATED\nMissing Keys = NOT_CONFIGURED\nMeasured vs Qualitative Separation", "#fff7ed", "#c2410c")
    _box(ax, 0.54, 0.14, 0.40, 0.27, "Unified Outputs (app/reports/)", "ResearchX_COMPLETE_EVALUATION_REPORT.md\nRESULTS.json | RESULTS.csv | Report.pdf", "#f0fdf4", "#15803d")

    _arrow(ax, 0.45, 0.642, 0.30, 0.418)
    _arrow(ax, 0.82, 0.642, 0.74, 0.418)
    _arrow(ax, 0.448, 0.275, 0.532, 0.275)

    fig.savefig(FIG_DIR / "fig6_e2e_evaluation.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def generate_all():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    draw_fig1_overall_architecture()
    draw_fig2_discovery_workflow()
    draw_fig3_pdf_processing()
    draw_fig4_rag_workflow()
    draw_fig5_groq_gemini_fallback()
    draw_fig6_e2e_evaluation()
    print(f"Generated 6 figures in {FIG_DIR} and updated {APP_FLOW_IMG}")


if __name__ == "__main__":
    generate_all()
