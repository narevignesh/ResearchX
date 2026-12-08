"""
ResearchX FastAPI Application Entry Point.

Serves the 4 frontend HTML pages and exposes a clean, consistent JSON REST API
returning unified `{success, data, error}` envelopes without leaking tracebacks or keys.
"""

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config
from app.ai_engine import GeminiAPIError, ai_engine
from app.analysis import analysis_service
from app.database import init_database
from app.dataset import clean_arxiv_id, dataset_manager, is_valid_arxiv_id
from app.pdf_processor import pdf_processor, uploaded_paper_registry
from app.rag import DocumentIsolationError, rag_engine
from app.retrieval import KeywordExtractor, embedding_service, retrieval_engine


# ---------------------------------------------------------------------------
# Unified API Response Helpers
# ---------------------------------------------------------------------------
def ok(data: dict, status_code: int = 200) -> JSONResponse:
    """Returns a standardized success envelope."""
    return JSONResponse(status_code=status_code, content={"success": True, "data": data, "error": None})


def err(code: str, message: str, status_code: int = 400) -> JSONResponse:
    """Returns a standardized error envelope without exposing internal tracebacks."""
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "data": None, "error": {"code": code, "message": message}},
    )


# ---------------------------------------------------------------------------
# FastAPI Lifespan & Startup Validation
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan hook initializing SQLite tables, running non-destructive provider
    startup checks, warming the SentenceTransformer encoder, and logging dataset readiness.
    """
    init_database()
    gemini_status = config.validate_gemini_config()
    model_validation = ai_engine.validate_startup(check_remote=True)
    app.state.gemini_validation = model_validation
    try:
        embedding_service.get_model()
        embedding_loaded = True
    except Exception:
        embedding_loaded = False
    stats = dataset_manager.get_dataset_stats()
    print("=" * 64)
    print("ResearchX Starting Up")
    print(f"  Database Papers : {stats['unique_papers']:,} (FTS5: {stats['fts5_indexed_records']:,})")
    print(f"  FAISS Vectors   : {stats['faiss_indexed_records']:,} ({stats['faiss_embedding_model']}) | Encoder Ready: {embedding_loaded}")
    print(f"  LLM Providers   : {model_validation['message']} | Overall: {model_validation['status']}")
    print(f"  Browser URL     : http://localhost:{config.PORT} (or http://127.0.0.1:{config.PORT})")
    print("=" * 64)
    yield
    print("ResearchX shut down cleanly.")


app = FastAPI(
    title="ResearchX - Autonomous Scientific Literature Assistant",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    """Prevents stale browser caching of static JS/CSS and HTML pages during updates."""
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path in {
        "/", "/search", "/summary", "/literature"
    }:
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    """Request payload for hybrid paper search with optional category/exclusion filters."""

    query: str
    top_k: int = 5
    category_filter: Optional[str] = None
    exclude_paper_id: Optional[str] = None


class IndividualSummaryRequest(BaseModel):
    """Request payload for structured single-paper analysis."""

    paper_id: str
    force_refresh: bool = False


class ChatMessageSchema(BaseModel):
    """Single conversational turn entry (`user` or `assistant`)."""

    role: str = "user"
    content: str


class ChatRequest(BaseModel):
    """Request payload for Selected-Paper isolated RAG chat or General AI Assistant mode."""

    question: str
    mode: str = "individual"  # 'individual' (Selected Paper Chat) or 'general' (General AI Assistant)
    paper_ids: List[str] = []
    history: List[ChatMessageSchema] = []


class LiteratureReviewRequest(BaseModel):
    """Request payload for multi-paper comparative literature review synthesis."""

    query: str
    paper_ids: Optional[List[str]] = None
    top_k: int = 5
    force_refresh: bool = False


# ---------------------------------------------------------------------------
# HTML Page Routes
# ---------------------------------------------------------------------------
def _serve_template(filename: str) -> HTMLResponse:
    """Reads and returns a Jinja-free static HTML template from `config.TEMPLATES_DIR`."""
    path = config.TEMPLATES_DIR / filename
    return HTMLResponse(content=path.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
async def page_home():
    """Renders the ResearchX landing page and PDF upload entry point."""
    return _serve_template("index.html")


@app.get("/search", response_class=HTMLResponse)
async def page_search():
    """Renders the interactive paper search and multi-paper selection view."""
    return _serve_template("search.html")


@app.get("/summary", response_class=HTMLResponse)
async def page_summary():
    """Renders the individual paper analysis and isolated RAG chat workspace."""
    return _serve_template("summary.html")


@app.get("/literature", response_class=HTMLResponse)
async def page_literature():
    """Renders the comparative literature review and PDF/Markdown export workspace."""
    return _serve_template("literature.html")


# ---------------------------------------------------------------------------
# Health & Diagnostics
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health_check():
    """Returns safe startup validation & provider observability details (no secrets)."""
    gemini_cfg = config.validate_gemini_config()
    llm_cfg = config.validate_llm_config()
    validation = getattr(app.state, "gemini_validation", None)
    if validation is not None:
        gemini_cfg["startup_validation"] = validation
        llm_cfg["startup_validation"] = validation
    return ok({
        "status": "ok",
        "gemini": gemini_cfg,
        "llm_providers": llm_cfg,
        "provider_observability": ai_engine.get_observability_stats(),
        "dataset": dataset_manager.get_dataset_stats(),
    })


@app.get("/api/providers/status")
async def provider_status():
    """Returns safe LLM provider status, fallback counters, and latency telemetry."""
    return ok({
        "config": config.validate_llm_config(),
        "observability": ai_engine.get_observability_stats(),
    })


# ---------------------------------------------------------------------------
# Search Endpoint
# ---------------------------------------------------------------------------
@app.post("/api/search")
async def search_papers(req: SearchRequest):
    """Hybrid BM25 + Sentence-Transformer FAISS search with RRF and domain validation."""
    q = req.query.strip()
    if not q:
        return err("EMPTY_QUERY", "Please enter a research topic or query.", 400)
    top_k = max(1, min(50, int(req.top_k)))
    t0 = time.time()
    try:
        excl_paper = rag_engine.get_paper_metadata(req.exclude_paper_id) if req.exclude_paper_id else None
        data = retrieval_engine.hybrid_search(
            query=q,
            top_k=top_k,
            category_filter=req.category_filter,
            exclude_paper=excl_paper,
        )
        elapsed_ms = round((time.time() - t0) * 1000, 1)
        data["processing_time_ms"] = elapsed_ms
        return ok(data)
    except Exception as exc:
        return err("SEARCH_ERROR", f"Search could not be completed: {exc}", 500)


# ---------------------------------------------------------------------------
# PDF Upload, Concept Search & PDF Viewing
# ---------------------------------------------------------------------------
@app.post("/api/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    find_related: bool = Form(True),
    top_k: int = Form(5),
):
    """
    Validates and extracts an uploaded PDF into an isolated per-document index.
    Extracts key concepts and retrieves top_k similar Kaggle arXiv papers
    while preserving the uploaded paper distinctly as the primary record.
    """
    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        return err("INVALID_FILE_TYPE", "Only PDF files (.pdf) are supported.", 400)

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        return err("FILE_TOO_LARGE", "PDF exceeds the 50 MB size limit.", 400)
    if not content.startswith(b"%PDF-"):
        return err("INVALID_PDF_HEADER", "Invalid PDF file: missing %PDF- signature.", 400)

    safe_name = Path(filename).name
    target_path = config.UPLOADS_DIR / f"user_upload_{int(time.time())}_{safe_name}"
    with open(target_path, "wb") as f:
        f.write(content)

    k = max(1, min(20, int(top_k)))
    try:
        record = uploaded_paper_registry.register_upload(
            target_path, safe_name, allow_failed_extraction=True
        )
        if record.get("fulltext_available"):
            rag_engine.store.ensure_paper_indexed(record["canonical_id"])

        related_payload = None
        extracted_keywords: List[str] = []
        if find_related:
            seed_text = f"{record['title']}. {record['abstract'][:600]}"
            q_info = KeywordExtractor.extract(seed_text)
            extracted_keywords = q_info.get("keywords", [])
            search_query = " ".join(extracted_keywords[:6]) or record["title"]
            related_payload = retrieval_engine.hybrid_search(
                query=search_query,
                top_k=k,
                use_gemini_fallback=False,
                exclude_paper=record,
            )

        rel_results = (related_payload or {}).get("results") or []
        dup_excluded = (related_payload or {}).get("duplicates_excluded", 0)
        counts = {
            "uploaded_paper_count": 1,
            "related_paper_limit": k,
            "related_papers_count": len(rel_results),
            "duplicates_excluded": dup_excluded,
            "total_unique_papers": 1 + len(rel_results),
        }

        return ok({
            "uploaded_paper": record,
            "extracted_keywords": extracted_keywords,
            "related_search": related_payload,
            "counts": counts,
            "redirect_url": f"/search?mode=upload&upload_id={record['canonical_id']}&top_k={k}",
        })
    except ValueError as ve:
        return err("PDF_PROCESSING_ERROR", str(ve), 400)
    except Exception:
        return err("UPLOAD_FAILED", "Could not process the uploaded PDF document.", 500)


@app.get("/api/upload/papers")
async def list_uploaded_papers():
    """Returns canonical records for all uploaded PDFs currently present on disk."""
    return ok({"papers": uploaded_paper_registry.list_papers()})


@app.get("/api/upload/paper/{paper_id}")
async def get_uploaded_paper(paper_id: str):
    """Fetches metadata for a single uploaded or aliased paper by ID."""
    paper = uploaded_paper_registry.get_paper(paper_id)
    if not paper:
        return err("NOT_FOUND", f"Uploaded paper '{paper_id}' not found.", 404)
    return ok({"paper": paper})


@app.get("/api/pdf/{paper_id}")
async def view_pdf(paper_id: str):
    """Serves local uploaded PDFs or cached/downloaded arXiv PDFs inline."""
    pid = paper_id.strip()
    up = uploaded_paper_registry.get_paper(pid)
    if up and Path(up.get("file_path", "")).exists():
        return FileResponse(
            path=up["file_path"],
            media_type="application/pdf",
            filename=up.get("original_filename", f"{pid}.pdf"),
        )
    cid = clean_arxiv_id(pid)
    dl = pdf_processor.download_arxiv_pdf(cid)
    if dl.get("success") and Path(dl["file_path"]).exists():
        return FileResponse(
            path=dl["file_path"],
            media_type="application/pdf",
            filename=f"{cid.replace('/', '_')}.pdf",
        )
    if is_valid_arxiv_id(cid):
        return RedirectResponse(url=f"https://arxiv.org/pdf/{cid}.pdf", status_code=302)
    return err("PDF_NOT_FOUND", f"PDF unavailable for '{paper_id}'.", 404)


# ---------------------------------------------------------------------------
# Summarization Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/summary/individual")
async def summarize_individual(req: IndividualSummaryRequest):
    """Generates or retrieves a grounded structured analysis for one canonical paper."""
    try:
        data = analysis_service.summarize_paper(req.paper_id, force_refresh=req.force_refresh)
        return ok(data)
    except GeminiAPIError as ge:
        return err(ge.code, ge.message, ge.status_code)
    except DocumentIsolationError as de:
        return err("ISOLATION_VIOLATION", str(de), 500)
    except ValueError as ve:
        return err("INVALID_REQUEST", str(ve), 400)
    except Exception:
        return err("SUMMARY_FAILED", "Failed to generate paper summary.", 500)


# ---------------------------------------------------------------------------
# Isolated Selected-Paper & General Chatbot Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    """Routes chat queries to isolated Selected-Paper RAG or General AI Assistant mode."""
    t0 = time.time()
    try:
        history = [{"role": m.role, "content": m.content} for m in req.history]
        data = rag_engine.chat(
            question=req.question,
            mode=req.mode,
            paper_ids=req.paper_ids,
            history=history,
        )
        elapsed_ms = round((time.time() - t0) * 1000, 1)
        data["processing_time_ms"] = elapsed_ms
        return ok(data)
    except GeminiAPIError as ge:
        return err(ge.code, ge.message, ge.status_code)
    except DocumentIsolationError as de:
        return err("ISOLATION_VIOLATION", str(de), 500)
    except ValueError as ve:
        return err("INVALID_CHAT_REQUEST", str(ve), 400)
    except Exception:
        return err("CHAT_FAILED", "Chatbot could not process your question.", 500)


@app.get("/api/chat/suggested-questions")
async def suggested_questions(paper_id: Optional[str] = Query(None), topic: Optional[str] = Query(None)):
    """Returns context-aware starter questions scoped to a selected paper or topic."""
    questions = analysis_service.get_suggested_questions(paper_id=paper_id, topic=topic)
    return ok({"questions": questions})


# ---------------------------------------------------------------------------
# Systematic Literature Review & Export Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/literature-review")
async def generate_literature_review(req: LiteratureReviewRequest):
    """Synthesizes a comparative literature review across selected or retrieved papers."""
    if not req.query.strip():
        return err("EMPTY_TOPIC", "Please provide a research topic.", 400)
    try:
        data = analysis_service.generate_literature_review(
            query=req.query.strip(),
            paper_ids=req.paper_ids,
            top_k=max(1, min(20, req.top_k)),
            force_refresh=req.force_refresh,
        )
        return ok(data)
    except GeminiAPIError as ge:
        return err(ge.code, ge.message, ge.status_code)
    except ValueError as ve:
        return err("INVALID_REQUEST", str(ve), 400)
    except Exception:
        return err("LITERATURE_REVIEW_FAILED", "Failed to generate systematic literature review.", 500)


@app.get("/api/literature-review/pdf")
async def download_literature_review_pdf(
    query: str = Query(...),
    paper_ids: Optional[str] = Query(None),
    top_k: int = Query(5),
):
    """Exports the generated comparative literature review as a formatted ReportLab PDF."""
    try:
        ids = [p.strip() for p in paper_ids.split(",") if p.strip()] if paper_ids else None
        review = analysis_service.generate_literature_review(query=query, paper_ids=ids, top_k=max(1, min(20, top_k)))
        pdf_path = analysis_service.export_literature_review_pdf(review)
        return FileResponse(
            path=str(pdf_path),
            filename=pdf_path.name,
            media_type="application/pdf",
        )
    except GeminiAPIError as ge:
        return err(ge.code, ge.message, ge.status_code)
    except Exception as exc:
        return err("PDF_EXPORT_FAILED", f"Failed to export PDF: {exc}", 500)


@app.get("/api/literature-review/markdown")
async def download_literature_review_markdown(
    query: str = Query(...),
    paper_ids: Optional[str] = Query(None),
    top_k: int = Query(5),
):
    """Exports the generated comparative literature review as downloadable Markdown text."""
    try:
        ids = [p.strip() for p in paper_ids.split(",") if p.strip()] if paper_ids else None
        review = analysis_service.generate_literature_review(query=query, paper_ids=ids, top_k=max(1, min(20, top_k)))
        md_text = analysis_service.export_literature_review_markdown(review)
        return PlainTextResponse(
            content=md_text,
            headers={"Content-Disposition": 'attachment; filename="ResearchX_Literature_Review.md"'},
        )
    except GeminiAPIError as ge:
        return err(ge.code, ge.message, ge.status_code)
    except Exception as exc:
        return err("MD_EXPORT_FAILED", f"Failed to export Markdown: {exc}", 500)


def run_server():
    """Launches the Uvicorn ASGI server using configured HOST and PORT."""
    import uvicorn
    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)


if __name__ == "__main__":
    run_server()
