import os
import shutil
import time
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from backend.dataset import dataset_manager
from backend.retrieval import retrieval_engine, KeywordExtractor
from backend.arxiv import arxiv_service
from backend.pdf_processing import pdf_processor, uploaded_paper_registry
from backend.rag import rag_pipeline
from backend.research_analysis import research_analysis_service
from backend.evaluation import evaluation_engine
from backend.rag_pipelines import rag_manager
from backend.rag_evaluation import rag_evaluator, RESULTS_JSON_PATH

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        dataset_manager.load_raw_dataset()
        dataset_manager.validate_and_clean_dataset()
        dataset_manager.evaluate_quality()
        retrieval_engine.build_index()
        print("ResearchX System initialized: Dataset cleaned, FAISS & BM25 indexes ready.")
        print(f"\n{'='*64}")
        print("  ResearchX is running and ready!")
        print(f"  Access in your browser: http://localhost:{config.PORT} or http://127.0.0.1:{config.PORT}")
        print(f"  Note for Windows: Do NOT use 0.0.0.0:8000 (causes ERR_ADDRESS_INVALID)")
        print(f"{'='*64}\n")
    except Exception as e:
        print(f"Warning during startup initialization: {e}")
    yield
    print("ResearchX shutting down.")

app = FastAPI(
    title="ResearchX - AI-Based Autonomous Research Assistant",
    description="Full-stack scientific literature retrieval, RAG analysis, and experimental evaluation platform.",
    version="2.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = config.BASE_DIR / "frontend"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ==========================================
# 5 REQUIRED HTML PAGE ENDPOINTS (REFERENCE UI)
# ==========================================
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    path = STATIC_DIR / "index.html"
    return HTMLResponse(content=path.read_text(encoding="utf-8"))

@app.get("/search", response_class=HTMLResponse)
async def serve_search():
    path = STATIC_DIR / "search.html"
    return HTMLResponse(content=path.read_text(encoding="utf-8"))

@app.get("/summary", response_class=HTMLResponse)
async def serve_summary():
    path = STATIC_DIR / "summary.html"
    return HTMLResponse(content=path.read_text(encoding="utf-8"))

@app.get("/literature", response_class=HTMLResponse)
async def serve_literature():
    path = STATIC_DIR / "literature.html"
    return HTMLResponse(content=path.read_text(encoding="utf-8"))

@app.get("/evaluation", response_class=HTMLResponse)
async def serve_evaluation():
    path = STATIC_DIR / "evaluation.html"
    return HTMLResponse(content=path.read_text(encoding="utf-8"))

# Backward-compatibility alias for analysis
@app.get("/analysis", response_class=HTMLResponse)
async def serve_analysis():
    return await serve_summary()

# ==========================================
# PYDANTIC SCHEMAS
# ==========================================
class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    category_filter: Optional[str] = None
    bm25_weight: float = 0.5
    sem_weight: float = 0.5

class SummarizeRequest(BaseModel):
    paper_id: str
    summary_type: str = "detailed"

class SummarizeAllRequest(BaseModel):
    paper_ids: List[str]
    query: Optional[str] = "Research Topic"

class ChatMessage(BaseModel):
    role: str = "user"
    content: str

class ChatRequest(BaseModel):
    question: str
    paper_ids: List[str] = []
    mode: str = "auto"  # 'auto', 'individual', 'collection', 'general'
    history: List[ChatMessage] = []

class LiteratureReviewRequest(BaseModel):
    query: str
    top_k: int = 10

class CompareRequest(BaseModel):
    paper_ids: List[str]

class GapAnalysisRequest(BaseModel):
    paper_ids: List[str]

class SetRAGMethodRequest(BaseModel):
    method: str

# ==========================================
# 1. RETRIEVAL & SEARCH API ENDPOINTS
# ==========================================
@app.post("/api/search/hybrid")
async def hybrid_search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")
    
    res = retrieval_engine.hybrid_search(
        query=req.query,
        top_k=req.top_k,
        bm25_weight=req.bm25_weight,
        sem_weight=req.sem_weight,
        category_filter=req.category_filter
    )
    return res

@app.post("/api/upload/analyze-pdf")
async def analyze_uploaded_pdf(file: UploadFile = File(...)):
    """
    Workflow A: Direct Uploaded PDF Analysis.
    Validates file (<=50MB, magic bytes %PDF-), extracts metadata (title, authors, abstract,
    sections, tables, captions) via PyMuPDF font-size span analysis, registers in UploadedPaperRegistry,
    indexes chunks into DocumentChunkStore, and returns paper metadata with direct redirect URL.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF document.")
    
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="PDF exceeds maximum allowed size of 50 MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file: Missing %PDF- header.")
    
    upload_path = config.UPLOADS_DIR / f"user_{int(time.time())}_{file.filename}"
    with open(upload_path, "wb") as f:
        f.write(content)
        
    # Extract structural metadata and tables
    meta = pdf_processor.extract_metadata(upload_path)
    meta["filename"] = file.filename
    tables_captions = pdf_processor.extract_tables_and_captions(upload_path)
    meta["tables"] = tables_captions.get("tables", [])
    meta["captions"] = tables_captions.get("captions", [])
    
    # Register in registry
    record = uploaded_paper_registry.register_paper(meta)
    
    # Pre-index chunks in DocumentChunkStore for instant RAG and chat
    try:
        rag_manager.store.ensure_paper_indexed(record["id"])
    except Exception as e:
        print(f"[Uploaded PDF Indexing Warning] {e}")
        
    return {
        "success": True,
        "workflow": "uploaded_analysis",
        "paper": record,
        "redirect_url": f"/summary?paper_id={record['id']}&workflow=uploaded"
    }

@app.get("/api/upload/papers")
async def list_uploaded_papers():
    """Returns all papers registered in the local uploaded papers registry."""
    return {"papers": uploaded_paper_registry.list_papers()}

@app.get("/api/upload/paper/{paper_id}")
async def get_uploaded_paper(paper_id: str):
    """Fetches metadata for a specific uploaded paper by its upload_<hash> ID."""
    paper = uploaded_paper_registry.get_paper(paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail="Uploaded paper not found in registry.")
    return paper

@app.post("/api/search/upload-pdf")
async def upload_pdf_and_search(file: UploadFile = File(...), top_k: int = 10, workflow_mode: str = "combined"):
    """
    Workflow B & C: Upload research paper PDF.
    Extracts structured metadata, registers uploaded paper in UploadedPaperRegistry,
    extracts topics and keywords, performs hybrid retrieval on Kaggle arXiv dataset,
    and returns both the uploaded paper and retrieved corpus papers for combined synthesis.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF document.")

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="PDF exceeds maximum allowed size of 50 MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file: Missing %PDF- header.")

    upload_path = config.UPLOADS_DIR / f"user_upload_{int(time.time())}_{file.filename}"
    with open(upload_path, "wb") as f:
        f.write(content)

    # Extract metadata and register
    meta = pdf_processor.extract_metadata(upload_path)
    meta["filename"] = file.filename
    record = uploaded_paper_registry.register_paper(meta)
    
    # Pre-index for RAG
    try:
        rag_manager.store.ensure_paper_indexed(record["id"])
    except Exception as e:
        print(f"[Upload Index Warning] {e}")

    # Extract text from uploaded PDF with PyMuPDF
    ext_res = pdf_processor.extract_document(upload_path, paper_id=record["id"])
    extracted_text = ""
    if ext_res.get("success") and ext_res.get("pages"):
        first_pages = [p["text"] for p in ext_res["pages"][:3]]
        extracted_text = " ".join(first_pages)

    if not extracted_text or len(extracted_text) < 30:
        extracted_text = record.get("abstract", "") or file.filename.replace(".pdf", "").replace("_", " ").replace("-", " ")

    # Extract keywords and central topic
    q_info = KeywordExtractor.extract(extracted_text[:1200])
    detected_topic = q_info.get("primary_topic") or q_info.get("extracted_concepts", ["Computer Science"])[0]
    search_query = " ".join(q_info.get("extracted_concepts", [])[:3] + q_info.get("keywords", [])[:4]) or detected_topic

    # Retrieve relevant papers
    ret_res = retrieval_engine.hybrid_search(search_query, top_k=top_k)

    return {
        "success": True,
        "workflow": "combined" if workflow_mode == "combined" else "search_topic",
        "uploaded_paper": record,
        "filename": file.filename,
        "detected_topic": detected_topic,
        "extracted_keywords": q_info.get("keywords", []),
        "search_query_used": search_query,
        "retrieval_results": ret_res
    }

@app.get("/api/search/keywords")
async def extract_keywords(query: str):
    return KeywordExtractor.extract(query)

@app.get("/api/search/recommendations/{paper_id}")
async def get_recommendations(paper_id: str, top_k: int = 5):
    recs = retrieval_engine.recommend_similar_papers(paper_id, top_k=top_k)
    return {"paper_id": paper_id, "recommendations": recs}

# ==========================================
# 2. COMPLETE RAG SUMMARIZATION & CHAT API
# ==========================================
@app.post("/api/analysis/summarize")
async def summarize_paper(req: SummarizeRequest):
    return research_analysis_service.summarize_paper(paper_id=req.paper_id, summary_type=req.summary_type)

@app.post("/api/analysis/summarize-all")
async def summarize_all_retrieved_papers(req: SummarizeAllRequest):
    """
    Workflow 6 & 7:
    Generates an individual summary for EVERY retrieved paper AND
    ONE comprehensive combined summary synthesizing all successfully processed papers.
    """
    return research_analysis_service.summarize_all_papers(paper_ids=req.paper_ids, query=req.query)

@app.post("/api/analysis/chat")
async def research_chat(req: ChatRequest):
    """
    Intelligent research chatbot supporting Mode A (Research-Grounded),
    Mode B (General AI Educational Explanation), and automatic intent handling.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    hist_dicts = [{"role": m.role, "content": m.content} for m in req.history]
    return research_analysis_service.answer_question(
        question=req.question,
        paper_ids=req.paper_ids,
        mode=req.mode,
        history=hist_dicts
    )

@app.post("/api/analysis/qa")
async def qa_legacy(req: ChatRequest):
    return await research_chat(req)

# Alias for testing and backwards compatibility
answer_question = research_chat

@app.post("/api/analysis/compare")
async def compare_papers(req: CompareRequest):
    if len(req.paper_ids) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 papers for comparison.")
    return research_analysis_service.compare_papers(req.paper_ids)

@app.post("/api/analysis/gaps")
async def identify_research_gaps(req: GapAnalysisRequest):
    if not req.paper_ids:
        raise HTTPException(status_code=400, detail="No paper IDs supplied.")
    return research_analysis_service.identify_research_gaps(req.paper_ids)

# ==========================================
# 3. LITERATURE REVIEW API & PDF DOWNLOAD
# ==========================================
@app.post("/api/analysis/literature-review")
async def generate_literature_review(req: LiteratureReviewRequest):
    """
    Workflow 9 & 10: Generates structured literature review across all retrieved papers.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return research_analysis_service.generate_literature_review(query=req.query, top_k=req.top_k)

@app.get("/api/analysis/literature-review/pdf")
async def download_literature_review_pdf(query: str = "Scientific Research Literature Review"):
    """
    Generates and downloads literature review PDF directly.
    """
    data = research_analysis_service.generate_literature_review(query=query, top_k=10)
    if not data.get("success"):
        raise HTTPException(status_code=400, detail="Failed to synthesize literature review for export.")
    
    pdf_path = research_analysis_service.export_literature_review_pdf(data)
    clean_filename = f"ResearchX_Literature_Review_{int(time.time())}.pdf"
    return FileResponse(
        path=str(pdf_path),
        filename=clean_filename,
        media_type="application/pdf"
    )

# ==========================================
# 4. ARXIV & PDF CACHE API
# ==========================================
@app.get("/api/arxiv/metadata/{arxiv_id}")
async def get_arxiv_metadata(arxiv_id: str):
    meta = arxiv_service.fetch_metadata(arxiv_id)
    if "error" in meta:
        raise HTTPException(status_code=404, detail=meta["error"])
    return meta

@app.post("/api/arxiv/download/{arxiv_id}")
async def download_arxiv_pdf(arxiv_id: str):
    res = arxiv_service.download_pdf(arxiv_id)
    if not res.get("success"):
        raise HTTPException(status_code=502, detail=res.get("error"))
    return res

@app.get("/api/pdf/view/{paper_id}")
async def view_pdf(paper_id: str):
    # Check if paper is in local uploaded paper registry
    up = uploaded_paper_registry.get_paper(paper_id)
    if up and Path(up.get("file_path", "")).exists():
        return FileResponse(path=up["file_path"], media_type="application/pdf", filename=up.get("filename", f"{paper_id}.pdf"))

    cached = arxiv_service.get_cached_pdf_path(paper_id)
    if not cached:
        # Trigger download if not cached
        dl = arxiv_service.download_pdf(paper_id)
        if dl.get("success") and Path(dl.get("file_path", "")).exists():
            cached = Path(dl["file_path"])
        else:
            raise HTTPException(status_code=404, detail="PDF document not cached on arXiv.")
    return FileResponse(path=str(cached), media_type="application/pdf", filename=f"{paper_id}.pdf")

# ==========================================
# 5. DATASET & EVALUATION API
# ==========================================
@app.get("/api/dataset/stats")
async def get_dataset_stats():
    return dataset_manager.evaluate_quality()

@app.get("/api/dataset/papers")
async def get_papers(page: int = 1, page_size: int = 50, search: Optional[str] = None):
    if not dataset_manager.cleaned_records:
        dataset_manager.validate_and_clean_dataset()
    papers = dataset_manager.cleaned_records
    if search:
        s_lower = search.lower()
        papers = [p for p in papers if s_lower in p["title"].lower() or s_lower in p["id"]]
    total = len(papers)
    start = (page - 1) * page_size
    return {"total": total, "papers": papers[start:start + page_size]}

@app.get("/api/evaluation/retrieval")
async def get_retrieval_evaluation(top_k: int = 10, refresh: bool = False):
    if refresh or "retrieval" not in evaluation_engine.cached_results:
        return evaluation_engine.run_retrieval_evaluation(top_k=top_k)
    return evaluation_engine.cached_results["retrieval"]

@app.get("/api/evaluation/summarization")
async def get_summarization_evaluation(max_papers: int = 15, refresh: bool = False):
    if refresh or "summarization" not in evaluation_engine.cached_results:
        return evaluation_engine.run_summarization_evaluation(max_papers=max_papers)
    return evaluation_engine.cached_results["summarization"]

@app.get("/api/evaluation/performance")
async def get_performance_evaluation():
    return evaluation_engine.get_system_performance()

@app.get("/api/evaluation/export/pdf")
async def export_evaluation_pdf():
    pdf_path = evaluation_engine.export_pdf_report()
    return FileResponse(path=str(pdf_path), filename="ResearchX_Evaluation_Report.pdf", media_type="application/pdf")

@app.get("/api/evaluation/export/csv")
async def export_evaluation_csv():
    csv_path = evaluation_engine.export_csv_report()
    return FileResponse(path=str(csv_path), filename="ResearchX_Evaluation_Summary.csv", media_type="text/csv")

@app.get("/api/evaluation/export/json")
async def export_evaluation_json():
    json_path = evaluation_engine.export_json_report()
    return FileResponse(path=str(json_path), filename="ResearchX_Full_Evaluation.json", media_type="application/json")

# ==========================================
# 6. TOP 4 RAG METHODS COMPARATIVE EVALUATION & SWITCHING API
# ==========================================
@app.get("/api/rag/active-method")
async def get_active_rag_method():
    return {
        "active_method": rag_manager.active_method_name,
        "available_methods": [
            {
                "id": "advanced_combo",
                "name": "Advanced Combo (Hybrid + Parent-Child + Rerank + CRAG)",
                "description": "Production Winner: Child Hybrid RRF -> Parent Context Expansion -> Cross-Encoder Reranking -> CRAG Filter."
            },
            {
                "id": "parent_child",
                "name": "Parent-Child RAG",
                "description": "Granular child retrieval (250 chars) expanded to full parent paragraphs (1,100 chars)."
            },
            {
                "id": "hybrid_rerank",
                "name": "Hybrid + Reranking RAG",
                "description": "Hybrid candidate pool (k=15) reranked via Cross-Encoder interaction to top 5."
            },
            {
                "id": "rerank",
                "name": "Reranking RAG (Cross-Encoder)",
                "description": "Deep cross-attention scoring between user query and retrieved candidate chunks."
            },
            {
                "id": "crag",
                "name": "Corrective RAG (CRAG)",
                "description": "Confidence evaluator with query decomposition and missing-evidence abortion."
            },
            {
                "id": "hybrid",
                "name": "Hybrid RAG",
                "description": "BM25 keyword search + FAISS dense semantic search combined with Reciprocal Rank Fusion (RRF)."
            },
            {
                "id": "multi_query",
                "name": "Multi-Query RAG",
                "description": "Query expansion generating algorithmic, empirical, and conceptual sub-queries with multi-pass fusion."
            },
            {
                "id": "hyde",
                "name": "HyDE RAG",
                "description": "Hypothetical document embeddings capturing conceptual query intent."
            },
            {
                "id": "naive",
                "name": "Naive RAG (Baseline)",
                "description": "FAISS dense vector semantic search directly on chunk embeddings without reranking."
            }
        ]
    }

@app.post("/api/rag/active-method")
async def set_active_rag_method(req: SetRAGMethodRequest):
    rag_manager.set_active_method(req.method)
    return {"success": True, "active_method": rag_manager.active_method_name}

@app.get("/api/evaluation/rag-comparative")
async def get_rag_comparative_evaluation():
    if RESULTS_JSON_PATH.exists():
        import json
        with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return rag_evaluator.run_full_comparative_evaluation(max_questions=50)

@app.post("/api/evaluation/rag-comparative/run")
async def run_rag_comparative_evaluation(max_questions: int = 50):
    return rag_evaluator.run_full_comparative_evaluation(max_questions=max_questions)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=True)
