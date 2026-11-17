# ResearchX REST API Reference

ResearchX exposes a comprehensive set of RESTful endpoints via FastAPI. Interactive Swagger documentation is available at `http://localhost:8000/docs`.

---

## 1. Search & Retrieval Endpoints

### `POST /api/search/hybrid`
Performs continuous normalized hybrid retrieval across the 287k arXiv corpus.

**Request Body:**
```json
{
  "query": "transformer for medical image classification",
  "top_k": 10,
  "category_filter": null,
  "bm25_weight": 0.5,
  "sem_weight": 0.5
}
```

**Response:**
```json
{
  "query": "transformer for medical image classification",
  "total_hits": 10,
  "results": [
    {
      "paper": {
        "id": "2303.01234",
        "clean_id": "2303.01234",
        "title": "A Transformer-based Framework for Medical Image Classification",
        "authors": "J. Wang, L. Chen, et al.",
        "abstract": "...",
        "category_code": "cs.CV"
      },
      "relevance_score": 0.942,
      "confidence_score": 0.965,
      "matching_keywords": ["transformer", "medical", "image", "classification"]
    }
  ]
}
```

---

## 2. Document Upload & Ingestion Endpoints

### `POST /api/upload/analyze-pdf`
Uploads and directly analyzes a PDF research paper (Workflow A).

**Parameters (multipart/form-data):**
- `file`: PDF file ($\le 50$ MB).

**Response:**
```json
{
  "success": true,
  "workflow": "uploaded_analysis",
  "paper": {
    "id": "upload_a1b2c3d4e5",
    "title": "Cybersecurity Detection Classification with Reasoning-enabled Language Models",
    "authors": "A. Smith, B. Doe",
    "abstract": "...",
    "category_code": "Computer Science",
    "is_uploaded": true,
    "file_path": "uploads/user_17938..._cybersecurity.pdf"
  },
  "redirect_url": "/summary?paper_id=upload_a1b2c3d4e5&workflow=uploaded"
}
```

### `GET /api/upload/papers`
Returns a list of all registered user-uploaded papers.

### `GET /api/upload/paper/{paper_id}`
Returns metadata for a specific uploaded paper.

### `GET /api/pdf/view/{paper_id}`
Streams the PDF document for an uploaded paper or cached arXiv publication.

---

## 3. Summarization & Chat Endpoints

### `POST /api/analysis/summarize`
Generates a structured 19-section individual summary for a given paper.

**Request Body:**
```json
{
  "paper_id": "2303.01234",
  "summary_type": "detailed"
}
```

### `POST /api/analysis/summarize-all`
Generates individual summaries for all papers and one combined 19-section cross-paper synthesis.

**Request Body:**
```json
{
  "paper_ids": ["2303.01234", "2208.04567"],
  "query": "transformer for medical image classification"
}
```

### `POST /api/analysis/chat`
Answers questions in one of 4 modes (`auto`, `individual`, `collection`, `general`).

**Request Body:**
```json
{
  "question": "What dataset is used in this research?",
  "paper_ids": ["2303.01234"],
  "mode": "individual",
  "history": []
}
```

---

## 4. Literature Review Endpoints

### `POST /api/analysis/literature-review`
Generates a 7-Chapter literature review across retrieved publications.

**Request Body:**
```json
{
  "query": "transformer for medical image classification",
  "top_k": 10
}
```

### `GET /api/analysis/literature-review/pdf?query=...`
Generates and downloads a publication-grade ReportLab PDF report.

---

## 5. RAG Pipeline & Evaluation Endpoints

### `GET /api/rag/active-method`
Returns active and available RAG methods.

### `POST /api/rag/active-method`
Switches the active RAG method (`advanced_combo`, `parent_child`, `hybrid_rerank`, etc.).

### `GET /api/evaluation/rag-comparative`
Returns the 50-question comparative benchmark evaluation results across all 4 RAG methods.
