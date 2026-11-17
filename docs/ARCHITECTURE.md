# ResearchX System Architecture

ResearchX is an autonomous, publication-grade scientific literature analysis and retrieval platform grounded on the complete 287,421-paper Kaggle arXiv scientific dataset.

## High-Level Architectural Diagram

```
+-----------------------------------------------------------------------------------+
|                                  USER INTERFACE                                    |
|   Bootstrap 5 + Vanilla JavaScript (No React, Node.js, or TypeScript complexity)   |
|   - Home (Search / Upload)   - Search Results   - Summary & Chat                  |
|   - Systematic Literature Review                - System & RAG Evaluation          |
+-----------------------------------------+-----------------------------------------+
                                          | REST API (HTTP / JSON)
+-----------------------------------------v-----------------------------------------+
|                               FASTAPI APPLICATION                                 |
|   - main.py (Routers, Lifecycle, Upload Validation, Static Assets)                |
+-------------------+---------------------+--------------------+--------------------+
                    |                     |                    |
+-------------------v----+ +--------------v-----+ +------------v----+ +-------------v-----+
| WORKFLOW A: UPLOAD     | | WORKFLOW B: TOPIC  | | WORKFLOW C: BOTH | | RAG & EVALUATION  |
| - PyMuPDF Font Spans   | | - Hybrid Retrieval | | - Joint Analysis | | - Advanced Combo  |
| - Table & Captions     | | - BM25Okapi / FTS5 | | - Multi-Paper    | | - 4 Chat Modes    |
| - UploadedPaperRegistry| | - FAISS 384-D      | |   Synthesis      | | - 50/50 Benchmark |
| - Isolated Indexing    | | - Continuous Score | | - 7-Ch Literature| | - ReportLab Export|
+------------------------+ +--------------------+ +------------------+ +-------------------+
                    |                     |                    |
+-------------------v---------------------v--------------------v--------------------+
|                                DATA & STORAGE LAYER                               |
|   - SQLite FTS5 (287k papers metadata, full-text index: dataset/researchx_papers.db) |
|   - FAISS Dense Vector Store (287k all-MiniLM-L6-v2 embeddings)                   |
|   - Uploaded Papers Registry (uploads/uploaded_papers_registry.json)              |
|   - PDF Cache & Working Directory (uploads/, dataset/arxiv_cache/)                |
+-----------------------------------------------------------------------------------+
```

---

## The Three Core Workflows

### Workflow A: Uploaded PDF Direct Analysis
1. **Upload & Validation:** The user uploads a scientific paper in PDF format. The backend validates file integrity (size $\le 50$ MB, magic bytes `%PDF-`).
2. **Structural Document Ingestion:** PyMuPDF (`fitz`) parses the document. Page 1 font-size span analysis detects the true title, authors, abstract, and section boundaries without falling victim to arXiv header stamps or copyright watermarks. Tables (`page.find_tables()`) and captions are extracted.
3. **Registry Registration:** The document is registered in `UploadedPaperRegistry` with a stable `upload_<hash>` identifier and persistent metadata in `uploads/uploaded_papers_registry.json`.
4. **Isolated RAG Store:** Chunks are generated (800-character parents, 250-character children) and indexed into a per-paper FAISS (384-D) and BM25Okapi index inside `DocumentChunkStore`.
5. **Direct Navigation:** The system navigates immediately to `/summary?paper_id=upload_<hash>&workflow=uploaded`.
6. **19-Section Individual Summary:** A publication-grade report is generated directly from the uploaded paper's text.
7. **Interactive Grounded Chat:** Chat queries are routed strictly to the uploaded paper's chunks with section/page citations.

### Workflow B: Topic-Based Literature Search
1. **Query Processing:** The user enters a research concept (e.g., *"transformer for medical image classification"*).
2. **Keyword & Concept Extraction:** `KeywordExtractor` tokenizes and extracts core scientific concepts.
3. **Calibrated Hybrid Retrieval:** Queries run concurrently against:
   - **BM25Okapi / SQLite FTS5:** Lexical matching on title and abstract.
   - **FAISS Dense Semantic Index:** 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Continuous Mathematical Scoring:** Results are fused via Reciprocal Rank Fusion (RRF, $k=60$) and scored using a continuous formula:
   $$\text{Relevance} = 0.45 \cdot S_{rrf} + 0.30 \cdot C_{title} + 0.15 \cdot C_{abstract} + \text{Bonus} - \text{Penalty}$$
5. **Deduplication:** Deduplication removes duplicate arXiv versions or identical titles.
6. **Configurable Top-K:** The user can retrieve 5, 10, 20, or 50 papers.

### Workflow C: Combined Research Synthesis
1. **Multi-Source Ingestion:** Synthesizes the user's uploaded paper alongside retrieved topic papers from the arXiv corpus.
2. **Executive Synthesis:** Generates a single authoritative synthesis paragraph (130–180 words) followed by 19 cross-paper standardized sections.
3. **Structured Comparison Table:** Generates a Markdown table comparing Document IDs, Titles, Models, Datasets, and Trade-offs.
4. **Systematic Literature Review:** Compiles a 7-Chapter literature review with downloadable ReportLab PDF and Markdown exports.
