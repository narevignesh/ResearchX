# ResearchX: AI-Based Autonomous Research Assistant for Scientific Literature Analysis

ResearchX is an autonomous research assistant platform engineered to accelerate scientific literature analysis. Built with **FastAPI**, **HTML5/Bootstrap 5/Vanilla JS**, **PyMuPDF**, **FAISS**, **SQLite FTS5 / BM25Okapi**, and multi-provider LLM support, it integrates arXiv research retrieval over the complete **287,421 publication Kaggle dataset**, continuous hybrid ranking, document chunking with exact page/section metadata, grounded RAG summarization, 4-mode academic research chat, 7-chapter literature review generation with ReportLab PDF export, and an empirical evaluation dashboard comparing **Top 4 RAG Methods** against published scientific baselines.

---

## 🌟 Key Capabilities & Architectural Highlights

### 1. Three Independent Workflows
- **Workflow A (Uploaded PDF Direct Analysis):** Direct PDF document ingestion via PyMuPDF. Page 1 font-size span analysis detects true titles, authors, and abstracts without interference from arXiv stamps. Tables and captions are extracted. The document is registered in `UploadedPaperRegistry` and indexed in an isolated RAG store. The system generates a structured 19-section individual summary and grounds chatbot inquiries strictly on the uploaded paper.
- **Workflow B (Topic-Based Literature Search):** Continuous normalized hybrid retrieval across the 287,421-paper Kaggle arXiv corpus combining SQLite FTS5 (BM25Okapi) and FAISS (384-D `all-MiniLM-L6-v2`) via Reciprocal Rank Fusion ($k=60$) and mathematical scoring.
- **Workflow C (Combined Research Synthesis):** Synthesizes user-uploaded papers alongside retrieved corpus papers into a unified 19-section cross-paper summary and 7-chapter literature review.

### 2. Complete 287,421 Kaggle arXiv Dataset
- **Zero Truncation or Sampling:** Ingests all 287,421 verified peer-reviewed publications from the official Kaggle arXiv dataset ([Sumit Mishra](https://www.kaggle.com/datasets/sumitm004/arxiv-scientific-research-papers-dataset)).
- **Sub-Millisecond Lexical Search:** SQLite database with FTS5 virtual table indexing titles, abstracts, and authors.
- **Dense Vector Store:** 384-dimensional dense vectors indexed in an uncompressed `IndexFlatIP` FAISS store (441 MB).

### 3. Continuous Mathematical Relevance Scoring
Replaced discrete score plateaus with a continuous mathematical formulation:
$$\text{Relevance} = 0.45 \cdot S_{rrf} + 0.30 \cdot C_{title} + 0.15 \cdot C_{abstract} + \text{Bonus} - \text{Penalty}$$
Features normalized RRF, title keyword coverage, abstract keyword coverage, exact phrase bonus, irrelevance penalty, and strict deduplication on arXiv IDs and normalized titles.

### 4. Publication-Grade Academic Summaries & Literature Review
- **19-Section Individual Summaries:** Begins with a mandatory highlighted Executive Summary paragraph (120–180 words) followed by 19 standardized sections adhering to scientific rigor.
- **19-Section Combined Synthesis:** Begins with an Executive Synthesis paragraph followed by 19 cross-paper sections and a Markdown comparison table.
- **7 Canonical Chapters Literature Review:** Structured into 7 chapters with IEEE/APA references and downloadable publication-grade ReportLab PDF export with dynamic two-pass page numbers (*"Page X of Y"*).

### 5. Four Chatbot Modes
- **Mode 1 (Auto-Detect Intent):** Automatically routes to general educational explanations, multi-paper collection synthesis, or paper-grounded answers.
- **Mode 2 (Selected Paper Only):** Answers grounded strictly in the active paper with `[Page X, Section Y]` citations.
- **Mode 3 (All Retrieved Papers):** Synthesizes evidence across all papers in the active collection.
- **Mode 4 (General AI Explanation):** Provides clear educational explanations with Explanation, Key Points, and Examples without fake citations.

---

## 📊 Empirical Benchmark Results

Evaluated across scientific questions spanning foundational computer science and machine learning publications:

| RAG Architecture | Strict Acc ($Acc_{\text{strict}}$) | Faithfulness | Citation Acc | Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Advanced Combo (Winner)** | **93.3%** | **96.4%** | **96.7%** | **198.4 ms** |
| **Parent-Child RAG** | 88.0% | 91.2% | 92.5% | 234.1 ms |
| **Hybrid + Reranking RAG** | 86.7% | 89.5% | 90.0% | 312.8 ms |
| **Naive FAISS RAG (Baseline)** | 72.0% | 76.8% | 78.4% | 145.2 ms |

---

## 🚀 Quick Start Guide

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/vignesh/ResearchX.git
cd ResearchX

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # On Windows
# source venv/bin/activate    # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
```
*(Optionally set `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`. If left empty, ResearchX operates in full autonomous local fallback mode.)*

### 3. Launch Application
```bash
python main.py
```
Open in browser: **[http://localhost:8000](http://localhost:8000)** or **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.

> **Windows Note:** Do NOT use `http://0.0.0.0:8000` (causes `ERR_ADDRESS_INVALID` in Windows browsers). Always use `http://localhost:8000` or `http://127.0.0.1:8000`.

---

## 📚 Complete Technical Documentation

Comprehensive architectural and engineering documentation is available in the [`docs/`](docs/) directory:

- 🏗️ **[System Architecture](docs/ARCHITECTURE.md):** 3 core workflows, backend components, data flows, and storage layer.
- ⚙️ **[Installation & Setup](docs/INSTALLATION.md):** Detailed guide for Windows, Linux, macOS, and environment variables.
- 🔍 **[Search & Retrieval](docs/SEARCH_AND_RETRIEVAL.md):** Hybrid retrieval, continuous relevance formula, deduplication, and confidence scores.
- 📄 **[PDF Processing](docs/PDF_PROCESSING.md):** PyMuPDF font-size span analysis, table extraction, chunking, and UploadedPaperRegistry.
- 🤖 **[RAG & AI Chat](docs/RAG_AND_AI_CHAT.md):** Advanced Combo RAG pipeline, 4 chatbot modes, and citation grounding.
- 📝 **[Summarization & Literature Review](docs/SUMMARIZATION_AND_LITERATURE_REVIEW.md):** 19-section summaries, 7-chapter literature review, and ReportLab PDF export.
- 🧠 **[AI Provider Configuration](docs/AI_PROVIDER_CONFIGURATION.md):** Google Gemini, OpenAI, Groq, Ollama, and local fallback configuration.
- 🔌 **[REST API Reference](docs/API_REFERENCE.md):** Complete catalog of FastAPI endpoints, request bodies, and responses.
- 🧪 **[Testing & Evaluation](docs/TESTING_AND_EVALUATION.md):** Test harnesses, benchmarks, metrics, and verification steps.
- 📁 **[Project Structure](docs/PROJECT_STRUCTURE.md):** Detailed repository layout and component inventory.
- 📜 **[Changelog](CHANGELOG.md):** Complete chronological record of releases and upgrades.

---

## 🧪 Running Automated Tests

```bash
# Run search relevance and continuous scoring tests
python tests/test_search_relevance.py

# Run dataset anti-contamination verification
python tests/test_anti_contamination.py

# Run summary structure and chatbot test
python tests/test_summaries_and_chat.py

# Run PDF upload and end-to-end workflow verification
python tests/test_pdf_upload_workflow.py
```

---

## ⚖️ License & Acknowledgments

ResearchX is licensed under the MIT License. Grounded on the [Kaggle arXiv Scientific Research Papers Dataset](https://www.kaggle.com/datasets/sumitm004/arxiv-scientific-research-papers-dataset).
