# ResearchX Project Structure

```
ResearchX/
├── backend/                              # Core Python backend modules
│   ├── arxiv.py                          # arXiv download, caching, and metadata client
│   ├── dataset.py                        # Dataset cleaning, SQLite FTS5 connection, stats
│   ├── evaluation.py                     # Retrieval and summarization evaluation metrics
│   ├── pdf_processing.py                 # PyMuPDF font-size span analysis, tables, registry
│   ├── rag_evaluation.py                 # 50-question RAG benchmark evaluator
│   ├── rag_pipelines.py                  # Top 4 RAG architectures, chunk stores, FAISS
│   ├── rag.py                            # Unified RAG coordinator & LLM abstraction
│   ├── research_analysis.py              # 19-sec summaries, 7-ch literature review, chatbot
│   └── retrieval.py                      # Continuous normalized hybrid scoring, BM25, FAISS
├── frontend/                             # Pure HTML, CSS, JavaScript & Bootstrap 5
│   ├── css/
│   │   └── style.css                     # Custom styling, responsive layouts, badges
│   ├── js/
│   │   └── app.js                        # State manager, API client, Markdown renderer
│   ├── evaluation.html                   # System & RAG comparative evaluation UI
│   ├── index.html                        # Home page: Search by Topic / Upload PDF
│   ├── literature.html                   # Systematic 7-Chapter literature review UI
│   ├── search.html                       # Hybrid retrieval results with sorting & filters
│   └── summary.html                      # Split-screen 19-sec summaries & 4-mode chatbot
├── dataset/                              # Primary scientific repository
│   ├── researchx_papers.db               # SQLite database with FTS5 index (287k papers)
│   └── arXiv_scientific_dataset.csv      # Raw downloaded Kaggle arXiv dataset
├── vector_store/                         # FAISS dense vector store
│   └── arxiv_faiss.index                 # 384-dimensional IndexFlatIP FAISS index
├── uploads/                              # User uploaded PDFs & persistent registry
│   └── uploaded_papers_registry.json     # Registry of uploaded papers with metadata
├── results/                              # Generated evaluation benchmarks & PDF reports
│   ├── rag_benchmark_50.json             # 50-question comparative benchmark results
│   ├── rag_comparative_results.json      # Full evaluation outputs
│   └── rag_comparative_summary.csv       # Tabular metric comparison
├── archive/                              # Archived prototype files (retired)
│   ├── generate_dataset.py               # Pre-Kaggle synthetic CSV generator
│   ├── test_researchx.py                 # Pre-Kaggle synthetic CSV test script
│   └── README.md                         # Documentation of archived components
├── docs/                                 # Complete canonical documentation
│   ├── ARCHITECTURE.md                   # System architecture and data flows
│   ├── INSTALLATION.md                   # Installation & setup guide
│   ├── SEARCH_AND_RETRIEVAL.md           # Continuous scoring formula and hybrid engine
│   ├── PDF_PROCESSING.md                 # PyMuPDF font-size analysis & table extraction
│   ├── RAG_AND_AI_CHAT.md                # 4 chatbot modes and Advanced Combo RAG
│   ├── SUMMARIZATION_AND_LITERATURE_REVIEW.md # 19-sec summaries & 7-chapter literature review
│   ├── AI_PROVIDER_CONFIGURATION.md      # LLM provider settings (Gemini, Groq, Ollama)
│   ├── API_REFERENCE.md                  # RESTful endpoint documentation
│   ├── TESTING_AND_EVALUATION.md         # Testing harness and benchmark verification
│   └── PROJECT_STRUCTURE.md              # Detailed repository layout
├── tests/                                # Automated test suite
│   ├── test_anti_contamination.py        # Dataset hygiene verification
│   ├── test_pdf_upload_workflow.py       # Uploaded PDF direct analysis test
│   ├── test_search_relevance.py          # BM25 + FAISS hybrid scoring test
│   └── test_summaries_and_chat.py        # 19-section summary and chatbot test
├── .env.example                          # Environment configuration template
├── .gitignore                            # Git ignore file (excludes 2.5 GB binaries)
├── CHANGELOG.md                          # Chronological record of updates
├── config.py                             # Central application configuration
├── main.py                               # FastAPI entrypoint and REST endpoints
├── README.md                             # Main project README
└── requirements.txt                      # Python dependencies
```
