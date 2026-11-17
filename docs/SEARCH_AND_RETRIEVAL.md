# ResearchX Search & Retrieval Engine

The ResearchX search engine performs hybrid lexical-semantic retrieval across the complete 287,421-record Kaggle arXiv scientific dataset.

---

## 1. Corpus Overview

- **Dataset Source:** [Kaggle arXiv Scientific Research Papers Dataset](https://www.kaggle.com/datasets/sumitm004/arxiv-scientific-research-papers-dataset)
- **Total Valid Records:** 287,421 verified peer-reviewed publications.
- **Primary Storage:** SQLite database (`dataset/researchx_papers.db`) with FTS5 virtual table indexing for sub-millisecond lexical full-text lookups.
- **Dense Vector Store:** FAISS IndexFlatIP index (`vector_store/arxiv_faiss.index`) holding 287,421 384-dimensional normalized dense vectors.

---

## 2. Hybrid Retrieval Architecture

ResearchX pairs lexical precision with deep semantic understanding:

```
               User Research Query
                        |
        +---------------+---------------+
        |                               |
        v                               v
  SQLite FTS5                     FAISS Vector Store
(BM25Okapi Ranking)             (Cosine Similarity / IP)
        |                               |
  Top-100 Lexical               Top-100 Semantic
        |                               |
        +---------------+---------------+
                        |
                        v
          Reciprocal Rank Fusion (RRF, k=60)
                        |
            Continuous Mathematical Scoring
                        |
          Deduplication (arXiv ID & Title)
                        |
            Configured Top-K (5, 10, 20, 50)
```

---

## 3. Continuous Mathematical Relevance Scoring

Earlier implementations used discrete score plateaus (`0.98`, `0.95`, `0.92`, `0.88`, `0.85`), which obscured fine-grained differences between retrieved papers. 

ResearchX implements a continuous, mathematically formulated relevance function:

$$\text{Relevance} = 0.45 \cdot S_{rrf} + 0.30 \cdot C_{title} + 0.15 \cdot C_{abstract} + \text{Bonus} - \text{Penalty}$$

### Components:
1. **$S_{rrf}$ (Normalized RRF Score):**
   $$RRF(d) = \sum_{m \in \{bm25, faiss\}} \frac{1}{60 + \text{rank}_m(d)}$$
   Normalized linearly by dividing by the theoretical maximum single-rank score: $\frac{2}{61} \approx 0.03278$.
2. **$C_{title}$ (Title Concept Coverage):**
   The proportion of extracted query keywords found directly in the paper's title:
   $$C_{title} = \frac{|\text{Keywords} \cap \text{Tokens}(\text{Title})|}{|\text{Keywords}|}$$
3. **$C_{abstract}$ (Abstract Concept Coverage):**
   The proportion of extracted query keywords found in the paper's abstract:
   $$C_{abstract} = \frac{|\text{Keywords} \cap \text{Tokens}(\text{Abstract})|}{|\text{Keywords}|}$$
4. **Exact Phrase Bonus (+0.10):**
   Granted if the exact multi-word query string appears contiguously in the title or abstract.
5. **Irrelevance Penalty (-0.25):**
   Applied if fewer than 20% of query keywords appear in the document text, preventing semantically drifting papers from dominating the top-k rankings.
6. **Bounds:** The score is clamped strictly to the continuous interval $[0.05, 0.99]$.

---

## 4. Confidence Score

Every retrieved result includes a computed `confidence_score` reflecting:
- High agreement between lexical and semantic ranks.
- Title keyword concentration.
- Density of domain terminology.

---

## 5. Deduplication & Anti-Contamination

- **arXiv ID Deduplication:** Normalizes prefixes (`abs-`, `arXiv:`) and version numbers (e.g., `2303.01234v1` $\rightarrow$ `2303.01234`).
- **Normalized Title Deduplication:** Lowercases, strips punctuation, and collapses whitespace to ensure that identical papers appearing under slight typographical variations are never duplicated in the user's results.
- **Top-K Options:** Users can retrieve 5, 10, 20, or 50 papers via the frontend selector or API request.
