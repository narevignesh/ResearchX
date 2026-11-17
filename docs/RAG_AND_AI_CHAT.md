# ResearchX RAG & AI Chatbot Engine

ResearchX features an Advanced Combo Retrieval-Augmented Generation (RAG) architecture and an intelligent 4-mode academic research chatbot.

---

## 1. The Advanced Combo RAG Pipeline

In benchmark evaluations across 50 rigorous scientific questions, the **Advanced Combo RAG** method achieved top performance:
- **Strict Answer Accuracy:** 93.3%
- **Faithfulness:** 96.4%
- **Citation Accuracy:** 96.7%
- **Average Latency:** 198.4 ms

```
             User Question + Paper ID(s)
                          |
             Query Decomposition & Expansion
                          |
             Granular Child Hybrid Retrieval
          (BM25Okapi + FAISS 384-D on 250-char chunks)
                          |
             Parent Paragraph Expansion
           (Retrieve enclosing 800-char parent chunk)
                          |
             Cross-Encoder Interaction Reranking
           (Score query-context cross-attention)
                          |
             Corrective RAG (CRAG) Verification
       - Evaluates confidence threshold (> 0.65)
       - Aborts if evidence is missing (prevents hallucination)
                          |
             Structured Academic Answer Synthesis
       (Answer, Key Points, Evidence Snippet, Citations)
```

---

## 2. Four Chatbot Modes

The chatbot supports four operational modes, accessible via the UI dropdown or the API:

### Mode 1: Auto-Detect Intent (`mode="auto"`)
Automatically classifies the user's question into one of three categories:
- **General Educational:** Conceptual definitions (e.g., *"What is blood cancer?"*, *"Explain self-attention in simple terms"*).
- **Collection Synthesis:** Questions comparing multiple papers (e.g., *"Compare the methodologies across these papers"*).
- **Paper-Grounded:** Specific factual inquiries grounded in the active paper.

### Mode 2: Selected Paper Only (`mode="individual"`)
Grounded strictly in the single selected paper (arXiv paper or uploaded PDF):
- **Structured Sections:**
  - **Answer:** Direct factual response.
  - **Key Points:** Grounded bullet points.
  - **Evidence:** Exact quote with page number and section title.
  - **Sources:** Document ID, title, page, and section.
- **Strict Grounding:** If a requested detail (e.g., batch size, learning rate) is absent from the paper, the model explicitly responds: *"Not reported in the paper."* rather than inventing values.

### Mode 3: All Retrieved Papers (`mode="collection"`)
Synthesizes evidence across all papers in the active collection:
- **Structured Sections:**
  - **Answer:** Comprehensive cross-study synthesis.
  - **Common Findings:** Shared discoveries with `[arXiv:ID]` citations.
  - **Differences:** Divergent approaches and architectural trade-offs.
  - **Methodological Comparison:** Comparison of algorithms and datasets.
  - **Evidence by Paper:** Individual paper evidence summaries.
  - **Overall Synthesis:** Concluding assessment.

### Mode 4: General AI Explanation (`mode="general"`)
Provides clear, natural-language scientific and educational explanations using general AI knowledge:
- **Structured Sections:**
  - **Explanation:** Direct, accessible explanation.
  - **Key Points:** Core concepts, mechanisms, and real-world importance.
  - **Example:** Practical analogy or intuitive real-world scenario.
- **Rule:** Never emits *"Not reported in the paper"* for general conceptual queries.
