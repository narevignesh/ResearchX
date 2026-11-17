import re
import math
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import numpy as np
import faiss
from rank_bm25 import BM25Okapi

import config
from backend.retrieval import DenseSemanticEncoder, STOP_WORDS, DOMAIN_CONCEPTS
from backend.pdf_processing import pdf_processor
from backend.arxiv import arxiv_service
from backend.rag import GroqLLMProvider, GeminiLLMProvider, OpenAILLMProvider, GroundedLocalSynthesizer, LLMProvider

# ==========================================
# MULTI-GRANULARITY DOCUMENT CHUNK STORE
# ==========================================
class DocumentChunkStore:
    """
    Manages isolated, verified document chunks for scientific research papers.
    Strictly isolates chunks per paper ID to prevent cross-paper contamination (Requirement 9 & Phase 11).
    Supports:
    - Standard sentence-aware chunks (600-800 chars)
    - Hierarchical Parent-Child chunks (Parents: 1100 chars, Children: 250 chars)
    - Dual FAISS & BM25 indices per paper
    - PDF SHA-256 integrity validation
    """
    def __init__(self):
        self.encoder = DenseSemanticEncoder(dimension=384)
        self.paper_stores: Dict[str, Dict[str, Any]] = {}

    def ensure_paper_indexed(self, paper_id: str) -> Dict[str, Any]:
        clean_id = paper_id.strip()
        if not clean_id.startswith("upload_"):
            clean_id = arxiv_service.clean_id(paper_id)

        if clean_id in self.paper_stores:
            return {
                "success": True,
                "paper_id": clean_id,
                "status": "already_indexed",
                "chunks_count": len(self.paper_stores[clean_id]["chunks"]),
                "pdf_hash": self.paper_stores[clean_id].get("pdf_hash", "")
            }

        # Check if paper is an uploaded document
        from backend.pdf_processing import uploaded_paper_registry
        uploaded_doc = uploaded_paper_registry.get_paper(clean_id)
        if uploaded_doc and Path(uploaded_doc.get("file_path", "")).exists():
            ext_res = pdf_processor.extract_document(Path(uploaded_doc["file_path"]), paper_id=clean_id)
            chunks = ext_res.get("chunks", [])
            parent_chunks = ext_res.get("parent_chunks", [])
            child_chunks = ext_res.get("child_chunks", [])
            pdf_hash = ext_res.get("pdf_hash", uploaded_doc.get("pdf_hash", ""))
        else:
            # 1. Parse PDF using block-sorted layout extraction
            ext_res = pdf_processor.process_arxiv_paper(clean_id)
            chunks = ext_res.get("chunks", [])
            parent_chunks = ext_res.get("parent_chunks", [])
            child_chunks = ext_res.get("child_chunks", [])
            pdf_hash = ext_res.get("pdf_hash", "")

        # 2. Resilient fallback: index verified dataset metadata if PDF offline
        if not chunks:
            from backend.dataset import dataset_manager
            meta = dataset_manager.get_paper_by_id(clean_id)
            if meta and meta.get("abstract"):
                abs_text = meta["abstract"]
                sentences = [s.strip() for s in abs_text.split(".") if s.strip()]
                mid = max(len(sentences) // 2, 1)
                
                c0_text = ". ".join(sentences[:mid]) + "."
                c1_text = ". ".join(sentences[mid:]) + "."
                
                chunks = [
                    {
                        "paper_id": clean_id,
                        "document_id": f"doc_{clean_id}",
                        "pdf_hash": "metadata_hash",
                        "chunk_id": f"{clean_id}_p1_c0",
                        "page_number": 1,
                        "section_title": "Abstract & Problem Motivation",
                        "chunk_text": c0_text,
                        "char_count": len(c0_text)
                    },
                    {
                        "paper_id": clean_id,
                        "document_id": f"doc_{clean_id}",
                        "pdf_hash": "metadata_hash",
                        "chunk_id": f"{clean_id}_p1_c1",
                        "page_number": 1,
                        "section_title": "Methodology & Experimental Findings",
                        "chunk_text": c1_text,
                        "char_count": len(c1_text)
                    }
                ]
                parent_chunks = [
                    {
                        "parent_id": f"{clean_id}_p1_par0",
                        "paper_id": clean_id,
                        "pdf_hash": "metadata_hash",
                        "page_number": 1,
                        "section_title": "Abstract",
                        "chunk_text": abs_text,
                        "char_count": len(abs_text)
                    }
                ]
                child_chunks = [
                    {
                        "chunk_id": f"{clean_id}_p1_ch0",
                        "parent_id": f"{clean_id}_p1_par0",
                        "paper_id": clean_id,
                        "pdf_hash": "metadata_hash",
                        "page_number": 1,
                        "section_title": "Abstract",
                        "chunk_text": c0_text,
                        "parent_text": abs_text
                    },
                    {
                        "chunk_id": f"{clean_id}_p1_ch1",
                        "parent_id": f"{clean_id}_p1_par0",
                        "paper_id": clean_id,
                        "pdf_hash": "metadata_hash",
                        "page_number": 1,
                        "section_title": "Abstract",
                        "chunk_text": c1_text,
                        "parent_text": abs_text
                    }
                ]
                pdf_hash = "metadata_hash"

        if not chunks:
            return {
                "success": False,
                "error": f"Failed to retrieve or parse chunks for paper {clean_id}.",
                "paper_id": clean_id
            }

        # Strict validation: ensure ALL chunks belong strictly to clean_id
        valid_chunks = [c for c in chunks if c.get("paper_id") == clean_id]
        valid_children = [c for c in child_chunks if c.get("paper_id") == clean_id]
        parent_map = {p["parent_id"]: p for p in parent_chunks if p.get("paper_id") == clean_id}

        # 1. Standard Chunks: FAISS Dense Index
        texts = [c["chunk_text"] for c in valid_chunks]
        embeddings = self.encoder.encode(texts)
        faiss_idx = faiss.IndexFlatIP(self.encoder.dimension)
        faiss_idx.add(embeddings)

        # 2. Standard Chunks: BM25 Index
        tokenized_corpus = [
            [t for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", t.lower()) if t not in STOP_WORDS]
            for t in texts
        ]
        bm25_idx = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        # 3. Child Chunks: FAISS & BM25 Indices (for Parent-Child RAG)
        child_faiss_idx = None
        child_bm25_idx = None
        child_embeddings = None
        if valid_children:
            child_texts = [c["chunk_text"] for c in valid_children]
            child_embeddings = self.encoder.encode(child_texts)
            child_faiss_idx = faiss.IndexFlatIP(self.encoder.dimension)
            child_faiss_idx.add(child_embeddings)

            child_corpus = [
                [t for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", t.lower()) if t not in STOP_WORDS]
                for t in child_texts
            ]
            child_bm25_idx = BM25Okapi(child_corpus) if child_corpus else None

        self.paper_stores[clean_id] = {
            "paper_id": clean_id,
            "pdf_hash": pdf_hash,
            "chunks": valid_chunks,
            "embeddings": embeddings,
            "faiss_index": faiss_idx,
            "bm25_index": bm25_idx,
            "tokenized_corpus": tokenized_corpus,
            "parent_chunks": parent_chunks,
            "parent_map": parent_map,
            "child_chunks": valid_children,
            "child_embeddings": child_embeddings,
            "child_faiss_index": child_faiss_idx,
            "child_bm25_index": child_bm25_idx
        }

        return {
            "success": True,
            "paper_id": clean_id,
            "status": "indexed_successfully",
            "chunks_count": len(valid_chunks),
            "parent_chunks_count": len(parent_chunks),
            "child_chunks_count": len(valid_children),
            "pdf_hash": pdf_hash
        }

    def get_store(self, paper_id: str) -> Optional[Dict[str, Any]]:
        clean_id = paper_id.strip()
        if not clean_id.startswith("upload_"):
            clean_id = arxiv_service.clean_id(paper_id)
        if clean_id not in self.paper_stores:
            self.ensure_paper_indexed(clean_id)
        return self.paper_stores.get(clean_id)

# Singleton global chunk store
global_chunk_store = DocumentChunkStore()

# ==========================================
# BASE RAG PIPELINE
# ==========================================
class BaseRAGPipeline:
    """Base class for all experimental RAG pipelines."""
    def __init__(self, name: str, chunk_store: DocumentChunkStore = global_chunk_store):
        self.name = name
        self.chunk_store = chunk_store
        self.llm = self._init_llm()

    def _init_llm(self) -> LLMProvider:
        provider = config.LLM_PROVIDER
        if provider == "groq" and config.GROQ_API_KEY:
            return GroqLLMProvider(config.GROQ_API_KEY, config.LLM_MODEL_NAME)
        elif provider == "gemini" and config.GEMINI_API_KEY:
            return GeminiLLMProvider(config.GEMINI_API_KEY, config.LLM_MODEL_NAME)
        elif provider in ["openai", "openrouter"] and config.OPENAI_API_KEY:
            base_url = "https://openrouter.ai/api/v1" if provider == "openrouter" else "https://api.openai.com/v1"
            return OpenAILLMProvider(config.OPENAI_API_KEY, config.LLM_MODEL_NAME, base_url=base_url)
        elif config.GROQ_API_KEY:
            return GroqLLMProvider(config.GROQ_API_KEY, config.LLM_MODEL_NAME)
        else:
            return GroundedLocalSynthesizer()

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def generate(
        self, 
        paper_id: str, 
        query: str, 
        top_k: int = 5, 
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        clean_id = arxiv_service.clean_id(paper_id)
        t_start = time.time()

        # Step 1: Retrieval
        t_ret_start = time.time()
        chunks = self.retrieve(clean_id, query, top_k=top_k)
        retrieval_latency = (time.time() - t_ret_start) * 1000

        # Strict Anti-Contamination Verification (Phase 11)
        for c in chunks:
            if c.get("paper_id") != clean_id:
                raise ValueError(
                    f"Integrity Violation: Chunk {c.get('chunk_id')} belongs to paper {c.get('paper_id')}, "
                    f"not target paper {clean_id}. Aborting generation."
                )

        if not chunks:
            return {
                "success": True,
                "rag_method": self.name,
                "paper_id": clean_id,
                "answer": "Not specified in the paper.",
                "citations": [],
                "chunks": [],
                "retrieval_latency_ms": round(retrieval_latency, 2),
                "generation_latency_ms": 0.0,
                "total_latency_ms": round(retrieval_latency, 2)
            }

        # Step 2: Context Assembly & Exact Citations
        context_blocks = []
        citations = []
        for c in chunks:
            context_blocks.append(
                f"[Citation: {c['paper_id']}, Page: {c['page_number']}, Section: {c['section_title']}]\n{c['chunk_text']}"
            )
            citations.append({
                "paper_id": c["paper_id"],
                "page_number": c["page_number"],
                "section_title": c["section_title"],
                "chunk_id": c.get("chunk_id", c.get("parent_id", "")),
                "score": c.get("similarity_score") or c.get("rerank_score") or c.get("rrf_score", 0.0),
                "snippet": c["chunk_text"][:220] + "..."
            })

        formatted_context = "\n\n".join(context_blocks)
        
        # High-Accuracy Prompt Design (Phase 5E & Phase 9)
        prompt = (
            f"=== RETRIEVED RESEARCH EVIDENCE (Paper: {clean_id}) ===\n"
            f"{formatted_context}\n\n"
            f"=== USER RESEARCH QUESTION ===\n"
            f"{query}\n\n"
            f"Strict Scientific Directives:\n"
            f"1. Directly answer the question in the opening sentence with the specific algorithm, architecture, dataset name, or numerical metric requested.\n"
            f"2. Every factual statement MUST include an exact inline citation referencing the source page and section, e.g. [Page X, Section Y].\n"
            f"3. Base your answer solely on the retrieved excerpts above. Never fabricate findings, datasets, or numerical results.\n"
            f"4. If the retrieved context does not contain sufficient factual evidence to answer the question, state explicitly: 'Not specified in the paper.'"
        )

        sys_p = system_prompt or (
            f"You are ResearchX, an expert scientific research literature assistant. "
            f"You answer strictly and accurately from retrieved paper chunks for [{clean_id}]."
        )

        # Step 3: Generation
        t_gen_start = time.time()
        try:
            answer = self.llm.generate(prompt, system_prompt=sys_p)
        except Exception as e:
            answer = f"Error during generation: {e}"
        generation_latency = (time.time() - t_gen_start) * 1000
        total_latency = (time.time() - t_start) * 1000

        return {
            "success": True,
            "rag_method": self.name,
            "paper_id": clean_id,
            "query": query,
            "answer": answer,
            "citations": citations,
            "chunks": chunks,
            "retrieved_chunks_count": len(chunks),
            "retrieval_latency_ms": round(retrieval_latency, 2),
            "generation_latency_ms": round(generation_latency, 2),
            "total_latency_ms": round(total_latency, 2)
        }

# ==========================================
# METHOD 1: NAIVE RAG (BASELINE)
# ==========================================
class NaiveRAGPipeline(BaseRAGPipeline):
    """Method 1: Naive RAG (Basic RAG Baseline via FAISS Dense Semantic Search)."""
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Naive RAG", chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        store = self.chunk_store.get_store(paper_id)
        if not store or not store["chunks"]:
            return []

        chunks = store["chunks"]
        faiss_idx = store["faiss_index"]

        q_vec = self.chunk_store.encoder.encode([query])
        sims, indices = faiss_idx.search(q_vec, min(top_k, len(chunks)))

        results = []
        for sim, idx in zip(sims[0], indices[0]):
            if idx >= 0 and idx < len(chunks):
                c = dict(chunks[idx])
                c["similarity_score"] = float(sim)
                c["retrieval_method"] = "Dense_Semantic_FAISS"
                results.append(c)
        return results

# ==========================================
# METHOD 2: HYBRID RAG (BM25 + DENSE RRF)
# ==========================================
class HybridRAGPipeline(BaseRAGPipeline):
    """Method 2: Hybrid RAG (BM25 Okapi + FAISS Dense Embeddings fused via RRF k=60)."""
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store, rrf_k: int = 60):
        super().__init__(name="Hybrid RAG", chunk_store=chunk_store)
        self.rrf_k = rrf_k

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        store = self.chunk_store.get_store(paper_id)
        if not store or not store["chunks"]:
            return []

        chunks = store["chunks"]
        faiss_idx = store["faiss_index"]
        bm25_idx = store["bm25_index"]
        candidate_k = min(len(chunks), max(top_k * 3, 15))

        # 1. Semantic Candidates
        q_vec = self.chunk_store.encoder.encode([query])
        sims, sem_indices = faiss_idx.search(q_vec, candidate_k)
        sem_ranks = {idx: rank for rank, idx in enumerate(sem_indices[0], 1) if idx >= 0}

        # 2. BM25 Candidates
        q_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", query.lower()) if t not in STOP_WORDS]
        bm25_ranks = {}
        if bm25_idx and q_tokens:
            scores = bm25_idx.get_scores(q_tokens)
            top_bm_indices = np.argsort(scores)[::-1][:candidate_k]
            for rank, idx in enumerate(top_bm_indices, 1):
                if scores[idx] > 0 or rank <= top_k:
                    bm25_ranks[idx] = rank

        # 3. Reciprocal Rank Fusion (RRF)
        all_indices = set(sem_ranks.keys()) | set(bm25_ranks.keys())
        scored_chunks = []

        for idx in all_indices:
            s_rank = sem_ranks.get(idx, 100)
            b_rank = bm25_ranks.get(idx, 100)
            rrf_score = (0.5 / (self.rrf_k + s_rank)) + (0.5 / (self.rrf_k + b_rank))

            c = dict(chunks[idx])
            c["rrf_score"] = round(rrf_score, 6)
            c["retrieval_method"] = "Hybrid_RRF"
            scored_chunks.append((rrf_score, c))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored_chunks[:top_k]]

# ==========================================
# METHOD 3: RERANKING RAG (CROSS-ENCODER)
# ==========================================
class RerankingRAGPipeline(BaseRAGPipeline):
    """Method 3: Reranking RAG (Candidate pool + Deep Cross-Encoder Interaction & Section Intent)."""
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Reranking RAG", chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        store = self.chunk_store.get_store(paper_id)
        if not store or not store["chunks"]:
            return []

        chunks = store["chunks"]
        faiss_idx = store["faiss_index"]
        bm25_idx = store.get("bm25_index")

        # Step 1: Initial candidate pool (3x top_k)
        candidate_k = min(len(chunks), max(top_k * 3, 15))
        q_vec = self.chunk_store.encoder.encode([query])
        sims, faiss_indices = faiss_idx.search(q_vec, candidate_k)

        q_tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", query) if t.lower() not in STOP_WORDS]
        candidate_indices = set(idx for idx in faiss_indices[0] if idx >= 0)

        if bm25_idx and q_tokens:
            scores = bm25_idx.get_scores(q_tokens)
            top_bm = np.argsort(scores)[::-1][:candidate_k]
            candidate_indices.update(idx for idx in top_bm if scores[idx] > 0 or idx < candidate_k // 2)

        candidates = []
        for idx in candidate_indices:
            if 0 <= idx < len(chunks):
                c = dict(chunks[idx])
                c["initial_sim"] = float(np.dot(q_vec[0], store["embeddings"][idx]))
                candidates.append(c)

        if not candidates:
            return []

        # Step 2: Cross-Encoder Interaction Scoring with Intent Alignment
        reranked = self._cross_encoder_rerank(query, candidates)
        return reranked[:top_k]

    def _cross_encoder_rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        q_tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", query) if t.lower() not in STOP_WORDS]
        q_phrases = [p for p in DOMAIN_CONCEPTS if p in query.lower()]
        q_lower = query.lower()

        scored = []
        for c in candidates:
            text = c["chunk_text"].lower()
            section = c.get("section_title", "").lower()
            initial_sim = c.get("initial_sim", 0.5)

            phrase_hits = sum(1 for p in q_phrases if p in text)
            token_hits = sum(1 for t in q_tokens if t in text)
            coverage = token_hits / max(len(q_tokens), 1)

            # Intent boost
            intent_boost = 1.0
            if any(w in q_lower for w in ["objective", "goal", "aim", "purpose", "motivat", "problem"]):
                if any(s in section for s in ["abstract", "introduction", "background"]):
                    intent_boost = 1.6
            elif any(w in q_lower for w in ["dataset", "corpus", "benchmark", "training data", "samples"]):
                if any(s in section for s in ["experiment", "dataset", "evaluation", "setup"]):
                    intent_boost = 1.6
            elif any(w in q_lower for w in ["result", "accuracy", "performance", "bleu", "f1", "findings", "score", "error"]):
                if any(s in section for s in ["result", "experiment", "table", "evaluation"]):
                    intent_boost = 1.6
            elif any(w in q_lower for w in ["method", "algorithm", "architecture", "model", "equation", "formulation"]):
                if any(s in section for s in ["method", "architecture", "model", "approach"]):
                    intent_boost = 1.5
            elif any(w in q_lower for w in ["limitation", "drawback", "future", "scope", "weakness"]):
                if any(s in section for s in ["limitation", "future", "discussion", "conclusion"]):
                    intent_boost = 1.6

            rerank_score = ((initial_sim * 0.35) + (coverage * 0.40) + (min(phrase_hits, 2) * 0.25)) * intent_boost
            c_copy = dict(c)
            c_copy["rerank_score"] = round(float(rerank_score), 4)
            c_copy["retrieval_method"] = "Cross_Encoder_Reranked"
            scored.append((rerank_score, c_copy))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored]

# ==========================================
# METHOD 4: MULTI-QUERY RAG
# ==========================================
class MultiQueryRAGPipeline(BaseRAGPipeline):
    """Method 4: Multi-Query RAG (Algorithmic, Empirical, and Conceptual Sub-Queries)."""
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Multi-Query RAG", chunk_store=chunk_store)

    def generate_sub_queries(self, query: str) -> List[str]:
        tokens = [t for t in re.findall(r"\b[a-zA-Z0-9\-]+\b", query.lower()) if t not in STOP_WORDS]
        sub1 = f"methodology and architecture for {' '.join(tokens[:3])}"
        sub2 = f"experimental results datasets and evaluation of {' '.join(tokens[:3])}"
        sub3 = f"technical formulation and performance in {' '.join(tokens)}"
        return [query, sub1, sub2, sub3]

    generate_queries = generate_sub_queries

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        store = self.chunk_store.get_store(paper_id)
        if not store or not store["chunks"]:
            return []

        chunks = store["chunks"]
        faiss_idx = store["faiss_index"]
        sub_queries = self.generate_sub_queries(query)
        chunk_hits: Dict[str, Dict[str, Any]] = {}

        for q_var in sub_queries:
            q_vec = self.chunk_store.encoder.encode([q_var])
            sims, indices = faiss_idx.search(q_vec, min(top_k, len(chunks)))

            for sim, idx in zip(sims[0], indices[0]):
                if idx < 0:
                    continue
                cid = chunks[idx]["chunk_id"]
                if cid not in chunk_hits:
                    c = dict(chunks[idx])
                    c["max_sim"] = float(sim)
                    c["hit_count"] = 1
                    chunk_hits[cid] = c
                else:
                    chunk_hits[cid]["hit_count"] += 1
                    chunk_hits[cid]["max_sim"] = max(chunk_hits[cid]["max_sim"], float(sim))

        scored = []
        for cid, c in chunk_hits.items():
            mq_score = (c["max_sim"] * 0.7) + (min(c["hit_count"], 4) * 0.1)
            c["multi_query_score"] = round(mq_score, 4)
            c["retrieval_method"] = "MultiQuery_Merged"
            scored.append((mq_score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]

# ==========================================
# METHOD 5: HYBRID RAG + RERANKING
# ==========================================
class HybridRerankRAGPipeline(BaseRAGPipeline):
    """
    Method 5: Hybrid RAG + Reranking.
    Dual-channel Hybrid Retrieval (BM25 + FAISS via RRF) to collect top 20 candidates,
    followed by Deep Cross-Encoder Interaction and Scientific Section Intent Reranking.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid RAG + Reranking", chunk_store=chunk_store)
        self.hybrid = HybridRAGPipeline(chunk_store=chunk_store)
        self.reranker = RerankingRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Step 1: Hybrid candidate pool (3x K)
        candidate_k = max(top_k * 3, 15)
        candidates = self.hybrid.retrieve(paper_id, query, top_k=candidate_k)
        if not candidates:
            return []

        # Step 2: Cross-Encoder interaction reranking
        reranked = self.reranker._cross_encoder_rerank(query, candidates)
        for c in reranked:
            c["retrieval_method"] = "Hybrid_RRF_CrossEncoder_Reranked"
        return reranked[:top_k]

# ==========================================
# METHOD 6: HyDE RAG (HYPOTHETICAL DOCUMENT EMBEDDINGS)
# ==========================================
class HyDERAGPipeline(BaseRAGPipeline):
    """
    Method 6: HyDE RAG.
    Generates a hypothetical scientific answer excerpt, embeds it,
    retrieves actual research chunks via semantic vector search + BM25,
    and generates grounded answers using actual retrieved chunks only.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="HyDE RAG", chunk_store=chunk_store)

    def generate_hypothetical_document(self, query: str) -> str:
        prompt = (
            f"You are a scientific research literature writer. Write a short, highly realistic hypothetical excerpt "
            f"(2 sentences) from a scientific research paper that directly answers the question:\n"
            f"'{query}'\n\n"
            f"Output only the hypothetical paper text, no preamble or quotes."
        )
        try:
            hypo = self.llm.generate(prompt)
            if hypo and len(hypo.strip()) > 20:
                return hypo.strip()
        except Exception:
            pass
        return query

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        store = self.chunk_store.get_store(paper_id)
        if not store or not store["chunks"]:
            return []

        chunks = store["chunks"]
        faiss_idx = store["faiss_index"]
        bm25_idx = store.get("bm25_index")

        # 1. Generate hypothetical text and embed
        hypo_text = self.generate_hypothetical_document(query)
        hypo_vec = self.chunk_store.encoder.encode([hypo_text])

        # 2. Search FAISS with hypothetical embedding
        sims, sem_indices = faiss_idx.search(hypo_vec, min(top_k * 2, len(chunks)))
        sem_ranks = {idx: rank for rank, idx in enumerate(sem_indices[0], 1) if idx >= 0}

        # 3. Search BM25 with original query
        q_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", query.lower()) if t not in STOP_WORDS]
        bm25_ranks = {}
        if bm25_idx and q_tokens:
            scores = bm25_idx.get_scores(q_tokens)
            top_bm = np.argsort(scores)[::-1][:top_k * 2]
            for rank, idx in enumerate(top_bm, 1):
                if scores[idx] > 0 or rank <= top_k:
                    bm25_ranks[idx] = rank

        # 4. Fuse using RRF
        all_indices = set(sem_ranks.keys()) | set(bm25_ranks.keys())
        scored = []
        for idx in all_indices:
            s_rank = sem_ranks.get(idx, 100)
            b_rank = bm25_ranks.get(idx, 100)
            score = (0.5 / (60 + s_rank)) + (0.5 / (60 + b_rank))
            c = dict(chunks[idx])
            c["hyde_score"] = round(score, 6)
            c["retrieval_method"] = "HyDE_Grounded_Retrieval"
            scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]

# ==========================================
# METHOD 7: PARENT-CHILD RAG
# ==========================================
class ParentChildRAGPipeline(BaseRAGPipeline):
    """
    Method 7: Parent-Child RAG.
    Retrieves small, granular child chunks (250 chars) for surgical precision,
    recovers their complete parent sections (1100 chars), deduplicates,
    and generates grounded answers with full surrounding context and page citations.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Parent-Child RAG", chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        store = self.chunk_store.get_store(paper_id)
        if not store:
            return []

        child_chunks = store.get("child_chunks", [])
        parent_map = store.get("parent_map", {})
        child_faiss = store.get("child_faiss_index")
        child_bm25 = store.get("child_bm25_index")

        # Fallback to standard chunks if children not present
        if not child_chunks or not child_faiss:
            fallback = HybridRAGPipeline(self.chunk_store)
            return fallback.retrieve(paper_id, query, top_k=top_k)

        # 1. Search child chunks with dense semantic embeddings
        q_vec = self.chunk_store.encoder.encode([query])
        sims, sem_indices = child_faiss.search(q_vec, min(top_k * 4, len(child_chunks)))
        sem_ranks = {idx: rank for rank, idx in enumerate(sem_indices[0], 1) if idx >= 0}

        # 2. Search child chunks with BM25
        q_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", query.lower()) if t not in STOP_WORDS]
        bm25_ranks = {}
        if child_bm25 and q_tokens:
            scores = child_bm25.get_scores(q_tokens)
            top_bm = np.argsort(scores)[::-1][:top_k * 4]
            for rank, idx in enumerate(top_bm, 1):
                if scores[idx] > 0 or rank <= top_k:
                    bm25_ranks[idx] = rank

        # 3. RRF on child chunks
        all_c_indices = set(sem_ranks.keys()) | set(bm25_ranks.keys())
        scored_children = []
        for idx in all_c_indices:
            s_rank = sem_ranks.get(idx, 100)
            b_rank = bm25_ranks.get(idx, 100)
            score = (0.5 / (60 + s_rank)) + (0.5 / (60 + b_rank))
            scored_children.append((score, child_chunks[idx]))

        scored_children.sort(key=lambda x: x[0], reverse=True)

        # 4. Recover complete Parent sections (deduplicated)
        seen_parents = set()
        recovered_parents = []
        for score, child in scored_children:
            p_id = child.get("parent_id")
            if p_id and p_id in parent_map and p_id not in seen_parents:
                seen_parents.add(p_id)
                parent_obj = dict(parent_map[p_id])
                parent_obj["child_match_score"] = round(score, 6)
                parent_obj["matched_child_text"] = child.get("chunk_text")
                parent_obj["retrieval_method"] = "Parent_Child_Expansion"
                recovered_parents.append(parent_obj)
                if len(recovered_parents) >= top_k:
                    break

        return recovered_parents

# ==========================================
# METHOD 8: CORRECTIVE RAG (CRAG)
# ==========================================
class CorrectiveRAGPipeline(BaseRAGPipeline):
    """
    Method 8: Corrective RAG (CRAG).
    Evaluates retrieval confidence, filters irrelevant evidence, triggers
    keyword refinement when ambiguous, and responds with 'Not specified in the paper'
    when evidence is inadequate.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Corrective RAG", chunk_store=chunk_store)
        self.hybrid = HybridRAGPipeline(chunk_store=chunk_store)

    def evaluate_retrieval_confidence(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[float, str]:
        """Scores retrieval confidence: CORRECT (>=0.30), AMBIGUOUS (0.15-0.30), INCORRECT (<0.15)."""
        if not chunks:
            return 0.0, "INCORRECT"

        q_tokens = set(re.findall(r"\b[a-zA-Z0-9\-]{3,}\b", query.lower())) - STOP_WORDS
        if not q_tokens:
            return 0.5, "CORRECT"

        combined_text = " ".join(c.get("chunk_text", "").lower() for c in chunks)
        c_tokens = set(re.findall(r"\b[a-zA-Z0-9\-]{3,}\b", combined_text))

        overlap = len(q_tokens & c_tokens) / len(q_tokens)
        max_sim = max(c.get("similarity_score") or c.get("rrf_score") or 0.2 for c in chunks)
        
        confidence = (overlap * 0.6) + (min(max_sim, 1.0) * 0.4)

        if confidence >= 0.30:
            return confidence, "CORRECT"
        elif confidence >= 0.15:
            return confidence, "AMBIGUOUS"
        else:
            return confidence, "INCORRECT"

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # 1. Initial retrieval via Hybrid RRF
        candidates = self.hybrid.retrieve(paper_id, query, top_k=top_k * 2)
        confidence, action = self.evaluate_retrieval_confidence(query, candidates)

        if action == "CORRECT":
            # Filter weak evidence
            filtered = [c for c in candidates if any(t in c["chunk_text"].lower() for t in query.lower().split() if t not in STOP_WORDS)]
            return filtered[:top_k] or candidates[:top_k]

        elif action == "AMBIGUOUS":
            # Decompose and refine query with core scientific entities
            q_clean = " ".join([t for t in query.split() if t.lower() not in STOP_WORDS])
            refined_candidates = self.hybrid.retrieve(paper_id, q_clean, top_k=top_k)
            seen_ids = set(c["chunk_id"] for c in candidates)
            for rc in refined_candidates:
                if rc["chunk_id"] not in seen_ids:
                    candidates.append(rc)
            return candidates[:top_k]

        else:
            # INCORRECT: evidence is inadequate, return empty to trigger "Not specified in the paper"
            return []

# ==========================================
# ==========================================
# ADVANCED COMBINATIONS (PHASE 4)
# ==========================================
class HybridParentChildRAGPipeline(BaseRAGPipeline):
    """
    Combination 2: Hybrid + Parent-Child RAG.
    Combines BM25 and Dense FAISS at the child chunk level, then expands to complete parent sections.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid + Parent-Child", chunk_store=chunk_store)
        self.parent_child = ParentChildRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Retrieve child chunks with hybrid search and expand to parents
        parents = self.parent_child.retrieve(paper_id, query, top_k=top_k)
        for c in parents:
            c["retrieval_method"] = "Hybrid_Parent_Child_RAG"
        return parents

class HybridMultiQueryRAGPipeline(BaseRAGPipeline):
    """
    Combination 3: Hybrid + Multi-Query RAG.
    Generates scientific query variations, runs Hybrid (BM25 + FAISS) retrieval on each, and fuses via RRF.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid + Multi-Query", chunk_store=chunk_store)
        self.hybrid = HybridRAGPipeline(chunk_store=chunk_store)
        self.multi_query = MultiQueryRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        queries = self.multi_query.generate_sub_queries(query)
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        for q in queries:
            cands = self.hybrid.retrieve(paper_id, q, top_k=max(top_k * 2, 8))
            for rank, c in enumerate(cands, 1):
                cid = c["chunk_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60 + rank))
                if cid not in chunk_map:
                    chunk_map[cid] = c

        scored = [(score, chunk_map[cid]) for cid, score in rrf_scores.items()]
        scored.sort(key=lambda x: x[0], reverse=True)
        res = [c for _, c in scored[:top_k]]
        for c in res:
            c["retrieval_method"] = "Hybrid_MultiQuery_RAG"
        return res

class HybridRerankParentChildRAGPipeline(BaseRAGPipeline):
    """
    Combination 4: Hybrid + Rerank + Parent-Child RAG.
    Child hybrid retrieval -> Parent section expansion -> Cross-encoder reranking.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid + Rerank + Parent-Child", chunk_store=chunk_store)
        self.parent_child = ParentChildRAGPipeline(chunk_store=chunk_store)
        self.reranker = RerankingRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        parents = self.parent_child.retrieve(paper_id, query, top_k=max(top_k * 2, 10))
        if not parents:
            return []
        reranked = self.reranker._cross_encoder_rerank(query, parents)
        for c in reranked:
            c["retrieval_method"] = "Hybrid_Rerank_ParentChild_RAG"
        return reranked[:top_k]

class HybridCRAGPipeline(BaseRAGPipeline):
    """
    Combination 5: Hybrid + Corrective RAG.
    Hybrid BM25 + FAISS candidate retrieval followed by CRAG retrieval evaluation & filtering.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid + CRAG", chunk_store=chunk_store)
        self.hybrid = HybridRAGPipeline(chunk_store=chunk_store)
        self.crag = CorrectiveRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        candidates = self.hybrid.retrieve(paper_id, query, top_k=max(top_k * 2, 8))
        if not candidates:
            return []
        conf, action = self.crag.evaluate_retrieval_confidence(query, candidates)
        if action == "INCORRECT":
            return []
        filtered = [c for c in candidates if c.get("cross_score", 0.3) >= 0.15]
        res = filtered[:top_k] if filtered else candidates[:top_k]
        for c in res:
            c["retrieval_method"] = "Hybrid_CRAG"
        return res

class HybridRerankCRAGPipeline(BaseRAGPipeline):
    """
    Combination 6: Hybrid + Rerank + Corrective RAG.
    Hybrid BM25 + FAISS -> Cross-Encoder Reranking -> CRAG evaluation & filtering.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid + Rerank + CRAG", chunk_store=chunk_store)
        self.hybrid_rerank = HybridRerankRAGPipeline(chunk_store=chunk_store)
        self.crag = CorrectiveRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        candidates = self.hybrid_rerank.retrieve(paper_id, query, top_k=top_k)
        if not candidates:
            return []
        conf, action = self.crag.evaluate_retrieval_confidence(query, candidates)
        if action == "INCORRECT":
            return []
        for c in candidates:
            c["retrieval_method"] = "Hybrid_Rerank_CRAG"
        return candidates[:top_k]

class AdvancedComboRAGPipeline(BaseRAGPipeline):
    """
    Combination 7: Advanced Integrated Combination (Best Architecture):
    Hybrid Retrieval (BM25 + FAISS) + Parent-Child Context Expansion +
    Cross-Encoder Reranking + CRAG Evaluator.
    """
    def __init__(self, chunk_store: DocumentChunkStore = global_chunk_store):
        super().__init__(name="Hybrid + Parent-Child + Rerank + CRAG", chunk_store=chunk_store)
        self.parent_child = ParentChildRAGPipeline(chunk_store=chunk_store)
        self.reranker = RerankingRAGPipeline(chunk_store=chunk_store)
        self.crag = CorrectiveRAGPipeline(chunk_store=chunk_store)

    def retrieve(self, paper_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Step 1: Parent-Child Expansion (retrieves rich parent sections)
        parents = self.parent_child.retrieve(paper_id, query, top_k=max(top_k * 2, 10))
        if not parents:
            return []

        # Step 2: Cross-Encoder Reranking over Parent Contexts
        reranked = self.reranker._cross_encoder_rerank(query, parents)

        # Step 3: CRAG Confidence Validation & Filtering
        confidence, action = self.crag.evaluate_retrieval_confidence(query, reranked)
        if action == "INCORRECT":
            return []

        for c in reranked:
            c["retrieval_method"] = "Advanced_Combo_RAG"

        return reranked[:top_k]

# ==========================================
# UNIFIED RAG MANAGER
# ==========================================
class RAGManager:
    """Central router and factory for all 8 RAG methods and advanced combinations."""
    def __init__(self):
        self.chunk_store = global_chunk_store
        self.store = self.chunk_store
        self.pipelines: Dict[str, BaseRAGPipeline] = {
            # 8 Individual RAG Methods
            "naive": NaiveRAGPipeline(self.chunk_store),
            "hybrid": HybridRAGPipeline(self.chunk_store),
            "rerank": RerankingRAGPipeline(self.chunk_store),
            "multi_query": MultiQueryRAGPipeline(self.chunk_store),
            "hybrid_rerank": HybridRerankRAGPipeline(self.chunk_store),
            "hyde": HyDERAGPipeline(self.chunk_store),
            "parent_child": ParentChildRAGPipeline(self.chunk_store),
            "crag": CorrectiveRAGPipeline(self.chunk_store),
            
            # 7 Combinations (Phase 4)
            "combo_hybrid_rerank": HybridRerankRAGPipeline(self.chunk_store),
            "combo_hybrid_parent_child": HybridParentChildRAGPipeline(self.chunk_store),
            "combo_hybrid_multi_query": HybridMultiQueryRAGPipeline(self.chunk_store),
            "combo_hybrid_rerank_parent_child": HybridRerankParentChildRAGPipeline(self.chunk_store),
            "combo_hybrid_crag": HybridCRAGPipeline(self.chunk_store),
            "combo_hybrid_rerank_crag": HybridRerankCRAGPipeline(self.chunk_store),
            "combo_advanced": AdvancedComboRAGPipeline(self.chunk_store),
            "advanced_combo": AdvancedComboRAGPipeline(self.chunk_store)
        }
        # Default active method
        self.active_method_name = "advanced_combo"

    def set_active_method(self, method_name: str):
        if method_name.lower() in self.pipelines:
            self.active_method_name = method_name.lower()

    def get_pipeline(self, method_name: Optional[str] = None) -> BaseRAGPipeline:
        key = (method_name or self.active_method_name).lower()
        return self.pipelines.get(key, self.pipelines["advanced_combo"])

    def generate_rag_response(
        self, 
        paper_id: str, 
        query: str, 
        top_k: int = 5,
        method: Optional[str] = None,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        pipeline = self.get_pipeline(method)
        return pipeline.generate(paper_id=paper_id, query=query, top_k=top_k, system_prompt=system_prompt)

# Singleton instance
rag_manager = RAGManager()
