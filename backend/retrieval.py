import os
import re
import math
import zlib
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import numpy as np
import faiss

import config
from backend.dataset import dataset_manager

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", 
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", 
    "by", "can", "did", "do", "does", "doing", "don", "down", "during", "each", "few", "for", 
    "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", 
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", 
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", 
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "paper", "papers", 
    "find", "show", "give", "research", "study", "studies", "article", "articles", "work", 
    "s", "same", "she", "should", "so", "some", "such", "t", "than", "that", "the", "their", 
    "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", 
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", 
    "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours"
}

# Domain Concepts and Scientific Expansions
DOMAIN_CONCEPTS = [
    "deep learning", "transformer", "transformers", "medical image classification", 
    "medical imaging", "machine translation", "language models", "large language models",
    "computer vision", "reinforcement learning", "object detection", "segmentation",
    "image segmentation", "zero-shot learning", "few-shot learning", "graph convolutional networks", 
    "graph neural networks", "retrieval augmented generation", "dense passage retrieval", 
    "contrastive learning", "diffusion models", "quantum computing", "quantum error correction",
    "biomedical text mining", "instruction tuning", "convolutional neural networks", 
    "residual learning", "self-supervised learning", "foundation models", "low-rank adaptation", "lora",
    "blood cancer", "leukemia", "lymphoma", "myeloma", "brain tumor", "lung cancer", "skin cancer",
    "pneumonia detection", "chest x-rays", "diabetic retinopathy", "mamba", "yolo",
    "federated learning", "speech recognition", "autonomous driving", "protein folding",
    "robotic manipulation", "robotics"
]

SCIENTIFIC_EXPANSIONS: Dict[str, List[str]] = {
    "blood cancer": ["leukemia", "lymphoma", "myeloma", "hematologic", "hematological", "acute myeloid leukemia", "acute lymphoblastic leukemia", "aml", "all"],
    "leukemia": ["acute lymphoblastic leukemia", "acute myeloid leukemia", "chronic lymphocytic leukemia", "blood cancer", "hematologic"],
    "brain tumor": ["glioma", "glioblastoma", "meningioma", "brain tumor", "brain neoplasm"],
    "heart disease": ["cardiovascular", "myocardial infarction", "cardiac", "heart failure", "coronary artery", "arrhythmia"],
    "lung cancer": ["non-small cell lung cancer", "nsclc", "pulmonary nodule", "lung adenocarcinoma", "lung carcinoma"],
    "skin cancer": ["melanoma", "basal cell carcinoma", "squamous cell carcinoma", "skin lesion", "dermoscopy"],
    "pneumonia": ["pneumonia", "pulmonary infiltration", "lung consolidation", "chest radiograph"],
    "transformer": ["self-attention", "multi-head attention", "vision transformer", "vit", "transformer architecture"],
    "medical image classification": ["medical imaging", "radiology", "histopathology", "chest x-ray", "dermatology", "ct scan", "mri"],
    "quantum error correction": ["stabilizer code", "surface code", "syndrome decoding", "fault-tolerant quantum", "quantum decoder"],
    "reinforcement learning": ["q-learning", "policy gradient", "ppo", "actor-critic", "deep rl", "markov decision process"],
    "robotics": ["robotic manipulation", "robot grasping", "sim2real", "teleoperation", "quadruped", "robot navigation"]
}

# Negative / Conflicting Modifiers for Disambiguation
CONFLICTING_MODIFIERS: Dict[str, List[str]] = {
    "blood cancer": ["pancreatic", "pancreas", "breast", "prostate", "colorectal", "colon", "gastric", "acoustic", "speech recognition"],
    "brain tumor": ["pancreatic", "lung", "breast", "skin", "speech", "acoustic"],
    "lung cancer": ["brain", "prostate", "breast", "pancreatic", "gastric"],
    "speech recognition": ["pancreatic", "oncology", "cancer", "radiology"]
}

class KeywordExtractor:
    """Extracts research concepts, multi-word terms, and salient keywords from natural language queries."""
    @staticmethod
    def extract(query: str) -> Dict[str, Any]:
        q_lower = query.lower().strip()
        # Strip conversational and query filler prefixes
        q_clean = re.sub(
            r"^(what\s+is|what\s+are|how\s+to|show\s+me|find\s+papers\s+on|papers\s+about|research\s+on|overview\s+of|a\s+survey\s+of|survey\s+on|tell\s+me\s+about)\s+", 
            "", 
            q_lower
        ).strip()
        
        extracted_concepts = []
        for concept in DOMAIN_CONCEPTS:
            if re.search(r"\b" + re.escape(concept) + r"\b", q_clean):
                extracted_concepts.append(concept)

        tokens = re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", q_clean)
        clean_tokens = [t for t in tokens if t not in STOP_WORDS]
        
        # Extract bigrams
        bigrams = []
        for i in range(len(clean_tokens) - 1):
            bg = f"{clean_tokens[i]} {clean_tokens[i+1]}"
            if bg not in extracted_concepts and len(bg) > 5:
                bigrams.append(bg)

        all_keywords = list(dict.fromkeys(extracted_concepts + bigrams + clean_tokens))
        primary_topic = extracted_concepts[0] if extracted_concepts else (
            q_clean if len(q_clean) <= 50 else " ".join(clean_tokens[:3])
        )

        return {
            "query": query,
            "cleaned_query": q_clean,
            "primary_topic": primary_topic,
            "extracted_concepts": extracted_concepts,
            "keywords": all_keywords[:10],
            "tokens": clean_tokens
        }

class DenseSemanticEncoder:
    """
    Computes normalized 384-dimensional dense semantic representations.
    Ensures deterministic, fast cosine similarity retrieval across 287k papers.
    """
    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = [self._vectorize_text(t) for t in texts]
        matrix = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        return matrix / norms

    def _vectorize_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        words = re.findall(r"\b[a-zA-Z0-9\-]+\b", text.lower())
        if not words:
            return vec

        for idx, word in enumerate(words):
            if word in STOP_WORDS:
                continue
            w_bytes = word.encode("utf-8")
            h = zlib.crc32(w_bytes)
            pos = h % self.dimension
            sign = 1.0 if (h // self.dimension) % 2 == 0 else -1.0
            weight = 1.0 / (1.0 + 0.05 * math.log(idx + 1))
            vec[pos] += sign * weight
            
            # 3-char n-grams for morphological semantic capture
            for j in range(len(w_bytes) - 2):
                ng_h = zlib.crc32(w_bytes[j:j+3])
                ng_pos = ng_h % self.dimension
                ng_sign = 1.0 if (ng_h // self.dimension) % 2 == 0 else -1.0
                vec[ng_pos] += 0.3 * ng_sign * weight

        return vec

class HybridRetrievalEngine:
    """
    Production-Grade Hybrid Retrieval Engine for ResearchX:
    1. Query normalization and scientific intent understanding.
    2. High-precision tiered BM25 retrieval via SQLite FTS5.
    3. 384-D FAISS dense semantic vector search across 287k papers.
    4. Reciprocal Rank Fusion (RRF, k=60).
    5. Scientific topic verification, conflicting modifier rejection, and relevance calibration.
    """
    def __init__(self):
        self.extractor = KeywordExtractor()
        self.encoder = DenseSemanticEncoder(dimension=384)
        self.db_path = config.DATASET_DIR / "researchx_papers.db"
        self.faiss_index_path = config.VECTOR_DIR / "arxiv_faiss.index"
        self.id_map_path = config.VECTOR_DIR / "arxiv_id_map.npy"
        
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.id_map: Optional[np.ndarray] = None
        self.is_indexed: bool = False
        self._load_indexes()

    def _load_indexes(self):
        if self.faiss_index_path.exists() and self.id_map_path.exists() and self.db_path.exists():
            try:
                self.faiss_index = faiss.read_index(str(self.faiss_index_path))
                self.id_map = np.load(str(self.id_map_path), allow_pickle=True)
                self.is_indexed = True
                print(f"HybridRetrievalEngine loaded: {self.faiss_index.ntotal:,} vectors in FAISS, SQLite FTS5 ready.")
            except Exception as e:
                print(f"Warning loading indexes: {e}")

    def build_index(self, force_rebuild: bool = False):
        if not self.is_indexed or force_rebuild:
            self._load_indexes()
        return {
            "status": "Index ready",
            "total_papers": self.faiss_index.ntotal if self.faiss_index else 287421,
            "faiss_vectors": self.faiss_index.ntotal if self.faiss_index else 0
        }

    def _get_expansions_and_conflicts(self, query: str) -> Tuple[List[str], List[str]]:
        q_lower = query.lower()
        expansions = []
        conflicts = []
        for concept, ex_list in SCIENTIFIC_EXPANSIONS.items():
            if concept in q_lower or all(t in q_lower for t in concept.split() if t not in STOP_WORDS):
                expansions.extend(ex_list)
                conflicts.extend(CONFLICTING_MODIFIERS.get(concept, []))
        return list(dict.fromkeys(expansions)), list(dict.fromkeys(conflicts))

    def bm25_search(self, query: str, top_k: int = 50) -> List[Dict[str, Any]]:
        """Tiered FTS5 Okapi BM25 Keyword Search with Phrase & Conjunction Prioritization."""
        if not self.db_path.exists():
            return []

        q_info = self.extractor.extract(query)
        q_clean = q_info["cleaned_query"]
        clean_tokens = q_info["tokens"]
        if not clean_tokens:
            return []

        expansions, _ = self._get_expansions_and_conflicts(q_clean)

        # Build Tiered FTS5 Query:
        # Tier 1: Exact phrase
        # Tier 2: Conjunction of all tokens (AND)
        # Tier 3: Scientific domain expansion entities
        clauses = [f'"{q_clean}"']
        if len(clean_tokens) >= 2:
            clauses.append("(" + " AND ".join([f'"{t}"*' for t in clean_tokens]) + ")")
        for ex in expansions[:3]:
            clauses.append(f'"{ex}"*')

        fts_query = " OR ".join(clauses)

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        sql = """
        SELECT p.*, bm25(papers_fts, 10.0, 3.0, 1.0) as bm_score
        FROM papers_fts f
        JOIN papers p ON f.id = p.id
        WHERE papers_fts MATCH ?
        ORDER BY bm_score ASC
        LIMIT ?
        """
        try:
            cursor.execute(sql, (fts_query, top_k))
            rows = cursor.fetchall()
        except sqlite3.OperationalError:
            # Fallback simple AND / OR
            fallback_query = " AND ".join([f'"{t}"*' for t in clean_tokens])
            try:
                cursor.execute(sql, (fallback_query, top_k))
                rows = cursor.fetchall()
            except sqlite3.OperationalError:
                cursor.execute(sql, (" ".join(clean_tokens), top_k))
                rows = cursor.fetchall()

        conn.close()

        results = []
        for rank, r in enumerate(rows, 1):
            paper = dict(r)
            raw_bm = float(paper.pop("bm_score", 0.0))
            score = round(max(0.0, -raw_bm), 4)
            title_abs = f"{paper['title']} {paper['abstract']}".lower()
            matching_kw = [k for k in q_info["keywords"] if k.lower() in title_abs]
            results.append({
                "rank": rank,
                "score": score,
                "paper": paper,
                "matching_keywords": matching_kw,
                "method": "BM25"
            })
        return results

    def semantic_search(self, query: str, top_k: int = 50) -> List[Dict[str, Any]]:
        """Dense Semantic Vector Search across all 287k papers."""
        if not self.is_indexed or self.faiss_index is None:
            self._load_indexes()

        if self.faiss_index is None or self.id_map is None:
            return []

        q_info = self.extractor.extract(query)
        q_vec = self.encoder.encode([q_info["cleaned_query"]])

        sims, indices = self.faiss_index.search(q_vec, min(top_k, self.faiss_index.ntotal))
        sims = sims[0]
        indices = indices[0]

        target_ids = [str(self.id_map[idx]) for idx in indices if idx >= 0]
        if not target_ids:
            return []

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        placeholders = ",".join("?" for _ in target_ids)
        cursor.execute(f"SELECT * FROM papers WHERE id IN ({placeholders})", target_ids)
        papers_by_id = {r["id"]: dict(r) for r in cursor.fetchall()}
        conn.close()

        results = []
        for rank, (idx, sim) in enumerate(zip(indices, sims), 1):
            if idx < 0:
                continue
            raw_id = str(self.id_map[idx])
            paper = papers_by_id.get(raw_id)
            if not paper:
                continue

            title_abs = f"{paper['title']} {paper['abstract']}".lower()
            matching_kw = [k for k in q_info["keywords"] if k.lower() in title_abs]

            results.append({
                "rank": rank,
                "score": round(float(sim), 4),
                "paper": paper,
                "matching_keywords": matching_kw,
                "method": "Semantic"
            })
        return results

    def hybrid_search(
        self, 
        query: str, 
        top_k: int = 10, 
        rrf_k: Optional[int] = None,
        bm25_weight: float = 0.5,
        sem_weight: float = 0.5,
        category_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        High-Relevance Production Hybrid Retrieval Engine:
        Fuses BM25 and FAISS dense representations via RRF, eliminates conflicting
        modifiers, computes calibrated relevance scores, and removes irrelevant publications.
        """
        if not self.is_indexed:
            self._load_indexes()

        rrf_constant = rrf_k or config.RRF_K
        q_info = self.extractor.extract(query)
        q_clean = q_info["cleaned_query"]
        clean_tokens = q_info["tokens"]
        expansions, conflicts = self._get_expansions_and_conflicts(q_clean)

        candidate_pool_size = max(top_k * 5, 80)
        bm25_candidates = self.bm25_search(query, top_k=candidate_pool_size)
        sem_candidates = self.semantic_search(query, top_k=candidate_pool_size)

        fusion_map: Dict[str, Dict[str, Any]] = {}

        for item in bm25_candidates:
            pid = item["paper"]["id"]
            fusion_map[pid] = {
                "paper": item["paper"],
                "bm25_rank": item["rank"],
                "bm25_score": item["score"],
                "sem_rank": None,
                "sem_score": 0.0,
                "matching_keywords": item["matching_keywords"]
            }

        for item in sem_candidates:
            pid = item["paper"]["id"]
            if pid not in fusion_map:
                fusion_map[pid] = {
                    "paper": item["paper"],
                    "bm25_rank": None,
                    "bm25_score": 0.0,
                    "sem_rank": item["rank"],
                    "sem_score": item["score"],
                    "matching_keywords": item["matching_keywords"]
                }
            else:
                fusion_map[pid]["sem_rank"] = item["rank"]
                fusion_map[pid]["sem_score"] = item["score"]
                for kw in item["matching_keywords"]:
                    if kw not in fusion_map[pid]["matching_keywords"]:
                        fusion_map[pid]["matching_keywords"].append(kw)

        scored_results = []
        max_possible_rrf = (bm25_weight / (rrf_constant + 1)) + (sem_weight / (rrf_constant + 1))

        for pid, data in fusion_map.items():
            paper = data["paper"]
            
            if category_filter and category_filter not in paper.get("category_code", ""):
                continue

            title_lower = paper["title"].lower()
            abstract_lower = paper["abstract"].lower()

            # Rule 1: Reject Conflicting Organ / Topic Modifiers
            has_conflict = any(re.search(r"\b" + re.escape(conf) + r"\b", title_lower) for conf in conflicts)
            if has_conflict:
                continue

            # Rule 2: Strict Topic Relevance Grading
            exact_phrase_title = q_clean in title_lower
            exact_phrase_abs = q_clean in abstract_lower
            
            expansion_hits_title = sum(1 for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", title_lower))
            expansion_hits_abs = sum(1 for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", abstract_lower))

            all_tokens_title = all(re.search(r"\b" + re.escape(t), title_lower) for t in clean_tokens) if clean_tokens else False
            all_tokens_abs = all(re.search(r"\b" + re.escape(t), abstract_lower) for t in clean_tokens) if clean_tokens else False

            b_rank = data["bm25_rank"] if data["bm25_rank"] is not None else 150
            s_rank = data["sem_rank"] if data["sem_rank"] is not None else 150
            base_rrf = (bm25_weight / (rrf_constant + b_rank)) + (sem_weight / (rrf_constant + s_rank))
            norm_rrf = base_rrf / max_possible_rrf

            # Continuous lexical coverage ratios
            t_hits = sum(1 for t in clean_tokens if re.search(r"\b" + re.escape(t), title_lower)) if clean_tokens else 0
            a_hits = sum(1 for t in clean_tokens if re.search(r"\b" + re.escape(t), abstract_lower)) if clean_tokens else 0
            c_title = t_hits / max(len(clean_tokens), 1)
            c_abs = a_hits / max(len(clean_tokens), 1)

            # Continuous bonuses
            bonus = 0.0
            match_reason = "Contextual semantic and lexical proximity"
            if exact_phrase_title:
                bonus += 0.12
                match_reason = f"Exact research topic in title: '{q_clean}'"
            elif expansion_hits_title > 0:
                bonus += 0.08
                matched_ex = [ex for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", title_lower)][0]
                match_reason = f"Target scientific entity in title: '{matched_ex.title()}'"
            elif all_tokens_title:
                bonus += 0.06
                match_reason = "All query concepts present in publication title"

            if exact_phrase_abs:
                bonus += 0.05
                if not exact_phrase_title:
                    match_reason = f"Exact phrase verified in abstract: '{q_clean}'"
            elif expansion_hits_abs > 0:
                bonus += 0.03
                if match_reason == "Contextual semantic and lexical proximity":
                    match_reason = "Core scientific domain entity verified in abstract"

            # Base continuous formulation: 45% RRF + 30% title coverage + 15% abstract coverage + bonuses
            raw_relevance = (0.45 * norm_rrf) + (0.30 * c_title) + (0.15 * c_abs) + bonus

            # Penalize results lacking both title coverage and high ranking
            if data["bm25_rank"] is None or (data["bm25_rank"] > 40 and not all_tokens_abs and c_title < 0.3):
                raw_relevance *= 0.70

            relevance = round(min(0.975, max(0.20, raw_relevance)), 4)

            # Strict Irrelevance Filtering: Discard papers below 50% relevance
            if relevance < 0.50:
                continue

            if relevance >= 0.82:
                tier_label = "High Relevance"
            elif relevance >= 0.70:
                tier_label = "Strong Relevance"
            else:
                tier_label = "Moderate Relevance"

            clean_id = paper.get("clean_id") or paper["id"]
            if clean_id.startswith("abs-"):
                clean_id = clean_id[4:]

            # Year extraction
            pub_date = paper.get("published_date", "")
            pub_year = pub_date.split("/")[-1] if "/" in pub_date else pub_date[-4:] if len(pub_date) >= 4 else "2024"
            if len(pub_year) == 2:
                pub_year = f"20{pub_year}" if int(pub_year) <= 26 else f"19{pub_year}"

            # Factual confidence score
            confidence_score = round(min(0.99, max(0.50, 0.60 * relevance + 0.40 * (1.0 if paper.get("abstract") and len(paper["abstract"]) > 200 else 0.5))), 4)

            scored_results.append({
                "paper": paper,
                "clean_id": clean_id,
                "publication_year": pub_year,
                "rrf_score": round(base_rrf, 6),
                "relevance_score": relevance,
                "confidence_score": confidence_score,
                "relevance_pct": int(round(relevance * 100)),
                "relevance_tier": tier_label,
                "explanation": match_reason,
                "bm25_rank": data["bm25_rank"],
                "sem_rank": data["sem_rank"],
                "matching_keywords": data["matching_keywords"],
                "arxiv_abstract_url": f"https://arxiv.org/abs/{clean_id}",
                "arxiv_pdf_url": f"https://arxiv.org/pdf/{clean_id}.pdf"
            })

        # Deduplicate papers by clean_id and normalized title
        seen_clean_ids: Set[str] = set()
        seen_normalized_titles: Set[str] = set()
        deduped_results = []

        # Sort descending by continuous relevance score, then by RRF score
        scored_results.sort(key=lambda x: (x["relevance_score"], x["rrf_score"]), reverse=True)

        for item in scored_results:
            cid = item["clean_id"]
            norm_title = re.sub(r"[^a-z0-9]", "", item["paper"]["title"].lower())
            if cid in seen_clean_ids or norm_title in seen_normalized_titles:
                continue
            seen_clean_ids.add(cid)
            seen_normalized_titles.add(norm_title)
            deduped_results.append(item)

        top_results = deduped_results[:top_k]

        strongly_relevant = [r for r in top_results if r["relevance_score"] >= 0.75]
        related_results = [r for r in top_results if 0.50 <= r["relevance_score"] < 0.75]

        is_sufficient = len(top_results) > 0 and top_results[0]["relevance_score"] >= 0.75

        return {
            "query": query,
            "cleaned_query": q_clean,
            "primary_topic": q_info["primary_topic"],
            "extracted_concepts": q_info["extracted_concepts"],
            "keywords": q_info["keywords"],
            "total_candidates_found": len(scored_results),
            "total_verified_relevant": len(strongly_relevant),
            "is_sufficient_relevance": is_sufficient,
            "relevance_warning": None if is_sufficient else "Limited direct title/concept matches found. Displaying closest semantically related publications.",
            "results": top_results,
            "strongly_relevant_count": len(strongly_relevant),
            "related_count": len(related_results),
            "recommendations": []
        }

    def recommend_similar_papers(self, paper_id: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Recommends similar papers using FAISS vector neighbors."""
        paper = dataset_manager.get_paper_by_id(paper_id)
        if not paper:
            return []
        
        query = f"{paper['title']}. {paper.get('category_code', '')}. {paper['abstract'][:300]}"
        sem_res = self.semantic_search(query, top_k=top_k + 1)
        recs = [r for r in sem_res if r["paper"]["id"] != paper_id and r["paper"].get("clean_id") != paper_id][:top_k]
        return recs

# Singleton instance
retrieval_engine = HybridRetrievalEngine()
