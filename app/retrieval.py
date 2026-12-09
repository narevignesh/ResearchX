"""
ResearchX Hybrid Retrieval Engine.

Combines:
1. Query normalization, concept extraction, and domain-aware expansion
   (with selective Gemini query refinement only when local candidates are sparse).
2. Lexical BM25 search via SQLite FTS5 across all 287,421 papers.
3. Genuine dense semantic embeddings via pretrained SentenceTransformers (`all-MiniLM-L6-v2`)
   and FAISS IndexFlatIP similarity search (no fake CRC32 hashing).
4. Reciprocal Rank Fusion (RRF), duplicate elimination, conflicting-modifier
   rejection, and calibrated relevance scoring with transparent match reasons.
"""

from difflib import SequenceMatcher
import json
import re
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app import config
from app.ai_engine import GeminiAPIError, ai_engine
from app.database import db_session
from app.dataset import (
    clean_arxiv_id,
    dataset_manager,
    extract_author_surnames,
    is_valid_arxiv_id,
    normalize_doi,
    normalize_title,
    strip_arxiv_version,
)
from app.pdf_processor import uploaded_paper_registry


def is_same_canonical_paper(p1: Optional[Dict[str, Any]], p2: Optional[Dict[str, Any]]) -> bool:
    """
    Determines if two paper metadata dicts represent the exact same scholarly work using:
      1. Canonical / upload ID match
      2. Normalized DOI match
      3. Normalized arXiv base ID match (version-agnostic: v1 == v2)
      4. Exact PDF document hash match
      5. Strict normalized title (>=0.90) + author surname overlap
    Never merges two distinct works solely on a loosely similar title.
    """
    if not p1 or not p2:
        return False

    ids1 = {str(p1.get(k) or "").strip() for k in ("canonical_id", "id", "clean_id", "upload_id") if p1.get(k)}
    ids2 = {str(p2.get(k) or "").strip() for k in ("canonical_id", "id", "clean_id", "upload_id") if p2.get(k)}
    if ids1 & ids2:
        return True

    doi1 = normalize_doi(p1.get("doi") or "")
    doi2 = normalize_doi(p2.get("doi") or "")
    if doi1 and doi2 and doi1 == doi2:
        return True

    def _arx_bases(p: Dict[str, Any]) -> Set[str]:
        """Collects normalized base arXiv IDs across primary fields and linked paper sources."""
        out: Set[str] = set()
        for k in ("arxiv_id", "arxiv_base_id", "clean_id", "id"):
            val = clean_arxiv_id(str(p.get(k) or ""))
            if val and is_valid_arxiv_id(val):
                out.add(strip_arxiv_version(val))
        for src in (p.get("sources") or []):
            for sk in ("arxiv_id", "arxiv_base_id", "source_id"):
                val = clean_arxiv_id(str(src.get(sk) or ""))
                if val and is_valid_arxiv_id(val):
                    out.add(strip_arxiv_version(val))
        return out

    if _arx_bases(p1) & _arx_bases(p2):
        return True

    h1 = str(p1.get("document_hash") or "").strip()
    h2 = str(p2.get("document_hash") or "").strip()
    if h1 and h2 and h1 == h2:
        return True

    nt1 = normalize_title(p1.get("title") or "")
    nt2 = normalize_title(p2.get("title") or "")
    if len(nt1) >= 12 and len(nt2) >= 12:
        sim = SequenceMatcher(None, nt1, nt2).ratio()
        if sim >= 0.90:
            s1 = set(extract_author_surnames(p1.get("authors") or ""))
            s2 = set(extract_author_surnames(p2.get("authors") or ""))
            if s1 and s2:
                overlap = s1 & s2
                needed = 1 if min(len(s1), len(s2)) == 1 else max(1, min(len(s1), len(s2)) // 2)
                if len(overlap) >= needed:
                    return True
            elif sim >= 0.97:
                return True
    return False

STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "just", "me", "more", "most", "my", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "out",
    "over", "own", "paper", "papers", "find", "show", "give", "research", "study",
    "studies", "article", "articles", "work", "using", "used", "use", "based",
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "about",
}

SCIENTIFIC_ACRONYMS: Dict[str, str] = {
    "rag": "retrieval augmented generation",
    "vit": "vision transformer",
    "ppo": "proximal policy optimization",
    "gat": "graph attention network",
    "gcn": "graph convolutional network",
    "ldm": "latent diffusion model",
    "ddpm": "denoising diffusion probabilistic model",
    "bert": "bidirectional encoder representations transformers",
    "llm": "large language model",
    "llms": "large language models",
    "cnn": "convolutional neural network",
    "rl": "reinforcement learning",
    "nlp": "natural language processing",
    "gan": "generative adversarial network",
}

DOMAIN_CONCEPTS: List[str] = [
    "blood cancer", "leukemia", "acute lymphoblastic leukemia", "acute myeloid leukemia",
    "lymphoma", "multiple myeloma", "hematological malignancies",
    "medical image classification", "medical imaging", "brain tumor", "lung cancer",
    "skin cancer", "diabetic retinopathy", "chest x-ray", "pneumonia detection",
    "plant disease detection", "plant leaf disease", "crop disease detection", "plant pathology",
    "transformer", "transformers", "vision transformer", "self-attention",
    "retrieval augmented generation", "dense passage retrieval",
    "deep learning", "convolutional neural networks", "residual learning",
    "graph neural networks", "reinforcement learning", "federated learning",
    "object detection", "image segmentation", "diffusion models",
    "large language models", "instruction tuning", "low-rank adaptation",
    "quantum error correction", "autonomous driving", "speech recognition",
]

# Domain-aware query expansions used for recall and semantic disambiguation
SCIENTIFIC_EXPANSIONS: Dict[str, List[str]] = {
    "blood cancer": [
        "leukemia", "acute lymphoblastic leukemia", "acute myeloid leukemia",
        "lymphoma", "myeloma", "hematologic", "hematological", "blood cell classification",
        "bone marrow", "leukocyte",
    ],
    "leukemia": [
        "acute lymphoblastic leukemia", "acute myeloid leukemia", "chronic lymphocytic leukemia",
        "blood cancer", "hematologic", "leukocyte",
    ],
    "medical image classification": [
        "medical imaging", "radiology", "histopathology", "chest x-ray", "mri", "ct scan",
        "dermoscopy", "fundus image", "clinical diagnosis",
    ],
    "plant disease": [
        "leaf disease", "crop disease", "plant pathology", "foliar disease",
        "plantvillage", "leaf lesion", "plant pathogen",
    ],
    "plant disease detection": [
        "plant leaf disease", "leaf disease detection", "crop disease", "plant pathology",
        "foliar disease", "plantvillage", "leaf blight", "leaf spot",
    ],
    "retrieval augmented generation": [
        "rag", "dense passage retrieval", "open-domain question answering",
        "knowledge-grounded generation", "hybrid retrieval",
    ],
    "brain tumor": ["glioma", "glioblastoma", "meningioma", "brain mri", "brain neoplasm"],
    "lung cancer": ["pulmonary nodule", "lung adenocarcinoma", "nsclc", "chest ct"],
    "skin cancer": ["melanoma", "dermoscopy", "skin lesion", "basal cell carcinoma"],
}

# Conflicting topic modifiers to prevent single-word false positives (e.g. "cancer" -> breast/prostate)
CONFLICTING_MODIFIERS: Dict[str, List[str]] = {
    "blood cancer": [
        "pancreatic", "pancreas", "breast cancer", "prostate cancer", "colorectal",
        "gastric cancer", "ovarian cancer", "cervical cancer", "lung cancer", "skin cancer",
        "speech recognition", "acoustic model",
    ],
    "leukemia": ["pancreatic", "breast cancer", "prostate cancer", "colorectal"],
    "plant disease": [
        "plantar", "power plant", "solar plant", "nuclear plant", "chemical plant",
        "treatment plant", "wastewater", "sewage", "manufacturing plant",
    ],
    "plant disease detection": [
        "plantar", "power plant", "solar plant", "nuclear plant", "chemical plant",
        "treatment plant", "wastewater", "sewage", "manufacturing plant",
    ],
    "brain tumor": ["pancreatic", "prostate", "breast cancer", "cervical"],
    "lung cancer": ["pancreatic", "prostate", "brain tumor", "cervical"],
}


class EmbeddingService:
    """Singleton wrapper around pretrained SentenceTransformer for genuine semantic embeddings."""

    _instance: Optional["EmbeddingService"] = None

    def __new__(cls):
        """Enforces a process-wide singleton so the embedding model loads at most once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._encode_lock = threading.Lock()
        return cls._instance

    def get_model(self) -> SentenceTransformer:
        """Lazily loads the pretrained SentenceTransformer model (prefers local cache)."""
        if self._model is None:
            torch.set_num_threads(max(4, min(8, torch.get_num_threads() or 4)))
            try:
                self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            # 96 wordpieces covers titles + the start of an abstract (~3x faster CPU encoding than 256)
            self._model.max_seq_length = config.EMBEDDING_MAX_SEQ_LENGTH
        return self._model

    def encode(self, texts: List[str], batch_size: int = 64, max_seq_length: Optional[int] = None) -> np.ndarray:
        """
        Computes L2-normalized 384-D embeddings suitable for cosine similarity via inner product.

        Args:
            texts: Strings to embed.
            batch_size: Encoder batch size.
            max_seq_length: Optional per-call wordpiece truncation (e.g. longer for RAG chunks than for
                search snippets). The model's previous limit is restored afterwards.
        """
        if not texts:
            return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
        model = self.get_model()
        with self._encode_lock:
            previous = model.max_seq_length
            if max_seq_length and max_seq_length != previous:
                model.max_seq_length = int(max_seq_length)
            try:
                vecs = model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            finally:
                model.max_seq_length = previous
        return np.asarray(vecs, dtype=np.float32)


embedding_service = EmbeddingService()


class KeywordExtractor:
    """Extracts core scientific concepts, bigrams, and clean lexical tokens from user queries."""

    @staticmethod
    def extract(query: str) -> Dict[str, Any]:
        """
        Strips conversational prefixes, expands common scientific acronyms, and extracts domain
        concepts, clean keywords, bigrams, and conflict terms for search and intent validation.
        """
        q_lower = (query or "").lower().strip()
        q_clean = re.sub(
            r"^(what\s+is|what\s+are|how\s+to|find\s+research\s+papers\s+(?:on|about)|"
            r"find\s+papers\s+(?:on|about)|papers\s+(?:on|about)|research\s+(?:on|about)|"
            r"overview\s+of|survey\s+(?:on|of)|tell\s+me\s+about)\s+",
            "",
            q_lower,
        ).strip()
        # Normalize hyphenated compound terms into searchable subwords alongside raw words
        q_norm = q_clean.replace("-", " ")

        # Expand standalone scientific acronyms without discarding original tokens
        raw_words = re.findall(r"\b[a-zA-Z0-9]{2,}\b", q_norm)
        acronym_extras: List[str] = []
        for w in raw_words:
            if w in SCIENTIFIC_ACRONYMS:
                acronym_extras.extend(SCIENTIFIC_ACRONYMS[w].split())

        extracted_concepts = [
            c for c in DOMAIN_CONCEPTS if re.search(r"\b" + re.escape(c) + r"\b", q_clean)
        ]

        tokens = re.findall(r"\b[a-zA-Z0-9]{2,}\b", q_norm)
        clean_tokens = list(dict.fromkeys([t for t in tokens if t not in STOP_WORDS] + acronym_extras))

        bigrams = []
        for i in range(len(clean_tokens) - 1):
            bg = f"{clean_tokens[i]} {clean_tokens[i + 1]}"
            if bg not in extracted_concepts and len(bg) > 5:
                bigrams.append(bg)

        keywords = list(dict.fromkeys(extracted_concepts + bigrams + clean_tokens))
        primary_topic = extracted_concepts[0] if extracted_concepts else (
            q_clean if len(q_clean) <= 60 else " ".join(clean_tokens[:4])
        )
        return {
            "query": query,
            "cleaned_query": q_clean,
            "primary_topic": primary_topic,
            "extracted_concepts": extracted_concepts,
            "keywords": keywords[:14],
            "tokens": clean_tokens,
        }


class HybridRetrievalEngine:
    """
    Production Hybrid Search Engine:
    - Lexical BM25 via SQLite FTS5 across all 287,421 records
    - Real Sentence-Transformer FAISS vector search (when manifest matches model)
      plus exact Sentence-Transformer semantic reranking of the hybrid candidate pool
    - Reciprocal Rank Fusion (RRF) + calibrated relevance threshold filtering
    """

    def __init__(self):
        """Initializes query extraction, embedding model handle, caches, and optional FAISS index."""
        self.extractor = KeywordExtractor()
        self.embedder = embedding_service
        self.faiss_index: Optional[faiss.Index] = None
        self.id_map: Optional[np.ndarray] = None
        self.faiss_ready: bool = False
        self._query_expansion_cache: Dict[str, List[str]] = {}
        self._search_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._load_faiss_if_valid()

    def _load_faiss_if_valid(self) -> None:
        """
        Loads the FAISS index ONLY if index_manifest.json verifies it was built
        with the active pretrained SentenceTransformer model (never loads stale/fake indexes).
        """
        manifest = dataset_manager.load_manifest()
        if manifest.get("embedding_model") != config.EMBEDDING_MODEL_NAME:
            self.faiss_ready = False
            return
        if config.FAISS_INDEX_PATH.exists() and config.FAISS_IDS_PATH.exists():
            try:
                self.faiss_index = faiss.read_index(str(config.FAISS_INDEX_PATH))
                self.id_map = np.load(str(config.FAISS_IDS_PATH), allow_pickle=True)
                self.faiss_ready = self.faiss_index.ntotal > 0 and len(self.id_map) == self.faiss_index.ntotal
            except Exception:
                self.faiss_ready = False

    @staticmethod
    def _pool_size(top_k: int) -> int:
        """BM25 candidate-pool size. Legacy formula unless `config.RETRIEVAL_POOL_OVERRIDE` is set."""
        if config.RETRIEVAL_POOL_OVERRIDE > 0:
            return max(int(config.RETRIEVAL_POOL_OVERRIDE), top_k)
        return min(max(top_k * 3 + 12, 30), config.RETRIEVAL_POOL_SIZE)

    def reload_index(self) -> None:
        """Reloads FAISS index after batch index builds."""
        self._load_faiss_if_valid()

    def _get_expansions_and_conflicts(self, q_clean: str) -> Tuple[List[str], List[str]]:
        """Collects domain-aware scientific synonym expansions and conflicting modifiers."""
        expansions: List[str] = []
        conflicts: List[str] = []
        for concept, ex_list in SCIENTIFIC_EXPANSIONS.items():
            c_words = [w for w in concept.split() if w not in STOP_WORDS]
            if re.search(r"\b" + re.escape(concept) + r"\b", q_clean) or (
                c_words and all(re.search(r"\b" + re.escape(w) + r"\b", q_clean) for w in c_words)
            ):
                expansions.extend(ex_list)
                conflicts.extend(CONFLICTING_MODIFIERS.get(concept, []))
        return list(dict.fromkeys(expansions)), list(dict.fromkeys(conflicts))

    def _gemini_expand_query_if_needed(self, query: str) -> List[str]:
        """
        Uses Gemini selectively to extract domain synonyms ONLY when local retrieval yields
        too few relevant candidates (avoids unnecessary LLM latency on standard queries).
        """
        key = query.lower().strip()
        if key in self._query_expansion_cache:
            return self._query_expansion_cache[key]
        if not ai_engine.is_configured():
            return []
        try:
            data = ai_engine.generate_json(
                prompt=(
                    f"Extract 4 concise scientific search terms or medical/technical synonyms for this arXiv query.\n"
                    f"Query: {query}\n"
                    f'Return JSON: {{"terms": ["term1", "term2", "term3", "term4"]}}'
                ),
                system_instruction="You assist scientific literature retrieval. Be concise and domain-precise.",
                temperature=0.1,
                max_output_tokens=200,
            )
            terms = [str(t).strip().lower() for t in data.get("terms", []) if str(t).strip()][:5]
            self._query_expansion_cache[key] = terms
            return terms
        except GeminiAPIError:
            return []
        except Exception:
            return []

    def bm25_search(self, query: str, top_k: int = 80, extra_terms: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Runs tiered SQLite FTS5 Okapi BM25 retrieval across the 287,421-paper corpus.

        Cascades from strict phrase/conjunction matching -> relaxed core token pairs ->
        disjunctive weighted OR matching whenever earlier tiers return fewer than `top_k`
        candidates, using strong title weighting (`12.0` title vs `1.0` abstract).
        """
        q_info = self.extractor.extract(query)
        q_clean = q_info["cleaned_query"]
        tokens = q_info["tokens"]
        if not tokens and not extra_terms:
            return []

        expansions, _ = self._get_expansions_and_conflicts(q_clean)
        if extra_terms:
            expansions = list(dict.fromkeys(expansions + extra_terms))

        sql = """
            SELECT p.*, bm25(papers_fts, 12.0, 3.0, 1.0) AS bm_score
            FROM papers_fts f
            JOIN papers p ON f.id = p.id
            WHERE papers_fts MATCH ?
            ORDER BY bm_score ASC
            LIMIT ?
        """

        seen_ids: Set[str] = set()
        merged_rows: List[Tuple[Any, float]] = []

        def _run_fts(fts_expr: str, limit_n: int, boost: float = 0.0) -> None:
            """Executes one FTS5 MATCH expression safely and merges unseen rows cleanly."""
            if not fts_expr or len(merged_rows) >= top_k:
                return
            try:
                cur_rows = cur.execute(sql, (fts_expr, limit_n)).fetchall()
            except Exception:
                return
            for r in cur_rows:
                pid = str(r["id"])
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    raw_bm = max(0.0, -float(r["bm_score"] or 0.0)) + boost
                    merged_rows.append((r, raw_bm))
                    if len(merged_rows) >= top_k:
                        break

        # Build selective, fast FTS5 query tiers prioritizing rare/distinctive domain tokens first
        generic_framing = {
            "deep", "learning", "neural", "network", "networks", "image", "images", "classification",
            "detection", "prediction", "predicting", "large", "language", "model", "models", "modeling",
            "training", "data", "representation", "representations", "high", "method", "methods",
            "methodology", "approach", "approaches", "framework", "frameworks", "system", "systems",
            "algorithm", "algorithms", "analysis", "evaluation", "automated", "automatic", "efficient",
            "effective", "improving", "reducing", "real", "time", "applications", "application",
            "clinical", "medical", "scientific", "based", "multi", "modal", "novel",
            "using", "scans", "profiles", "protocols", "recordings", "estimation", "quantification",
            "design", "scale", "problem", "problems", "tasks", "task", "information", "features",
        }
        # Rejoin hyphenated compounds (e.g., pre-training -> pretraining, single-cell -> singlecell)
        compounds = list(dict.fromkeys(
            m.group(1) + m.group(2)
            for m in re.finditer(r"\b([a-z0-9]+)-([a-z0-9]+)\b", (query or "").lower())
            if len(m.group(1) + m.group(2)) >= 4
        ))
        specific = [t for t in tokens if t not in generic_framing and len(t) >= 3]
        anchor_tokens = list(dict.fromkeys(specific + compounds))
        if len(anchor_tokens) < 2:
            anchor_tokens = list(dict.fromkeys([t for t in tokens if len(t) >= 2] + compounds))
        ranked_anchors = sorted(anchor_tokens, key=lambda t: (-len(t), anchor_tokens.index(t)))

        # Tier 0: Exact short phrase + leading token AND + 4-anchor AND (highest precision)
        tier0_clauses: List[str] = []
        safe_phrase = re.sub(r"[^a-zA-Z0-9\s]", " ", q_clean).strip()
        if safe_phrase and len(safe_phrase.split()) <= 5:
            tier0_clauses.append(f'"{safe_phrase}"')
        if len(tokens) >= 2:
            tier0_clauses.append("(" + " AND ".join(f'"{t}"' for t in tokens[:5]) + ")")
        elif len(tokens) == 1:
            tier0_clauses.append(f'"{tokens[0]}"')
        if len(ranked_anchors) >= 4:
            tier0_clauses.append("(" + " AND ".join(f'"{t}"' for t in ranked_anchors[:4]) + ")")

        # Tier 1: Core 3-anchor AND + domain expansions
        tier1_clauses: List[str] = []
        if len(ranked_anchors) >= 3:
            tier1_clauses.append("(" + " AND ".join(f'"{t}"' for t in ranked_anchors[:3]) + ")")
        elif len(ranked_anchors) >= 2:
            tier1_clauses.append("(" + " AND ".join(f'"{t}"' for t in ranked_anchors[:2]) + ")")
        for ex in expansions[:3]:
            safe_ex = re.sub(r"[^a-zA-Z0-9\s]", " ", ex).strip()
            if safe_ex:
                tier1_clauses.append(f'"{safe_ex}"')

        # Tier 2: Pairwise combinations of top-4 domain anchors to fill candidate pool
        pair_clauses: List[str] = []
        top_a = ranked_anchors[:4]
        for i in range(len(top_a)):
            for j in range(i + 1, len(top_a)):
                pair_clauses.append(f'("{top_a[i]}" AND "{top_a[j]}")')

        # Tier 3: Bounded fallback on rarest single anchor token
        rare_top1 = ranked_anchors[0] if ranked_anchors else ""

        with db_session() as conn:
            cur = conn.cursor()
            if tier0_clauses:
                _run_fts(" OR ".join(tier0_clauses), top_k, boost=6.0)
            if len(merged_rows) < top_k and tier1_clauses:
                _run_fts(" OR ".join(tier1_clauses), top_k, boost=4.0)
            if len(merged_rows) < top_k and pair_clauses:
                _run_fts(" OR ".join(pair_clauses[:4]), top_k, boost=1.5)
            if len(merged_rows) < min(top_k, 8) and rare_top1:
                _run_fts(f'"{rare_top1}"', top_k, boost=0.0)

        results: List[Dict[str, Any]] = []
        for rank, (row, score_val) in enumerate(merged_rows, 1):
            paper = dataset_manager._row_to_dict(row)
            results.append({
                "rank": rank,
                "bm25_raw": round(score_val, 4),
                "paper": paper,
            })
        return results

    def semantic_search(self, query: str, top_k: int = 80) -> List[Dict[str, Any]]:
        """
        Runs genuine Sentence-Transformer dense vector search against FAISS IndexFlatIP.
        Returns empty list if Sentence-Transformer FAISS index is not yet built.
        """
        if not self.faiss_ready:
            self._load_faiss_if_valid()
        if not self.faiss_ready or self.faiss_index is None or self.id_map is None:
            return []

        q_info = self.extractor.extract(query)
        q_text = q_info["cleaned_query"] or query
        q_vec = self.embedder.encode([q_text])

        k = min(top_k, self.faiss_index.ntotal)
        sims, indices = self.faiss_index.search(q_vec, k)
        sims_row, idx_row = sims[0], indices[0]

        target_ids = [str(self.id_map[idx]) for idx in idx_row if 0 <= idx < len(self.id_map)]
        papers_map = dataset_manager.get_papers_by_ids(target_ids)

        results: List[Dict[str, Any]] = []
        for rank, (idx, sim) in enumerate(zip(idx_row, sims_row), 1):
            if idx < 0 or idx >= len(self.id_map):
                continue
            pid = str(self.id_map[idx])
            paper = papers_map.get(pid)
            if not paper:
                continue
            results.append({
                "rank": rank,
                "semantic_score": round(max(0.0, float(sim)), 4),
                "paper": paper,
            })
        return results

    def _validate_domain_intent(
        self,
        q_clean: str,
        tokens: List[str],
        expansions: List[str],
        conflicts: List[str],
        title_lower: str,
        abstract_lower: str,
    ) -> bool:
        """
        Ensures a candidate paper matches the true scientific domain intent rather than
        matching a single broad word (e.g., 'cancer' or 'plant').
        """
        combined = f"{title_lower} {abstract_lower}"

        # 1. Reject conflicting modifiers in the title (or prominent clinical mismatch)
        for conf in conflicts:
            if re.search(r"\b" + re.escape(conf) + r"\b", title_lower):
                return False

        # 2. Blood cancer / hematologic domain guard: require hematologic context, reject unrelated cancers
        if any(term in q_clean for term in ["blood cancer", "leukemia", "hematolog"]):
            hema_terms = [
                "leukemia", "leukaemia", "lymphoma", "myeloma", "hematolog", "haematolog",
                "blood cell", "leukocyte", "white blood", "bone marrow", "blast cell", "aml",
                "acute lymphoblastic", "acute lymphocytic", "acute myeloid",
            ]
            if not any(re.search(r"\b" + re.escape(h) + r"(?:s)?\b", combined) for h in hema_terms):
                return False

        # 3. Botanical plant disease guard: reject plantar (foot) and industrial/power plants
        if ("plant" in tokens) and any(t in tokens for t in ["disease", "pathology", "leaf", "leaves", "crop"]):
            if re.search(r"\bplantar\b", combined):
                return False
            if any(re.search(r"\b" + re.escape(p) + r"\b", combined) for p in [
                "power plant", "solar plant", "nuclear plant", "chemical plant", "wastewater"
            ]):
                return False
            has_botanical = any(re.search(r"\b" + re.escape(b) + r"(?:s|es)?\b", combined) for b in [
                "plant", "crop", "leaf", "leaves", "foliar", "tomato", "potato", "apple", "grape", "rice", "corn", "maize",
            ])
            has_disease = any(re.search(r"\b" + re.escape(d) + r"(?:s|es)?\b", combined) for d in [
                "disease", "pathology", "pathogen", "blight", "lesion", "spot", "mildew", "rust", "rot",
            ])
            if not (has_botanical and has_disease):
                return False

        return True

    def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        category_filter: Optional[str] = None,
        min_relevance: float = 0.45,
        use_gemini_fallback: bool = True,
        bypass_cache: bool = False,
        exclude_paper: Optional[Dict[str, Any]] = None,
        include_uploaded: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes full Hybrid Retrieval + Semantic Reranking + RRF + Validation.
        Merges/deduplicates canonical papers across uploaded PDFs and database records,
        optionally excludes a primary uploaded paper so it appears separately,
        and never pads sparse results with unrelated papers.
        """
        q_info = self.extractor.extract(query)
        q_clean = q_info["cleaned_query"] or query.lower().strip()
        tokens = q_info["tokens"]
        expansions, conflicts = self._get_expansions_and_conflicts(q_clean)

        uploaded_list = uploaded_paper_registry.list_papers() if include_uploaded else []
        upload_sig = tuple(
            sorted((str(r.get("canonical_id") or r.get("id") or ""), str(r.get("document_hash") or "")) for r in uploaded_list)
        )
        cache_read_eligible = not bypass_cache and exclude_paper is None
        cache_write_eligible = exclude_paper is None
        cache_key = (q_clean, top_k, category_filter or "", round(min_relevance, 2), self.faiss_ready, upload_sig)
        if cache_read_eligible and cache_key in self._search_cache:
            return dict(self._search_cache[cache_key])

        # Configurable bounded candidate pool improves recall while staying sub-second on CPU
        pool_size = self._pool_size(top_k)
        bm25_hits = self.bm25_search(query, top_k=pool_size)
        sem_hits = self.semantic_search(query, top_k=pool_size)

        # Selective Gemini expansion ONLY when initial candidate pool is very small
        if use_gemini_fallback and (len(bm25_hits) + len(sem_hits)) < 8:
            gemini_terms = self._gemini_expand_query_if_needed(query)
            if gemini_terms:
                expansions = list(dict.fromkeys(expansions + gemini_terms))
                bm25_hits = self.bm25_search(query, top_k=pool_size, extra_terms=gemini_terms)

        # Build unified candidate dictionary keyed by canonical paper ID
        candidates: Dict[str, Dict[str, Any]] = {}
        for item in bm25_hits:
            p = item["paper"]
            pid = uploaded_paper_registry.resolve_canonical_id(p["clean_id"])
            up_match = uploaded_paper_registry.get_paper(pid)
            if up_match and up_match.get("fulltext_available"):
                # Use merged canonical uploaded metadata while keeping relevance stats
                p = {**p, **up_match, "id": pid, "clean_id": pid, "canonical_id": pid}
            candidates[pid] = {
                "paper": p,
                "bm25_rank": item["rank"],
                "bm25_raw": item["bm25_raw"],
                "sem_rank": None,
                "semantic_score": 0.0,
            }
        for item in sem_hits:
            p = item["paper"]
            pid = uploaded_paper_registry.resolve_canonical_id(p["clean_id"])
            if pid not in candidates:
                up_match = uploaded_paper_registry.get_paper(pid)
                if up_match and up_match.get("fulltext_available"):
                    p = {**p, **up_match, "id": pid, "clean_id": pid, "canonical_id": pid}
                candidates[pid] = {
                    "paper": p,
                    "bm25_rank": None,
                    "bm25_raw": 0.0,
                    "sem_rank": item["rank"],
                    "semantic_score": item["semantic_score"],
                }
            else:
                candidates[pid]["sem_rank"] = item["rank"]
                candidates[pid]["semantic_score"] = item["semantic_score"]

        # Include uploaded PDFs & their extracted body passages in Topic Search when relevant
        if include_uploaded and uploaded_list:
            for rec in uploaded_list:
                if exclude_paper and is_same_canonical_paper(rec, exclude_paper):
                    continue
                cid = rec.get("canonical_id") or rec["id"]
                matched_passage = ""
                matched_page = None
                body_token_hits = 0
                dh = rec.get("document_hash") or ""
                cache_json = config.UPLOADS_DIR / f".cache_{dh[:16]}.json" if dh else None
                if rec.get("fulltext_available") and cache_json and cache_json.exists():
                    try:
                        with open(cache_json, "r", encoding="utf-8") as cf:
                            ext_cached = json.load(cf)
                        best_hits = 0
                        for ch in ext_cached.get("chunks", []):
                            ct = ch.get("text", "")
                            ct_low = ct.lower()
                            hits = sum(
                                1 for t in tokens if re.search(r"\b" + re.escape(t) + r"(?:s|es)?\b", ct_low)
                            )
                            if q_clean and q_clean in ct_low:
                                hits = max(hits, 2)
                            if hits > best_hits:
                                best_hits = hits
                                matched_passage = ct[:220]
                                matched_page = ch.get("page_number")
                        body_token_hits = best_hits
                    except Exception:
                        pass

                title_abs_low = f"{rec.get('title', '')} {rec.get('abstract', '')}".lower()
                meta_hits = sum(
                    1 for t in tokens if re.search(r"\b" + re.escape(t) + r"(?:s|es)?\b", title_abs_low)
                )
                if q_clean and q_clean in title_abs_low:
                    meta_hits = max(meta_hits, 2)
                if cid in candidates:
                    if matched_passage:
                        candidates[cid]["matched_passage"] = matched_passage
                        candidates[cid]["matched_page"] = matched_page
                elif meta_hits >= 1 or body_token_hits >= 1:
                    candidates[cid] = {
                        "paper": rec,
                        "bm25_rank": 1 if (meta_hits + body_token_hits) >= max(1, len(tokens) // 2) else 20,
                        "bm25_raw": float(meta_hits + body_token_hits),
                        "sem_rank": None,
                        "semantic_score": 0.0,
                        "matched_passage": matched_passage,
                        "matched_page": matched_page,
                    }

        # Filter by category & domain intent before computing batch Sentence-Transformer similarity
        filtered_list: List[Dict[str, Any]] = []
        for pid, data in candidates.items():
            paper = data["paper"]
            if category_filter and category_filter.lower() not in (paper.get("category_code") or "").lower():
                continue
            t_low = (paper.get("title") or "").lower()
            a_low = f"{paper.get('abstract') or ''} {data.get('matched_passage') or ''}".lower()
            if not self._validate_domain_intent(q_clean, tokens, expansions, conflicts, t_low, a_low):
                continue
            filtered_list.append(data)

        # Compute true Sentence-Transformer cosine similarity across query + filtered candidates in ONE batch
        if filtered_list:
            q_str = f"{q_clean} {' '.join(expansions[:3])}".strip()
            doc_texts = [
                f"{d['paper']['title']}. {(d['paper'].get('abstract') or d.get('matched_passage') or '')[:170]}"
                for d in filtered_list
            ]
            all_vecs = self.embedder.encode([q_str] + doc_texts, batch_size=64)
            q_vec = all_vecs[0]
            doc_vecs = all_vecs[1:]
            cos_scores = np.dot(doc_vecs, q_vec)

            # Assign semantic ranks based on real cosine similarity
            sem_order = np.argsort(-cos_scores)
            sem_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(sem_order)}
        else:
            cos_scores = np.array([], dtype=np.float32)
            sem_rank_map = {}

        rrf_k = config.RRF_K
        max_rrf = (1.0 / (rrf_k + 1)) + (1.0 / (rrf_k + 1))
        max_bm25 = max([d["bm25_raw"] for d in filtered_list], default=1.0) or 1.0

        scored_results: List[Dict[str, Any]] = []
        for idx, data in enumerate(filtered_list):
            paper = data["paper"]
            t_low = paper["title"].lower()
            a_low = paper["abstract"].lower()

            real_sem = max(0.0, float(cos_scores[idx])) if len(cos_scores) > idx else 0.0
            b_rank = data["bm25_rank"] if data["bm25_rank"] is not None else 150
            s_rank = sem_rank_map.get(idx, 150)

            rrf_score = (1.0 / (rrf_k + b_rank)) + (1.0 / (rrf_k + s_rank))
            rrf_norm = rrf_score / max_rrf
            bm25_norm = min(1.0, data["bm25_raw"] / max_bm25) if data["bm25_rank"] is not None else 0.0

            # Lexical & expansion concept coverage with strict word boundaries
            t_hits = sum(
                1 for t in tokens if re.search(r"\b" + re.escape(t) + r"(?:s|es)?\b", t_low)
            )
            a_hits = sum(
                1 for t in tokens if re.search(r"\b" + re.escape(t) + r"(?:s|es)?\b", a_low)
            )
            exp_title_hits = [
                ex for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", t_low)
            ]
            exp_abs_hits = [
                ex for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", a_low)
            ]

            c_title = t_hits / max(len(tokens), 1)
            c_abs = a_hits / max(len(tokens), 1)
            exact_title = q_clean in t_low
            exact_abs = q_clean in a_low

            concept_score = min(
                1.0,
                (0.55 * c_title)
                + (0.25 * c_abs)
                + (0.30 if exact_title else (0.22 if exp_title_hits else 0.0))
                + (0.15 if exact_abs else (0.10 if exp_abs_hits else 0.0)),
            )

            # Calibrated hybrid relevance combining real cosine similarity, RRF, and concept alignment
            relevance = (0.42 * real_sem) + (0.24 * rrf_norm) + (0.14 * bm25_norm) + (0.20 * concept_score)
            if exact_title or (c_title >= 0.85 and len(tokens) >= 2):
                relevance = max(relevance, 0.78 + 0.18 * real_sem)
            elif exp_title_hits and (c_abs >= 0.45 or len(tokens) <= 3):
                relevance = max(relevance, 0.72 + 0.16 * real_sem)

            if data.get("matched_passage"):
                mp_low = data["matched_passage"].lower()
                p_hits = sum(
                    1 for t in tokens
                    if re.search(r"\b" + re.escape(t) + r"(?:s|es)?\b", mp_low)
                )
                if (q_clean and q_clean in mp_low) or p_hits >= max(1, len(tokens) // 2):
                    relevance = max(relevance, 0.78 + 0.14 * real_sem)

            relevance = round(min(0.99, max(0.0, relevance)), 4)

            if relevance < min_relevance:
                continue

            # Clear match explanation describing why this paper matched
            reasons: List[str] = []
            if exact_title:
                reasons.append(f"Exact query topic in title ('{q_clean}')")
            elif exp_title_hits:
                reasons.append(f"Domain concept '{exp_title_hits[0]}' matched in title")
            elif c_title >= 0.5 and tokens:
                reasons.append(f"{t_hits}/{len(tokens)} query terms in title")

            if data.get("matched_passage"):
                pg_lbl = f"Page {data['matched_page']}" if data.get("matched_page") else "Uploaded PDF"
                reasons.append(f"Matched uploaded full text ({pg_lbl})")
            elif exact_abs and not exact_title:
                reasons.append("Exact phrase matched in abstract")
            elif exp_abs_hits and not exp_title_hits:
                reasons.append(f"Related concept '{exp_abs_hits[0]}' verified in abstract")

            if real_sem >= 0.55:
                reasons.append("Strong topical relevance")
            elif not reasons:
                reasons.append("Relevant keyword and topic alignment")

            matched_kws = [
                kw for kw in (q_info["keywords"] + exp_title_hits + exp_abs_hits)
                if re.search(r"\b" + re.escape(kw.lower()) + r"\b", f"{t_low} {a_low} {(data.get('matched_passage') or '').lower()}")
            ]

            item_dict: Dict[str, Any] = {
                "paper": paper,
                "clean_id": paper.get("canonical_id") or paper["clean_id"],
                "relevance_score": relevance,
                "relevance_pct": int(round(relevance * 100)),
                "semantic_score": round(real_sem, 4),
                "bm25_rank": data["bm25_rank"],
                "rrf_score": round(rrf_score, 6),
                "match_reason": " · ".join(reasons),
                "matching_keywords": list(dict.fromkeys(matched_kws))[:6],
            }
            if data.get("matched_passage"):
                item_dict["matched_passage"] = data["matched_passage"]
                item_dict["matched_page"] = data.get("matched_page")
            scored_results.append(item_dict)

        # Sort descending by relevance score then RRF score and deduplicate by canonical paper identity
        scored_results.sort(key=lambda x: (x["relevance_score"], x["rrf_score"]), reverse=True)
        deduped: List[Dict[str, Any]] = []
        internal_dups = 0
        for item in scored_results:
            if any(is_same_canonical_paper(item["paper"], kept["paper"]) for kept in deduped):
                internal_dups += 1
                continue
            deduped.append(item)

        top_candidates = deduped[:top_k]
        duplicates_excluded = internal_dups
        if exclude_paper is not None:
            filtered_top = []
            for item in top_candidates:
                if is_same_canonical_paper(item["paper"], exclude_paper):
                    duplicates_excluded += 1
                    continue
                filtered_top.append(item)
            top_results = filtered_top
        else:
            top_results = top_candidates

        warning_msg: Optional[str] = None
        if len(top_results) == 0:
            warning_msg = (
                f"No research papers met the relevance threshold ({int(min_relevance * 100)}%) "
                f"for '{query}'. Try refining your research keywords."
            )
        elif exclude_paper is None and len(top_results) < top_k:
            warning_msg = (
                f"Found {len(top_results)} relevant papers matching '{query}'. "
                f"Did not pad the remaining {top_k - len(top_results)} slots with unrelated results."
            )

        payload = {
            "query": query,
            "cleaned_query": q_clean,
            "primary_topic": q_info["primary_topic"],
            "keywords": q_info["keywords"],
            "faiss_index_active": self.faiss_ready,
            "requested_top_k": top_k,
            "total_relevant_found": len(top_results) if exclude_paper is not None else len(deduped),
            "returned_count": len(top_results),
            "duplicates_excluded": duplicates_excluded,
            "insufficient_warning": warning_msg,
            "results": top_results,
        }
        if cache_write_eligible:
            if len(self._search_cache) >= 64:
                self._search_cache.clear()
            self._search_cache[cache_key] = payload
        return dict(payload)

    def semantic_rerank_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Pure Sentence-Transformer semantic reranking over BM25 FTS5 candidates (without RRF).
        Explicitly operates over BM25 candidate pools rather than full-corpus FAISS vectors.
        """
        pool_size = self._pool_size(top_k)
        bm25_hits = self.bm25_search(query, top_k=pool_size)
        if not bm25_hits:
            return []
        doc_texts = [
            f"{h['paper']['title']}. {(h['paper'].get('abstract') or '')[:170]}"
            for h in bm25_hits
        ]
        all_vecs = self.embedder.encode([query.strip()] + doc_texts, batch_size=64)
        q_vec = all_vecs[0]
        doc_vecs = all_vecs[1:]
        cos_scores = np.dot(doc_vecs, q_vec)
        order = np.argsort(-cos_scores)
        reranked: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for idx in order:
            h = bm25_hits[int(idx)]
            cid = h["paper"]["clean_id"]
            if cid in seen:
                continue
            seen.add(cid)
            reranked.append({
                "rank": len(reranked) + 1,
                "semantic_score": round(max(0.0, float(cos_scores[int(idx)])), 4),
                "paper": h["paper"],
            })
            if len(reranked) >= top_k:
                break
        return reranked


retrieval_engine = HybridRetrievalEngine()
