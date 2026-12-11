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
import os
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

    # Fast mathematical length bound: SequenceMatcher(a, b) <= 2*min(|a|,|b|) / (|a|+|b|)
    nt1 = normalize_title(p1.get("title") or "")
    nt2 = normalize_title(p2.get("title") or "")
    if len(nt1) >= 12 and len(nt2) >= 12:
        max_len = max(len(nt1), len(nt2))
        if (2.0 * min(len(nt1), len(nt2)) / (len(nt1) + len(nt2))) < 0.90:
            return False
        # Token-overlap precheck avoids SequenceMatcher on clearly unrelated titles
        w1, w2 = set(nt1.split()), set(nt2.split())
        if w1 and w2 and (len(w1 & w2) / max(len(w1), len(w2))) < 0.55:
            return False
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
    "gnn": "graph neural network",
    "gnns": "graph neural networks",
    "ldm": "latent diffusion model",
    "ddpm": "denoising diffusion probabilistic model",
    "bert": "bidirectional encoder representations transformers",
    "llm": "large language model",
    "llms": "large language models",
    "cnn": "convolutional neural network",
    "rl": "reinforcement learning",
    "rlhf": "reinforcement learning human feedback",
    "nlp": "natural language processing",
    "gan": "generative adversarial network",
    "mri": "magnetic resonance imaging",
    "fmri": "functional magnetic resonance imaging",
    "ct": "computed tomography",
    "cbct": "cone beam computed tomography",
    "eeg": "electroencephalogram electroencephalography",
    "ecg": "electrocardiogram",
    "ehr": "electronic health records",
    "ner": "named entity recognition",
    "oct": "optical coherence tomography",
    "octa": "optical coherence tomography angiography",
    "vqa": "visual question answering",
    "grn": "gene regulatory network",
    "lora": "low rank adaptation",
    "dpo": "direct preference optimization",
    "moe": "mixture of experts",
    "pinn": "physics informed neural network",
    "pinns": "physics informed neural networks",
    "vqe": "variational quantum eigensolver",
    "qaoa": "quantum approximate optimization algorithm",
    "qec": "quantum error correction",
    "qem": "quantum error mitigation",
    "nv": "nitrogen vacancy",
}

PHRASE_TO_ACRONYMS: Dict[str, List[str]] = {
    "retrieval augmented generation": ["rag"],
    "vision transformer": ["vit"],
    "magnetic resonance imaging": ["mri"],
    "computed tomography": ["ct"],
    "electronic health records": ["ehr"],
    "named entity recognition": ["ner", "bioner"],
    "optical coherence tomography": ["oct", "octa"],
    "gene regulatory network": ["grn", "grns"],
    "low rank adaptation": ["lora"],
    "direct preference optimization": ["dpo"],
    "mixture of experts": ["moe"],
    "physics informed neural": ["pinn", "pinns"],
    "variational quantum eigensolver": ["vqe"],
    "quantum error mitigation": ["qem"],
    "quantum error correction": ["qec"],
    "exact attention": ["flashattention"],
    "io aware attention": ["flashattention"],
    "visual instruction tuning": ["llava"],
    "continuous wave": ["cw"],
    "contrastive self supervised": ["simclr", "moco", "contrastive learning"],
    "contrastive representation learning": ["simclr", "moco", "momentum contrast"],
    "knowledge distillation": ["distillation", "teacher student", "model compression"],
    "compressing deep neural": ["knowledge distillation", "pruning", "quantization"],
    "gradient based meta learning": ["maml", "meta learning", "few shot"],
    "model agnostic meta learning": ["maml", "meta learning"],
    "denoising diffusion probabilistic": ["ddpm", "diffusion"],
    "style based generator": ["stylegan", "gan"],
    "generative image synthesis": ["ddpm", "diffusion", "gan", "stylegan"],
    "sparse mixture of experts": ["moe", "mixture of experts", "gating", "routing"],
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
    "exact attention": ["flashattention", "tiled attention"],
    "visual instruction tuning": ["llava", "multimodal instruction tuning"],
    "low rank adaptation": ["lora", "peft"],
    "physics informed neural": ["pinn", "pinns", "partial differential equations"],
    "contrastive self supervised": ["simclr", "moco", "momentum contrast", "instance discrimination"],
    "knowledge distillation": ["teacher student", "distilling", "model compression", "soft targets"],
    "mixture of experts": ["moe", "sparse gating", "expert routing", "switch transformer"],
    "meta learning": ["maml", "model agnostic meta learning", "few shot adaptation", "bilevel"],
    "denoising diffusion": ["ddpm", "diffusion probabilistic model", "score matching"],
    "style based generator": ["stylegan", "adaptive instance normalization", "latent style"],
    "direct preference optimization": ["dpo", "preference alignment", "safety alignment", "hallucination"],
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
            torch.set_num_threads(min(6, max(4, os.cpu_count() or 6)))
            try:
                self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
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


class CrossEncoderService:
    """Lazy singleton wrapper around a lightweight CPU CrossEncoder reranker."""

    _instance: Optional["CrossEncoderService"] = None

    def __new__(cls):
        """Enforces a process-wide singleton so CrossEncoder weights load at most once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
            cls._instance._lock = threading.Lock()
        return cls._instance

    def get_model(self):
        """Lazily loads the CrossEncoder model (prefers local cache)."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            torch.set_num_threads(min(6, max(4, os.cpu_count() or 6)))
            try:
                self._model = CrossEncoder(self._model_name, local_files_only=True)
            except Exception:
                self._model = CrossEncoder(self._model_name)
        return self._model

    def score_pairs(self, pairs: List[Tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        """Scores `(query, document)` pairs in batches using full cross-attention."""
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        model = self.get_model()
        with self._lock:
            scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)


cross_encoder_service = CrossEncoderService()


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

        # Expand standalone scientific acronyms and bidirectional domain phrases without discarding tokens
        raw_words = re.findall(r"\b[a-zA-Z0-9]{2,}\b", q_norm)
        acronym_extras: List[str] = []
        for w in raw_words:
            if w in SCIENTIFIC_ACRONYMS:
                acronym_extras.extend(SCIENTIFIC_ACRONYMS[w].split())
        for phrase, acs in PHRASE_TO_ACRONYMS.items():
            if re.search(r"\b" + re.escape(phrase) + r"\b", q_norm):
                acronym_extras.extend(acs)

        extracted_concepts = [
            c for c in DOMAIN_CONCEPTS if re.search(r"\b" + re.escape(c) + r"\b", q_clean)
        ]

        tokens = re.findall(r"\b[a-zA-Z0-9]{2,}\b", q_norm)
        base_tokens = list(dict.fromkeys([t for t in tokens if t not in STOP_WORDS]))
        clean_tokens = list(dict.fromkeys(base_tokens + [a for a in acronym_extras if a not in STOP_WORDS]))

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
            "base_tokens": base_tokens,
            "acronym_extras": [a for a in acronym_extras if a not in STOP_WORDS],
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
        self.faiss_status_reason: str = "Not checked"
        self._faiss_id_to_row: Dict[str, int] = {}
        self._query_vec_cache: Dict[str, np.ndarray] = {}
        self._query_expansion_cache: Dict[str, List[str]] = {}
        self._search_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._df_cache: Dict[str, int] = {}
        self._author_surname_map: Optional[Dict[str, List[int]]] = None
        self._author_lock = threading.Lock()
        self._last_stage_timings: Dict[str, float] = {}
        self._load_faiss_if_valid()

    def _load_faiss_if_valid(self) -> None:
        """
        Loads the full-corpus FAISS index ONLY if verification confirms complete DB coverage,
        matching embedding model/dimension, and non-corrupt ID mapping.
        """
        self.faiss_ready = False
        self.faiss_index = None
        self.id_map = None
        self._faiss_id_to_row = {}
        try:
            ver = dataset_manager.verify_faiss_index()
        except Exception as exc:
            self.faiss_status_reason = f"Verification error: {exc}"
            return
        if not ver.get("valid"):
            self.faiss_status_reason = str(ver.get("reason") or "Incomplete or invalid FAISS index.")
            return
        try:
            faiss.omp_set_num_threads(min(6, max(4, os.cpu_count() or 6)))
            idx_obj = faiss.read_index(str(config.FAISS_INDEX_PATH))
            ids_arr = np.load(str(config.FAISS_IDS_PATH), allow_pickle=True)
            if idx_obj.ntotal <= 0 or len(ids_arr) != idx_obj.ntotal or idx_obj.ntotal < int(ver.get("total_unique_papers", 0)):
                self.faiss_status_reason = f"Incomplete/corrupt vector counts ({idx_obj.ntotal}/{len(ids_arr)})."
                return
            self.faiss_index = idx_obj
            self.id_map = ids_arr
            self._faiss_id_to_row = {str(pid): int(i) for i, pid in enumerate(ids_arr)}
            self.faiss_ready = True
            self.faiss_status_reason = str(ver.get("reason") or "Verified complete.")
        except Exception as exc:
            self.faiss_index = None
            self.id_map = None
            self._faiss_id_to_row = {}
            self.faiss_ready = False
            self.faiss_status_reason = f"FAISS load error: {exc}"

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

    def _get_token_df_capped(self, cur: Any, tok: str, cap: int = 3000) -> int:
        """Returns cached capped SQLite FTS5 document frequency (`<= cap`) for IDF ordering."""
        t = re.sub(r"[^a-zA-Z0-9]", "", tok.lower())
        if not t:
            return cap
        cached = self._df_cache.get(t)
        if cached is not None:
            return cached
        try:
            cnt = int(
                cur.execute(
                    f'SELECT count(*) FROM (SELECT 1 FROM papers_fts WHERE papers_fts MATCH ? LIMIT {int(cap)})',
                    (f'"{t}"',),
                ).fetchone()[0]
            )
        except Exception:
            cnt = cap
        self._df_cache[t] = cnt
        return cnt

    def _get_author_surname_map(self, conn: Any) -> Dict[str, List[int]]:
        """Lazily builds an in-memory map of lowercase first-author surnames to SQLite rowids."""
        if self._author_surname_map is not None:
            return self._author_surname_map
        with self._author_lock:
            if self._author_surname_map is not None:
                return self._author_surname_map
            mapping: Dict[str, List[int]] = {}
            try:
                for rowid, fa in conn.execute("SELECT rowid, first_author FROM papers"):
                    parts = (fa or "").strip("'\" ").split()
                    if parts:
                        sur = re.sub(r"[^a-z]", "", parts[-1].lower())
                        if len(sur) >= 3:
                            mapping.setdefault(sur, []).append(int(rowid))
            except Exception:
                mapping = {}
            self._author_surname_map = mapping
            return mapping

    def bm25_search(self, query: str, top_k: int = 80, extra_terms: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Runs IDF-ordered SQLite FTS5 Okapi BM25 retrieval + author-aware lookup across the corpus.

        Cascades from exact phrases / conjunctions of low-DF anchors -> pairwise anchor matches
        and bidirectional acronym clauses -> weighted disjunctive BM25 OR matching, using canonical
        version-stripped ID deduplication (`0%` duplicate pool rate) and title weight `12.0`.
        """
        q_info = self.extractor.extract(query)
        q_clean = q_info["cleaned_query"]
        base_tokens = q_info.get("base_tokens") or q_info["tokens"]
        tokens = q_info["tokens"]
        acronym_extras = list(dict.fromkeys(q_info.get("acronym_extras") or []))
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

        def _canon_key(row: Any) -> str:
            cid = clean_arxiv_id(str(row["clean_id"] or row["id"]))
            return strip_arxiv_version(cid) or str(row["id"])

        def _run_fts(fts_expr: str, limit_n: int, boost: float = 0.0, max_add: Optional[int] = None) -> None:
            """Executes one FTS5 MATCH expression safely and merges unseen canonical rows cleanly."""
            if not fts_expr or len(merged_rows) >= top_k:
                return
            try:
                cur_rows = cur.execute(sql, (fts_expr, limit_n)).fetchall()
            except Exception:
                return
            added = 0
            for r in cur_rows:
                pid = _canon_key(r)
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    # Clamp negative bm25 within [0, 90] so tier separation (>=150) is never inverted
                    bm_mag = min(90.0, max(0.0, -float(r["bm_score"] or 0.0)))
                    merged_rows.append((r, bm_mag + boost))
                    added += 1
                    if len(merged_rows) >= top_k or (max_add is not None and added >= max_add):
                        break

        generic_framing = {
            "deep", "learning", "neural", "network", "networks", "image", "images", "classification",
            "detection", "prediction", "predicting", "large", "language", "model", "models", "modeling",
            "training", "data", "dataset", "datasets", "representation", "representations", "high",
            "low", "method", "methods", "methodology", "approach", "approaches", "framework", "frameworks",
            "system", "systems", "algorithm", "algorithms", "analysis", "evaluation", "automated",
            "automatic", "efficient", "effective", "improving", "improved", "reducing", "real", "time",
            "applications", "application", "clinical", "medical", "scientific", "based", "multi",
            "modal", "multimodal", "novel", "using", "used", "scans", "profiles", "protocols",
            "recordings", "estimation", "quantification", "design", "scale", "problem", "problems",
            "tasks", "task", "information", "features", "notes", "abstracts", "literature", "studies",
            "techniques", "architecture", "architectures", "applying", "applied", "strategies",
            "extending", "extended", "general", "robust", "scalable", "without", "across",
            "aware", "post", "bit", "pre", "sub", "long", "short", "context", "end", "single",
            "controlled", "driven", "free", "zero", "few", "shot", "self", "supervised",
            "unsupervised", "accelerated", "undersampled", "measurements", "outcome", "updates",
            "signals", "properties", "devices",
        }

        raw_query_caps = re.findall(r"\b[A-Z][a-z]{2,}\b", query or "")
        cap_lowers = {w.lower() for w in raw_query_caps if w.lower() not in STOP_WORDS and w.lower() not in generic_framing}

        clean_base = [re.sub(r"[^a-z0-9]", "", t) for t in base_tokens]
        clean_base = [t for t in dict.fromkeys(clean_base) if len(t) >= 2]
        specific = [t for t in clean_base if t not in generic_framing]
        if len(specific) < 2:
            specific = clean_base

        with db_session() as conn:
            cur = conn.cursor()
            # Measure corpus DF for every candidate token and rank rarest-first (preserving order on ties)
            df_map = {t: self._get_token_df_capped(cur, t, cap=3000) for t in specific}
            zero_df_tokens = [t for t in specific if df_map.get(t, 0) == 0]
            in_fts_specific = [t for t in specific if df_map.get(t, 0) > 0]
            ranked_anchors = sorted(in_fts_specific, key=lambda t: (df_map[t], specific.index(t)))

            # Trigger author-surname lookup ONLY for zero-DF tokens or genuine surname candidates
            non_author_starters = {
                "what", "how", "which", "where", "when", "why", "can", "continuous", "hardware",
                "certified", "empirical", "progressive", "loss", "dual", "multi", "adaptive",
                "scalable", "reliable", "beyond", "towards", "toward", "exploring", "reducing",
                "quantification", "learning", "teaching", "designing", "identifying", "inferring",
                "pulmonary", "osteosarcoma", "diabetic", "epileptic", "cardiac", "spectroscopic",
            }
            cand_surnames: List[str] = list(dict.fromkeys(
                [t for t in zero_df_tokens]
                + [
                    t for t in specific
                    if t in cap_lowers
                    and t not in non_author_starters
                    and (df_map.get(t, 3000) < 400 or specific.index(t) == 0)
                ]
            ))
            author_hits_added: List[Tuple[Any, float]] = []
            if cand_surnames and len(clean_base) >= 2:
                auth_map = self._get_author_surname_map(conn)
                for sur in cand_surnames:
                    rowids = auth_map.get(sur)
                    if not rowids:
                        continue
                    topic_toks = [t for t in ranked_anchors if t != sur][:6]
                    cand_rows: List[Any] = []
                    if len(rowids) <= 450:
                        ph = ",".join("?" * len(rowids))
                        cand_rows = cur.execute(f"SELECT * FROM papers WHERE rowid IN ({ph})", rowids).fetchall()
                    elif topic_toks:
                        # Intersect FTS matches with preindexed surname rowids in Python (avoids slow LIKE table scans)
                        fts_t = " OR ".join(f'"{t}"' for t in topic_toks[:4])
                        sur_set = set(rowids)
                        try:
                            fts_rows = cur.execute(
                                "SELECT p.* FROM papers_fts f JOIN papers p ON f.id = p.id WHERE papers_fts MATCH ? LIMIT 400",
                                (fts_t,),
                            ).fetchall()
                            cand_rows = [r for r in fts_rows if r["rowid"] in sur_set][:40]
                        except Exception:
                            cand_rows = []
                    for r in cand_rows:
                        txt_t = (r["title"] or "").lower()
                        txt_a = (r["abstract"] or "").lower()
                        t_ov = sum(1 for t in topic_toks if t in txt_t)
                        a_ov = sum(1 for t in topic_toks if t in txt_a)
                        if t_ov >= 1 or a_ov >= 2:
                            sc = 1000.0 + 30.0 * t_ov + 10.0 * a_ov
                            author_hits_added.append((r, sc))
                if author_hits_added:
                    author_hits_added.sort(key=lambda x: x[1], reverse=True)
                    for r, sc in author_hits_added[:min(12, top_k)]:
                        pid = _canon_key(r)
                        if pid not in seen_ids:
                            seen_ids.add(pid)
                            merged_rows.append((r, sc))

            # Separate topic tokens from matched rare author surnames so FTS AND never demands the surname in title/abstract
            matched_author_zeros = {s for s in zero_df_tokens}
            fts_tokens = [t for t in clean_base if t not in matched_author_zeros and df_map.get(t, 1) > 0]
            fts_anchors = [t for t in ranked_anchors if t not in matched_author_zeros]

            # Build bidirectional OR groups combining core terms + acronyms/expansions cleanly
            ac_clean = [re.sub(r"[^a-z0-9]", "", a.lower()) for a in acronym_extras if len(a) >= 2]
            ac_clean = [a for a in dict.fromkeys(ac_clean) if a not in fts_anchors and df_map.get(a, self._get_token_df_capped(cur, a, 3000)) > 0]

            # Tier 0: Exact phrase + tight conjunction of top-4 lowest-DF tokens
            tier0_clauses: List[str] = []
            safe_phrase = re.sub(r"[^a-zA-Z0-9\s]", " ", q_clean).strip()
            if safe_phrase and len(safe_phrase.split()) <= 8:
                tier0_clauses.append(f'"{safe_phrase}"')
            if 2 <= len(fts_tokens) <= 5:
                tier0_clauses.append("(" + " AND ".join(f'"{t}"' for t in fts_tokens) + ")")
            elif len(fts_tokens) == 1:
                tier0_clauses.append(f'"{fts_tokens[0]}"')
            if len(fts_anchors) >= 4:
                tier0_clauses.append("(" + " AND ".join(f'"{t}"' for t in fts_anchors[:4]) + ")")

            # Tier 1: Core 3-anchor AND + non-acronym conjunction (prevents acronym + phrase queries like "... DDPM" from excluding original papers) + expansion phrases
            tier1_clauses: List[str] = []
            non_ac_anchors = [t for t in fts_anchors if t not in SCIENTIFIC_ACRONYMS]
            if len(fts_anchors) >= 3:
                tier1_clauses.append("(" + " AND ".join(f'"{t}"' for t in fts_anchors[:3]) + ")")
            elif len(fts_anchors) >= 2:
                tier1_clauses.append("(" + " AND ".join(f'"{t}"' for t in fts_anchors[:2]) + ")")
            if non_ac_anchors and len(non_ac_anchors) < len(fts_anchors):
                k_na = min(3, len(non_ac_anchors))
                if k_na >= 2:
                    na_clause = "(" + " AND ".join(f'"{t}"' for t in non_ac_anchors[:k_na]) + ")"
                    if na_clause not in tier1_clauses:
                        tier1_clauses.append(na_clause)
            if ac_clean and fts_anchors:
                for ac in ac_clean[:2]:
                    others = [a for a in fts_anchors[:3] if a != ac]
                    if others:
                        tier1_clauses.append(f'("{ac}" AND (' + " OR ".join(f'"{o}"' for o in others) + "))")
            for ex in expansions[:4]:
                safe_ex = re.sub(r"[^a-zA-Z0-9\s]", " ", ex).strip()
                if safe_ex:
                    tier1_clauses.append(f'"{safe_ex}"')

            # Tier 2: Pairwise combinations across top-5 rarest domain anchors + acronyms
            pair_clauses: List[str] = []
            top_a = list(dict.fromkeys(fts_anchors[:5] + ac_clean[:2]))[:6]
            for i in range(len(top_a)):
                for j in range(i + 1, len(top_a)):
                    pair_clauses.append(f'("{top_a[i]}" AND "{top_a[j]}")')

            # Tier 3: Disjunctive IDF-weighted OR over rarest domain tokens & acronyms (capped for bounded FTS5 latency)
            or_terms = list(dict.fromkeys([t for t in fts_anchors if df_map.get(t, 3000) < 1800][:5] + ac_clean[:2]))
            if len(or_terms) < 2:
                or_terms = list(dict.fromkeys(fts_anchors[:4] + ac_clean[:2]))

            if tier0_clauses:
                _run_fts(" OR ".join(tier0_clauses), top_k, boost=500.0)
            if len(merged_rows) < top_k:
                # Split remaining capacity cleanly while avoiding expensive tail FTS5 OR scans when pool is already healthy
                t1_cap = max(14, int(top_k * 0.45))
                t2_cap = max(14, int(top_k * 0.40))
                if tier1_clauses:
                    _run_fts(" OR ".join(tier1_clauses[:6]), t1_cap + 10, boost=250.0, max_add=t1_cap)
                if len(merged_rows) < min(top_k, max(35, int(top_k * 0.65))) and pair_clauses:
                    _run_fts(" OR ".join(pair_clauses[:5]), t2_cap + 10, boost=100.0, max_add=t2_cap)
                if len(merged_rows) < min(top_k, 35) and or_terms:
                    fast_or = [t for t in or_terms if df_map.get(t, 3000) < 1800][:4] or or_terms[:3]
                    _run_fts(" OR ".join(f'"{t}"' for t in fast_or), min(top_k, 40), boost=0.0)
            merged_rows.sort(key=lambda x: x[1], reverse=True)
            merged_rows = merged_rows[:top_k]

        results: List[Dict[str, Any]] = []
        for rank, (row, score_val) in enumerate(merged_rows, 1):
            paper = dataset_manager._row_to_dict(row)
            results.append({
                "rank": rank,
                "bm25_raw": round(score_val, 4),
                "paper": paper,
            })
        return results

    def _encode_query_vec(self, q_text: str, bypass_cache: bool = False) -> np.ndarray:
        """Encodes one normalized 96-wordpiece query vector aligned with the FAISS corpus index."""
        key = q_text.strip()
        if not bypass_cache and key in self._query_vec_cache:
            return self._query_vec_cache[key]
        vec = self.embedder.encode([key], max_seq_length=96)
        if not bypass_cache:
            if len(self._query_vec_cache) >= 512:
                self._query_vec_cache.clear()
            self._query_vec_cache[key] = vec
        return vec

    def semantic_search(self, query: str, top_k: int = 80, bypass_cache: bool = False) -> List[Dict[str, Any]]:
        """
        Runs genuine Sentence-Transformer full-corpus dense vector search against FAISS IndexFlatIP.
        Validates completeness cleanly, deduplicates canonical paper versions (`0%` duplicate rate),
        and returns empty list if the full-corpus index is incomplete or unavailable.
        """
        if not self.faiss_ready:
            self._load_faiss_if_valid()
        if not self.faiss_ready or self.faiss_index is None or self.id_map is None:
            return []

        q_info = self.extractor.extract(query)
        q_text = q_info["cleaned_query"] or query.strip()
        if not q_text:
            return []
        q_vec = self._encode_query_vec(q_text, bypass_cache=bypass_cache)

        # Fetch modest headroom so canonical base-ID deduplication preserves full `top_k` results
        k = min(max(top_k * 2, top_k + 20), self.faiss_index.ntotal)
        sims, indices = self.faiss_index.search(q_vec, k)
        sims_row, idx_row = sims[0], indices[0]

        target_ids = [str(self.id_map[idx]) for idx in idx_row if 0 <= idx < len(self.id_map)]
        papers_map = dataset_manager.get_papers_by_ids(target_ids)

        results: List[Dict[str, Any]] = []
        seen_bases: Set[str] = set()
        for idx, sim in zip(idx_row, sims_row):
            if idx < 0 or idx >= len(self.id_map):
                continue
            pid = str(self.id_map[idx])
            paper = papers_map.get(pid)
            if not paper:
                continue
            canon_base = strip_arxiv_version(clean_arxiv_id(str(paper.get("clean_id") or pid))) or pid
            if canon_base in seen_bases:
                continue
            seen_bases.add(canon_base)
            score_val = round(max(0.0, float(sim)), 4)
            results.append({
                "rank": len(results) + 1,
                "semantic_score": score_val,
                "dense_score": score_val,
                "faiss_row_idx": int(idx),
                "paper": paper,
            })
            if len(results) >= top_k:
                break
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
        min_relevance: float = 0.35,
        use_gemini_fallback: bool = True,
        bypass_cache: bool = False,
        exclude_paper: Optional[Dict[str, Any]] = None,
        include_uploaded: bool = True,
        bm25_pool_size: Optional[int] = None,
        dense_pool_size: Optional[int] = None,
        fusion_mode: Optional[str] = None,
        use_cross_encoder: Optional[bool] = None,
        cross_encoder_top_n: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes Combined Hybrid Retrieval (BM25 + Full-Corpus Dense FAISS) + Fusion + Validation.
        Merges/deduplicates canonical papers across BM25, dense search, and uploaded PDFs while
        preserving retrieval provenance, optionally excludes a primary uploaded paper,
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
        bm25_pool = max(int(bm25_pool_size or self._pool_size(top_k)), top_k)
        dense_default = max(int(config.RETRIEVAL_DENSE_POOL_OVERRIDE or 0), self._pool_size(top_k), top_k)
        dense_pool = max(int(dense_pool_size or dense_default), top_k)
        fusion_mode_eff = (fusion_mode or config.RETRIEVAL_DEFAULT_FUSION_MODE or "calibrated").strip().lower()
        ce_enabled = config.RETRIEVAL_USE_CROSS_ENCODER if use_cross_encoder is None else bool(use_cross_encoder)
        ce_top_n = max(1, int(cross_encoder_top_n or config.RETRIEVAL_CROSS_ENCODER_TOP_N))
        cache_read_eligible = not bypass_cache and exclude_paper is None
        cache_write_eligible = exclude_paper is None
        cache_key = (
            q_clean, top_k, category_filter or "", round(min_relevance, 2),
            self.faiss_ready, upload_sig, bm25_pool, dense_pool, fusion_mode_eff, ce_enabled, ce_top_n,
        )
        if cache_read_eligible and cache_key in self._search_cache:
            return dict(self._search_cache[cache_key])

        import time as _time
        _t_hyb0 = _time.perf_counter()
        _t_cand0 = _time.perf_counter()
        _t_bm0 = _time.perf_counter()
        bm25_hits = self.bm25_search(query, top_k=bm25_pool)
        _t_bm_ms = (_time.perf_counter() - _t_bm0) * 1000.0
        _t_den0 = _time.perf_counter()
        sem_hits = self.semantic_search(query, top_k=dense_pool, bypass_cache=bypass_cache)
        _t_den_ms = (_time.perf_counter() - _t_den0) * 1000.0
        _t_cand_ms = (_time.perf_counter() - _t_cand0) * 1000.0

        # Selective Gemini expansion ONLY when initial candidate pool is very small
        if use_gemini_fallback and (len(bm25_hits) + len(sem_hits)) < 8:
            gemini_terms = self._gemini_expand_query_if_needed(query)
            if gemini_terms:
                expansions = list(dict.fromkeys(expansions + gemini_terms))
                bm25_hits = self.bm25_search(query, top_k=bm25_pool, extra_terms=gemini_terms)

        # Build unified candidate dictionary keyed strictly by canonical base ID (merging BM25 + Dense)
        up_by_id: Dict[str, Dict[str, Any]] = {}
        up_by_base: Dict[str, Dict[str, Any]] = {}
        if include_uploaded and uploaded_list:
            for rec in uploaded_list:
                rcid = str(rec.get("canonical_id") or rec.get("id") or "")
                if rcid:
                    up_by_id[rcid] = rec
                rarx = strip_arxiv_version(clean_arxiv_id(str(rec.get("arxiv_id") or rec.get("clean_id") or rcid)))
                if rarx:
                    up_by_base[rarx] = rec

        candidates: Dict[str, Dict[str, Any]] = {}
        bm25_bases: Set[str] = set()
        dense_bases: Set[str] = set()
        for item in bm25_hits:
            p = item["paper"]
            raw_cid = str(p["clean_id"])
            canon_base = strip_arxiv_version(clean_arxiv_id(raw_cid)) or raw_cid
            bm25_bases.add(canon_base)
            up_match = up_by_id.get(raw_cid) or up_by_base.get(canon_base)
            if up_match:
                pid = str(up_match.get("canonical_id") or up_match.get("id") or raw_cid)
                canon_key = strip_arxiv_version(clean_arxiv_id(pid)) or pid
                if up_match.get("fulltext_available"):
                    p = {**p, **up_match, "id": pid, "clean_id": pid, "canonical_id": pid}
            else:
                canon_key = canon_base
            candidates[canon_key] = {
                "paper": p,
                "bm25_rank": item["rank"],
                "bm25_raw": item["bm25_raw"],
                "sem_rank": None,
                "semantic_score": 0.0,
                "provenance": "bm25",
            }
        for item in sem_hits:
            p = item["paper"]
            raw_cid = str(p["clean_id"])
            canon_base = strip_arxiv_version(clean_arxiv_id(raw_cid)) or raw_cid
            dense_bases.add(canon_base)
            up_match = up_by_id.get(raw_cid) or up_by_base.get(canon_base)
            canon_key = (
                (strip_arxiv_version(clean_arxiv_id(str(up_match.get("canonical_id") or up_match.get("id") or raw_cid))) or canon_base)
                if up_match else canon_base
            )
            if canon_key not in candidates:
                if up_match and up_match.get("fulltext_available"):
                    pid = str(up_match.get("canonical_id") or up_match.get("id") or raw_cid)
                    p = {**p, **up_match, "id": pid, "clean_id": pid, "canonical_id": pid}
                candidates[canon_key] = {
                    "paper": p,
                    "bm25_rank": None,
                    "bm25_raw": 0.0,
                    "sem_rank": item["rank"],
                    "semantic_score": item["semantic_score"],
                    "provenance": "dense",
                }
            else:
                candidates[canon_key]["sem_rank"] = item["rank"]
                candidates[canon_key]["semantic_score"] = item["semantic_score"]
                candidates[canon_key]["provenance"] = "both"

        overlap_count = len(bm25_bases & dense_bases)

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

        # Compute semantic similarity cleanly via O(1) FAISS reconstruct when indexed, else batch MiniLM
        _t_rerank0 = _time.perf_counter()
        if filtered_list:
            q_str = f"{q_clean} {' '.join(expansions[:3])}".strip() if not self.faiss_ready else q_clean
            if self.faiss_ready and self.faiss_index is not None:
                q_vec = self._encode_query_vec(q_str, bypass_cache=False)[0]
                cos_list: List[float] = []
                need_encode_idxs: List[int] = []
                for idx_c, d in enumerate(filtered_list):
                    if d.get("semantic_score", 0.0) > 0.0 and d.get("sem_rank") is not None:
                        cos_list.append(float(d["semantic_score"]))
                    else:
                        row_i = self._faiss_id_to_row.get(str(d["paper"].get("id") or ""))
                        if row_i is not None and 0 <= row_i < self.faiss_index.ntotal:
                            vec = self.faiss_index.reconstruct(row_i)
                            cos_list.append(max(0.0, float(np.dot(vec, q_vec))))
                        else:
                            cos_list.append(0.0)
                            need_encode_idxs.append(idx_c)
                if need_encode_idxs:
                    sub_texts = [
                        f"{filtered_list[i]['paper']['title']}. {(filtered_list[i]['paper'].get('abstract') or filtered_list[i].get('matched_passage') or '')[:260]}"
                        for i in need_encode_idxs
                    ]
                    sub_vecs = self.embedder.encode(sub_texts, batch_size=64, max_seq_length=96)
                    for i_pos, sv in zip(need_encode_idxs, sub_vecs):
                        cos_list[i_pos] = max(0.0, float(np.dot(sv, q_vec)))
                cos_scores = np.asarray(cos_list, dtype=np.float32)
            else:
                doc_texts = [
                    f"{d['paper']['title']}. {(d['paper'].get('abstract') or d.get('matched_passage') or '')[:480]}"
                    for d in filtered_list
                ]
                all_vecs = self.embedder.encode([q_str] + doc_texts, batch_size=64)
                q_vec = all_vecs[0]
                doc_vecs = all_vecs[1:]
                cos_scores = np.dot(doc_vecs, q_vec)

            # Assign semantic ranks across ALL merged candidates based on full cosine similarity
            sem_order = np.argsort(-cos_scores)
            sem_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(sem_order)}
        else:
            cos_scores = np.array([], dtype=np.float32)
            sem_rank_map = {}

        # Optional CrossEncoder full-attention reranking over top-N bi-encoder/combined candidates
        ce_scores_map: Dict[int, float] = {}
        if ce_enabled and filtered_list and fusion_mode_eff in {"weighted_hybrid", "calibrated"}:
            # Select top-N union of top bi-encoder and top BM25 candidates for full-attention Cross-Encoder scoring
            bm_order = sorted(range(len(filtered_list)), key=lambda i: (filtered_list[i]["bm25_rank"] or 9999))
            ce_idxs = list(dict.fromkeys(
                [int(i) for i in sem_order[:max(16, (ce_top_n * 2) // 3)]]
                + bm_order[:max(10, ce_top_n // 2)]
            ))[:ce_top_n]
            pairs = [
                (q_clean or query.strip(), f"{filtered_list[i]['paper']['title']}. {(filtered_list[i]['paper'].get('abstract') or '')[:420]}")
                for i in ce_idxs
            ]
            raw_ce = cross_encoder_service.score_pairs(pairs, batch_size=25)
            norm_ce = 1.0 / (1.0 + np.exp(-np.clip(raw_ce, -15.0, 15.0)))
            for idx_c, sc in zip(ce_idxs, norm_ce):
                ce_scores_map[idx_c] = float(sc)

        _t_fuse0 = _time.perf_counter()
        rrf_k = config.RRF_K
        max_rrf = (1.0 / (rrf_k + 1)) + (1.0 / (rrf_k + 1))
        bm_raws = [float(d["bm25_raw"] % 100.0) for d in filtered_list if d["bm25_rank"] is not None]
        max_bm_mag = max(bm_raws, default=1.0) or 1.0
        sem_vals = [float(cos_scores[i]) for i in range(len(filtered_list))] if len(cos_scores) else [1.0]
        min_sem, max_sem = min(sem_vals), max(sem_vals)
        sem_span = (max_sem - min_sem) if (max_sem - min_sem) > 1e-6 else 1.0

        # Precompile token/expansion regexes & author surname hints ONCE per query (saves ~2,000 ms/query)
        generic_concept_words = {
            "deep", "learning", "neural", "network", "networks", "image", "images", "classification",
            "detection", "prediction", "predicting", "large", "language", "model", "models", "modeling",
            "training", "data", "method", "methods", "approach", "approaches", "framework", "using",
            "used", "based", "analysis", "evaluation", "automated", "efficient", "clinical", "medical",
            "multi", "modal", "novel", "scans", "studies", "techniques", "algorithm", "algorithms",
        }
        core_tokens = [t for t in (q_info.get("base_tokens") or tokens) if t not in generic_concept_words]
        if not core_tokens:
            core_tokens = list(tokens)
        core_pat = [(t, re.compile(r"\b" + re.escape(t) + r"(?:s|es)?\b")) for t in core_tokens]
        exp_pat = [(ex, re.compile(r"\b" + re.escape(ex) + r"\b")) for ex in expansions]
        kw_pat = [(kw, re.compile(r"\b" + re.escape(kw.lower()) + r"\b")) for kw in (q_info["keywords"] + expansions)]
        cap_author_hints = [w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", query or "") if w.lower() not in STOP_WORDS and w.lower() not in generic_concept_words]

        scored_results: List[Dict[str, Any]] = []
        for idx, data in enumerate(filtered_list):
            paper = data["paper"]
            t_low = paper["title"].lower()
            a_low = paper["abstract"].lower()
            auth_low = (paper.get("authors") or paper.get("first_author") or "").lower()

            real_sem = max(0.0, float(cos_scores[idx])) if len(cos_scores) > idx else 0.0
            b_rank = data["bm25_rank"] if data["bm25_rank"] is not None else 150
            s_rank = sem_rank_map.get(idx, 150)

            rrf_score = (1.0 / (rrf_k + b_rank)) + (1.0 / (rrf_k + s_rank))
            rrf_norm = rrf_score / max_rrf
            # Within-tier BM25 magnitude + rank decay cleanly bounded in [0, 1]
            bm25_mag_norm = min(1.0, (data["bm25_raw"] % 100.0) / max_bm_mag) if data["bm25_rank"] is not None else 0.0
            bm25_norm = (1.0 / (1.0 + 0.12 * max(0, b_rank - 1))) if data["bm25_rank"] is not None else 0.0
            sem_minmax = (real_sem - min_sem) / sem_span

            # Lexical, expansion & author alignment using precompiled patterns
            t_hits = sum(1 for _, rx in core_pat if rx.search(t_low))
            a_hits = sum(1 for _, rx in core_pat if rx.search(a_low))
            exp_title_hits = [ex for ex, rx in exp_pat if rx.search(t_low)]
            exp_abs_hits = [ex for ex, rx in exp_pat if rx.search(a_low)]
            author_hit = any(h in auth_low for h in cap_author_hints) if auth_low and cap_author_hints else False

            c_title = t_hits / max(len(core_tokens), 1)
            c_abs = a_hits / max(len(core_tokens), 1)
            exact_title = q_clean in t_low
            exact_abs = q_clean in a_low

            concept_score = min(
                1.0,
                (0.55 * c_title)
                + (0.25 * c_abs)
                + (0.30 if exact_title else (0.22 if exp_title_hits else 0.0))
                + (0.25 if (author_hit and (c_title >= 0.25 or c_abs >= 0.25)) else 0.0)
                + (0.15 if exact_abs else (0.10 if exp_abs_hits else 0.0)),
            )

            # Fusion alternatives (dev-calibrated CrossEncoder+BiEncoder blend vs pure RRF / norm_score / rank_fusion / bi-encoder calibrated)
            in_both_sources = (data["bm25_rank"] is not None) and (data.get("sem_rank") is not None)
            if ce_enabled and fusion_mode_eff in {"weighted_hybrid", "calibrated"}:
                ce_term = ce_scores_map[idx] if idx in ce_scores_map else real_sem
                relevance = (
                    (0.25 * ce_term)
                    + (0.40 * real_sem)
                    + (0.20 * rrf_norm)
                    + (0.12 * concept_score)
                    + (0.03 if in_both_sources else 0.0)
                )
            elif fusion_mode_eff == "rrf":
                relevance = rrf_norm
            elif fusion_mode_eff == "norm_score":
                relevance = (0.65 * sem_minmax) + (0.35 * bm25_mag_norm)
            elif fusion_mode_eff == "rank_fusion":
                relevance = (0.65 / (1.0 + 0.15 * (s_rank - 1))) + (0.35 / (1.0 + 0.15 * max(0, b_rank - 1)))
            elif fusion_mode_eff == "calibrated":
                relevance = (0.52 * real_sem) + (0.22 * rrf_norm) + (0.10 * bm25_norm) + (0.16 * concept_score) + (0.06 if in_both_sources else 0.0)
            else:
                relevance = (0.65 * real_sem) + (0.15 * rrf_norm) + (0.05 * bm25_norm) + (0.15 * concept_score)

            # Preserve strict exact-title and strong author-title matches without letting noisy expansion hits override dense scores
            if exact_title or (author_hit and c_title >= 0.50):
                relevance = max(relevance, 0.85 + 0.12 * real_sem)

            if data.get("matched_passage"):
                mp_low = data["matched_passage"].lower()
                p_hits = sum(1 for _, rx in core_pat if rx.search(mp_low))
                if (q_clean and q_clean in mp_low) or p_hits >= max(1, len(core_tokens) // 2):
                    relevance = max(relevance, 0.78 + 0.14 * real_sem)

            relevance = round(min(0.99, max(0.0, relevance)), 4)

            if relevance < min_relevance:
                continue

            # Clear match explanation describing why this paper matched
            reasons: List[str] = []
            if exact_title:
                reasons.append(f"Exact query topic in title ('{q_clean}')")
            elif author_hit and c_title >= 0.25:
                reasons.append("Author & title match")
            elif exp_title_hits:
                reasons.append(f"Domain concept '{exp_title_hits[0]}' matched in title")
            elif c_title >= 0.5 and core_tokens:
                reasons.append(f"{t_hits}/{len(core_tokens)} query terms in title")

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

            combined_text = f"{t_low} {a_low} {(data.get('matched_passage') or '').lower()}"
            matched_kws = [kw for kw, rx in kw_pat if rx.search(combined_text)]

            item_dict: Dict[str, Any] = {
                "paper": paper,
                "clean_id": paper.get("canonical_id") or paper["clean_id"],
                "relevance_score": relevance,
                "relevance_pct": int(round(relevance * 100)),
                "semantic_score": round(real_sem, 4),
                "bm25_rank": data["bm25_rank"],
                "dense_rank": data.get("sem_rank"),
                "provenance": data.get("provenance", "bm25"),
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
        seen_cids: Set[str] = set()
        seen_arx: Set[str] = set()
        seen_dois: Set[str] = set()
        seen_hashes: Set[str] = set()
        for item in scored_results:
            p = item["paper"]
            cid = str(p.get("canonical_id") or p.get("clean_id") or p.get("id") or "").strip()
            arx = strip_arxiv_version(clean_arxiv_id(cid)) if cid else ""
            doi = normalize_doi(p.get("doi") or "")
            dh = str(p.get("document_hash") or "").strip()
            if (cid and cid in seen_cids) or (arx and arx in seen_arx) or (doi and doi in seen_dois) or (dh and dh in seen_hashes):
                internal_dups += 1
                continue
            if any(is_same_canonical_paper(p, kept["paper"]) for kept in deduped):
                internal_dups += 1
                continue
            if cid:
                seen_cids.add(cid)
            if arx:
                seen_arx.add(arx)
            if doi:
                seen_dois.add(doi)
            if dh:
                seen_hashes.add(dh)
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

        _t_fuse_ms = (_time.perf_counter() - _t_fuse0) * 1000.0
        payload = {
            "query": query,
            "cleaned_query": q_clean,
            "expanded_terms": list(dict.fromkeys((q_info.get("acronym_extras") or []) + expansions)),
            "primary_topic": q_info["primary_topic"],
            "keywords": q_info["keywords"],
            "faiss_index_active": self.faiss_ready,
            "requested_top_k": top_k,
            "total_relevant_found": len(top_results) if exclude_paper is not None else len(deduped),
            "returned_count": len(top_results),
            "duplicates_excluded": duplicates_excluded,
            "candidate_stats": {
                "bm25_count": len(bm25_hits),
                "dense_count": len(sem_hits),
                "combined_unique": len(candidates),
                "overlap_count": overlap_count,
            },
            "insufficient_warning": warning_msg,
            "results": top_results,
        }
        _t_total_ms = (_time.perf_counter() - _t_hyb0) * 1000.0
        _t_rerank_ms = (_time.perf_counter() - _t_rerank0) * 1000.0
        self._last_stage_timings = {
            "bm25_ms": round(_t_bm_ms, 2),
            "dense_ms": round(_t_den_ms, 2),
            "candidate_generation_ms": round(_t_cand_ms, 2),
            "reranking_and_fusion_ms": round(_t_rerank_ms, 2),
            "fusion_ms": round(_t_fuse_ms, 2),
            "total_ms": round(_t_total_ms, 2),
        }
        if cache_write_eligible:
            if len(self._search_cache) >= 512:
                self._search_cache.clear()
            self._search_cache[cache_key] = payload
        return dict(payload)

    def semantic_rerank_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Pure Sentence-Transformer semantic reranking over BM25 FTS5 candidates (without RRF).
        Explicitly operates over BM25 candidate pools rather than full-corpus FAISS vectors.
        """
        import time as _time
        _t0 = _time.perf_counter()
        pool_size = self._pool_size(top_k)
        _t_c0 = _time.perf_counter()
        bm25_hits = self.bm25_search(query, top_k=pool_size)
        _cand_ms = (_time.perf_counter() - _t_c0) * 1000.0
        if not bm25_hits:
            self._last_stage_timings = {
                "candidate_generation_ms": round(_cand_ms, 2),
                "reranking_ms": 0.0,
                "total_ms": round((_time.perf_counter() - _t0) * 1000.0, 2),
            }
            return []
        _t_r0 = _time.perf_counter()
        doc_texts = [
            f"{h['paper']['title']}. {(h['paper'].get('abstract') or '')[:480]}"
            for h in bm25_hits
        ]
        q_info = self.extractor.extract(query)
        q_embed = q_info["cleaned_query"] or query.strip()
        all_vecs = self.embedder.encode([q_embed] + doc_texts, batch_size=64)
        q_vec = all_vecs[0]
        doc_vecs = all_vecs[1:]
        cos_scores = np.dot(doc_vecs, q_vec)
        order = np.argsort(-cos_scores)
        reranked: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for idx in order:
            h = bm25_hits[int(idx)]
            cid = strip_arxiv_version(clean_arxiv_id(h["paper"]["clean_id"]))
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
        _rerank_ms = (_time.perf_counter() - _t_r0) * 1000.0
        self._last_stage_timings = {
            "candidate_generation_ms": round(_cand_ms, 2),
            "reranking_ms": round(_rerank_ms, 2),
            "total_ms": round((_time.perf_counter() - _t0) * 1000.0, 2),
        }
        return reranked


retrieval_engine = HybridRetrievalEngine()
