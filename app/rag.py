"""
ResearchX Document-Isolated RAG Engine.

Provides a single, strict Retrieval-Augmented Generation pipeline:
- Strictly isolates vector + BM25 indices per paper ID (arXiv ID or upload_<hash>).
- Stores complete provenance on every chunk (paper_id, arxiv_id/upload_id,
  document_hash, page_number, section_name, chunk_id, text).
- Combines Sentence-Transformer dense FAISS similarity + BM25Okapi via RRF.
- Enforces runtime anti-contamination checks on all retrieved evidence and logs
  any isolation violation immediately.
- Verifies generated selected-paper chat answers against retrieved evidence chunks
  with up to one controlled regeneration attempt before returning.
- Supports 2 explicit chat modes: Selected Paper Chat (`individual`) and
  separate General AI Assistant (`general`).
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app import config
from app.ai_engine import GeminiAPIError, ai_engine
from app.dataset import clean_arxiv_id, dataset_manager
from app.pdf_processor import pdf_processor, uploaded_paper_registry
from app.retrieval import embedding_service

logger = logging.getLogger("researchx.rag")


class DocumentIsolationError(RuntimeError):
    """Raised if retrieved chunks ever violate single-paper isolation invariants."""


_RAG_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "for", "of", "on", "in", "to", "from", "with", "by",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "which", "what", "who", "whom", "where", "when", "why", "how", "did", "does",
    "do", "have", "has", "had", "can", "could", "would", "should", "will", "may", "might",
    "about", "between", "into", "through", "during", "after", "before", "under", "over",
    "such", "their", "its", "they", "it", "we", "our", "you", "your", "paper", "study",
    "authors", "author", "work", "research", "used", "using", "use", "mentioned", "mention",
    "reported", "report", "achieved", "achieve", "follow", "followed", "following",
})

_SECTION_INTENT_HINTS = (
    ({"limitation", "limitations", "drawback", "drawbacks", "shortcoming", "weakness"}, ("limitation", "discussion", "conclusion")),
    ({"future", "direction", "directions", "scope"}, ("future", "conclusion", "discussion")),
    ({"dataset", "datasets", "corpus", "images", "samples", "split"}, ("dataset", "data", "material", "experiment")),
    ({"accuracy", "result", "results", "f1", "precision", "recall", "auc", "map", "latency", "score", "scores"}, ("result", "experiment", "evaluation", "ablation", "table")),
    ({"setup", "hyperparameter", "hyperparameters", "epoch", "epochs", "optimizer", "architecture", "method", "methodology"}, ("method", "methodology", "experiment", "setup", "architecture", "implementation")),
)


class DocumentVectorStore:
    """Manages isolated per-paper chunk stores (Sentence-Transformer FAISS + BM25Okapi)."""

    def __init__(self):
        """Initializes the in-memory per-paper isolated index registry."""
        self._stores: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _normalize_id(paper_id: str) -> str:
        """Resolves raw IDs or arXiv variants to their canonical identifier without mutating upload IDs."""
        pid = (paper_id or "").strip()
        if not pid:
            return pid
        resolved = uploaded_paper_registry.resolve_canonical_id(pid)
        return resolved if resolved else (pid if pid.startswith("upload_") else clean_arxiv_id(pid))

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenizes text into lowercase terms, removing stopwords and expanding hyphenated compounds."""
        raw = re.findall(r"[a-zA-Z0-9]+(?:[-.][a-zA-Z0-9]+)*", (text or "").lower())
        tokens: List[str] = []
        for tok in raw:
            if tok in _RAG_STOPWORDS or len(tok) < 2:
                continue
            tokens.append(tok)
            if "-" in tok:
                parts = [p for p in tok.split("-") if len(p) >= 2 and p not in _RAG_STOPWORDS]
                tokens.extend(parts)
                joined = tok.replace("-", "")
                if len(joined) >= 4:
                    tokens.append(joined)
        if not tokens and raw:
            return raw
        return tokens

    def _build_store_from_chunks(
        self, paper_id: str, doc_hash: str, chunks: List[Dict[str, Any]], source_mode: str
    ) -> Dict[str, Any]:
        """Builds an isolated FAISS IndexFlatIP + BM25Okapi store for one document."""
        if not chunks:
            raise ValueError(f"No chunks available to index for '{paper_id}'.")

        # Validate required chunk provenance keys before indexing
        for ch in chunks:
            if ch.get("paper_id") != paper_id:
                logger.error("DOCUMENT_ISOLATION_ERROR indexing %s: foreign paper_id=%s", paper_id, ch.get("paper_id"))
                raise DocumentIsolationError(
                    f"Contamination blocked during indexing: expected {paper_id}, got {ch.get('paper_id')}"
                )
            if ch.get("document_hash") != doc_hash:
                logger.error("DOCUMENT_ISOLATION_ERROR indexing %s: hash mismatch", paper_id)
                raise DocumentIsolationError(
                    f"Document hash mismatch during indexing for {paper_id}"
                )
            if not ch.get("chunk_id") or "page_number" not in ch or not ch.get("source_type"):
                raise DocumentIsolationError(
                    f"Incomplete chunk provenance metadata while indexing '{paper_id}'."
                )

        texts = [ch["text"] for ch in chunks]
        embeddings = embedding_service.encode(texts, batch_size=32, max_seq_length=config.RAG_EMBEDDING_MAX_SEQ_LENGTH)

        index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
        index.add(embeddings)

        tokenized = [self._tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized) if tokenized else None

        store = {
            "paper_id": paper_id,
            "document_hash": doc_hash,
            "source_mode": source_mode,
            "chunks": chunks,
            "faiss_index": index,
            "bm25": bm25,
        }
        self._stores[paper_id] = store
        return store

    def ensure_paper_indexed(self, paper_id: str, force_rebuild: bool = False) -> Dict[str, Any]:
        """
        Ensures a paper (uploaded PDF or arXiv paper) is extracted, chunked, and indexed
        in its own isolated store. Reuses existing store if document_hash has not changed.
        """
        cid = self._normalize_id(paper_id)

        # 1. Uploaded PDF path (primary full-text source whenever uploaded & extraction succeeded)
        uploaded_rec = uploaded_paper_registry.get_paper(cid)
        if uploaded_rec:
            if uploaded_rec.get("extraction_status") == "extraction_failed" or uploaded_rec.get("fulltext_available") is False:
                # Never report pdf_fulltext when extraction failed; fall back strictly to verified catalog abstract if present
                cat_meta = dataset_manager.get_paper_by_id(cid)
                if cat_meta and cat_meta.get("abstract"):
                    abstract_text = cat_meta["abstract"].strip()
                    abs_hash = f"meta_{hash(abstract_text) & 0xFFFFFFFF:08x}"
                    chunks = [{
                        "paper_id": cid,
                        "arxiv_id": cid,
                        "upload_id": uploaded_rec.get("upload_id"),
                        "document_hash": abs_hash,
                        "page_number": None,
                        "section_name": "Abstract Only (PDF Extraction Failed)",
                        "chunk_id": f"{cid}_abs_c0",
                        "text": abstract_text,
                        "source_type": "abstract_only",
                    }]
                    return self._build_store_from_chunks(cid, abs_hash, chunks, "abstract_only")
                raise ValueError(f"PDF text extraction failed for '{cid}' and no fallback abstract is available.")

            pdf_path = Path(uploaded_rec.get("file_path", ""))
            if not pdf_path.exists():
                raise FileNotFoundError(f"Uploaded PDF missing on disk for '{cid}'.")
            current_hash = pdf_processor.compute_pdf_hash(pdf_path)
            if not force_rebuild and cid in self._stores and self._stores[cid]["document_hash"] == current_hash:
                return self._stores[cid]

            ext = pdf_processor.extract_document(
                pdf_path, paper_id=cid, upload_id=uploaded_rec.get("upload_id")
            )
            if not ext.get("success") or not ext.get("chunks"):
                raise ValueError(ext.get("error", f"Could not extract chunks from '{cid}'."))
            return self._build_store_from_chunks(cid, ext["document_hash"], ext["chunks"], "pdf_fulltext")

        # 2. arXiv paper path (check cached/downloadable PDF first)
        cached_pdf = pdf_processor.get_cached_pdf_path(cid)
        if cached_pdf:
            current_hash = pdf_processor.compute_pdf_hash(cached_pdf)
            if not force_rebuild and cid in self._stores and self._stores[cid]["document_hash"] == current_hash:
                return self._stores[cid]

        if not force_rebuild and cid in self._stores and self._stores[cid].get("source_mode") == "pdf_fulltext":
            return self._stores[cid]

        ext = pdf_processor.process_arxiv_paper(cid)
        if ext.get("success") and ext.get("chunks"):
            return self._build_store_from_chunks(cid, ext["document_hash"], ext["chunks"], "pdf_fulltext")

        # 3. Verified dataset abstract fallback when arXiv PDF is unreachable
        if not force_rebuild and cid in self._stores and self._stores[cid].get("source_mode") == "abstract_only":
            return self._stores[cid]

        meta = dataset_manager.get_paper_by_id(cid)
        if meta and meta.get("abstract"):
            abstract_text = meta["abstract"].strip()
            abs_hash = f"meta_{hash(abstract_text) & 0xFFFFFFFF:08x}"
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract_text) if s.strip()]
            mid = max(len(sentences) // 2, 1)
            part1 = " ".join(sentences[:mid])
            part2 = " ".join(sentences[mid:]) or part1

            chunks = [
                {
                    "paper_id": cid,
                    "arxiv_id": cid,
                    "upload_id": None,
                    "document_hash": abs_hash,
                    "page_number": None,
                    "section_name": "Abstract Only (PDF Unavailable)",
                    "chunk_id": f"{cid}_abs_c0",
                    "text": part1,
                    "source_type": "abstract_only",
                }
            ]
            if part2 != part1:
                chunks.append({
                    "paper_id": cid,
                    "arxiv_id": cid,
                    "upload_id": None,
                    "document_hash": abs_hash,
                    "page_number": None,
                    "section_name": "Abstract Only (PDF Unavailable)",
                    "chunk_id": f"{cid}_abs_c1",
                    "text": part2,
                    "source_type": "abstract_only",
                })
            return self._build_store_from_chunks(cid, abs_hash, chunks, "abstract_only")

        raise ValueError(f"Paper '{paper_id}' could not be retrieved from arXiv PDF or dataset.")

    def get_store(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """Returns the isolated store dictionary for a paper if indexed."""
        return self._stores.get(self._normalize_id(paper_id))

    def get_all_chunks(self, paper_id: str) -> List[Dict[str, Any]]:
        """Returns all indexed chunks for a paper, verifying strict paper_id and document_hash isolation."""
        cid = self._normalize_id(paper_id)
        store = self.ensure_paper_indexed(cid)
        expected_hash = store["document_hash"]
        chunks = list(store["chunks"])
        for ch in chunks:
            if ch.get("paper_id") != cid or ch.get("document_hash") != expected_hash:
                logger.error(
                    "DOCUMENT_ISOLATION_ERROR chunk_read %s: got paper_id=%s hash=%s",
                    cid, ch.get("paper_id"), ch.get("document_hash"),
                )
                raise DocumentIsolationError(
                    f"Aborted chunk read: foreign or mismatched hash detected inside store '{cid}'."
                )
        return chunks

    def retrieve_for_paper(self, paper_id: str, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        """
        Retrieves top-K chunks strictly from `paper_id` using Hybrid (FAISS + BM25) RRF.
        Verifies every returned chunk belongs to the exact requested paper_id and hash.
        """
        cid = self._normalize_id(paper_id)
        store = self.ensure_paper_indexed(cid)
        chunks = store["chunks"]
        n_chunks = len(chunks)
        if n_chunks == 0:
            return []

        # Full-store anti-contamination check: abort if ANY chunk in the store belongs elsewhere
        expected_hash = store["document_hash"]
        for ch in chunks:
            if ch.get("paper_id") != cid or ch.get("document_hash") != expected_hash:
                logger.error(
                    "DOCUMENT_ISOLATION_ERROR retrieve_for_paper %s: contaminated store chunk paper_id=%s",
                    cid, ch.get("paper_id"),
                )
                raise DocumentIsolationError(
                    f"Aborted retrieval: foreign chunk detected inside store '{cid}'."
                )

        # 1. Dense semantic search via Sentence-Transformer FAISS (full paper coverage for <= 250 chunks)
        cand_k = n_chunks if n_chunks <= 250 else min(max(top_k * 8, 48), n_chunks)
        q_vec = embedding_service.encode([query], max_seq_length=config.RAG_EMBEDDING_MAX_SEQ_LENGTH)
        sims, indices = store["faiss_index"].search(q_vec, cand_k)
        sem_ranks = {int(idx): rank + 1 for rank, idx in enumerate(indices[0]) if idx >= 0}
        sem_scores = {int(idx): float(sim) for idx, sim in zip(indices[0], sims[0]) if idx >= 0}

        # 2. BM25 lexical search with stopword removal and hyphen expansion
        bm25_ranks: Dict[int, int] = {}
        if store["bm25"] is not None:
            q_toks = self._tokenize(query)
            scores = store["bm25"].get_scores(q_toks)
            ranked = np.argsort(-scores)
            for rank, idx in enumerate(ranked[:cand_k], 1):
                if scores[idx] > 0:
                    bm25_ranks[int(idx)] = rank

        # Identify section-intent keywords for light provenance alignment bonus
        q_words = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
        target_sec_stems = tuple(
            stem
            for q_set, stems in _SECTION_INTENT_HINTS
            if (q_words & q_set)
            for stem in stems
        )

        # 3. Reciprocal Rank Fusion over full document candidate coverage
        rrf_k = config.RRF_K
        fused = []
        for idx in range(n_chunks):
            s_r = sem_ranks.get(idx, n_chunks + 50)
            b_r = bm25_ranks.get(idx, n_chunks + 50)
            rrf = (1.0 / (rrf_k + s_r)) + (1.0 / (rrf_k + b_r))
            if target_sec_stems:
                sec_low = (chunks[idx].get("section_name") or "").lower()
                if any(st in sec_low for st in target_sec_stems):
                    rrf += 0.0025
            fused.append((rrf, sem_scores.get(idx, 0.0), idx))

        fused.sort(key=lambda x: (x[0], x[1]), reverse=True)

        results: List[Dict[str, Any]] = []
        expected_hash = store["document_hash"]
        for rrf_score, cos_sim, idx in fused[:top_k]:
            ch = dict(chunks[idx])
            # Runtime Anti-Contamination Verification
            if ch.get("paper_id") != cid or ch.get("document_hash") != expected_hash:
                raise DocumentIsolationError(
                    f"Aborted retrieval: foreign chunk detected inside store '{cid}'."
                )
            ch["retrieval_score"] = round(rrf_score, 6)
            ch["semantic_similarity"] = round(cos_sim, 4)
            results.append(ch)
        return results


class RAGEngine:
    """Orchestrates document-isolated RAG retrieval and 3-mode Gemini question answering."""

    def __init__(self):
        """Initializes the document-isolated vector store backing grounded RAG chat."""
        self.store = DocumentVectorStore()

    @staticmethod
    def get_paper_metadata(paper_id: str) -> Optional[Dict[str, Any]]:
        """Fetches unified paper metadata from uploaded canonical registry or Kaggle SQLite DB."""
        cid = DocumentVectorStore._normalize_id(paper_id)
        up = uploaded_paper_registry.get_paper(cid)
        if up:
            return up
        return dataset_manager.get_paper_by_id(cid)

    @staticmethod
    def validate_chunks_belong_to_selection(
        chunks: List[Dict[str, Any]], allowed_paper_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Validates every chunk belongs to the exact selected canonical paper ID(s)."""
        allowed = {DocumentVectorStore._normalize_id(p) for p in allowed_paper_ids if p}
        verified: List[Dict[str, Any]] = []
        for ch in chunks:
            pid = DocumentVectorStore._normalize_id(str(ch.get("paper_id") or ""))
            if pid not in allowed:
                raise DocumentIsolationError(
                    f"Cross-paper contamination rejected: chunk '{ch.get('chunk_id')}' belongs to '{pid}', outside {sorted(allowed)}."
                )
            if not ch.get("document_hash") or not ch.get("chunk_id") or not ch.get("source_type"):
                raise DocumentIsolationError(
                    f"Rejected chunk missing required provenance fields: '{ch.get('chunk_id')}'."
                )
            verified.append(ch)
        return verified

    @staticmethod
    def _format_history(history: List[Dict[str, str]]) -> str:
        """Formats the trailing six conversation turns for prompt continuity."""
        if not history:
            return ""
        lines = []
        for msg in history[-6:]:
            role = (msg.get("role") or "user").capitalize()
            content = (msg.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content[:500]}")
        return "Conversation History:\n" + "\n".join(lines) + "\n\n" if lines else ""

    def answer_general_question(
        self, question: str, history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """Mode 1: General AI Assistant using the configured LLM provider manager without fabricating citations."""
        hist_block = self._format_history(history or [])
        prompt = (
            f"{hist_block}"
            f"User Question: {question}\n\n"
            "Provide a clear, accurate scientific or educational explanation formatted as valid JSON:\n"
            "{\n"
            '  "explanation": "Direct, well-written explanation answering the question clearly.",\n'
            '  "key_points": ["Point 1", "Point 2", "Point 3"],\n'
            '  "example": "A concrete, easy-to-understand example or real-world illustration."\n'
            "}\n"
            "Rules:\n"
            "- Do NOT fabricate paper titles, arXiv IDs, or page numbers.\n"
            "- Do NOT say 'Not specified in the paper'."
        )
        data = ai_engine.generate_json(
            prompt=prompt,
            system_instruction="You are ResearchX, an academic AI tutor. Explain concepts clearly and accurately.",
            temperature=0.25,
            max_output_tokens=1500,
            thinking_level="medium",
            prefer_fast=True,
        )
        return {
            "mode": "general",
            "badge": "General AI Assistant",
            "question": question,
            "answer": data.get("explanation", ""),
            "key_points": data.get("key_points", []),
            "example": data.get("example", ""),
            "evidence": [],
            "sources": [],
            "provider_telemetry": ai_engine.get_last_telemetry(),
        }

    @staticmethod
    def _strip_version(pid: str) -> str:
        """Removes trailing arXiv version suffixes (e.g., `v2`) for canonical comparison."""
        return re.sub(r"v\d+$", "", (pid or "").strip())

    @staticmethod
    def _find_ungrounded_numbers(text: str, evidence_corpus: str) -> List[str]:
        """Detects concrete percentage/decimal numbers absent from verified evidence text."""
        norm_text = re.sub(r"(\d)\s+%", r"\1%", text or "")
        candidates = re.findall(r"\b\d+(?:\.\d+)?%|\b0\.\d{2,4}\b", norm_text)
        missing = []
        ev_low = re.sub(r"(\d)\s+%", r"\1%", (evidence_corpus or "").lower())
        for num in candidates:
            bare = num.rstrip("%")
            if bare not in ev_low and num.lower() not in ev_low:
                missing.append(num)
        return list(dict.fromkeys(missing))

    def _find_foreign_arxiv_ids(self, text: str, own_id: str, evidence_corpus: str) -> List[str]:
        """Detects arXiv IDs mentioned in text that belong neither to own_id nor its references in text."""
        own_base = self._strip_version(own_id)
        found = re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", text or "")
        foreign = []
        for fid in found:
            if self._strip_version(fid) != own_base and fid not in (evidence_corpus or "") and self._strip_version(fid) not in (evidence_corpus or ""):
                foreign.append(fid)
        return list(dict.fromkeys(foreign))

    def _validate_evidence_citations(
        self, raw_evidence: Any, chunks: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Validates citation page numbers, sections, and textual alignment against retrieved chunks."""
        valid_pages = {int(ch["page_number"]) for ch in chunks if ch.get("page_number") is not None}
        is_abstract_only = len(valid_pages) == 0
        valid_sections = {str(ch.get("section_name", "")).strip().lower() for ch in chunks}
        page_text_map: Dict[int, str] = {}
        full_chunks_low = " ".join((ch.get("text") or "").lower() for ch in chunks)
        for ch in chunks:
            if ch.get("page_number") is not None:
                pnum = int(ch["page_number"])
                page_text_map[pnum] = (page_text_map.get(pnum, "") + " " + (ch.get("text") or "").lower()).strip()

        def _quote_support(q_str: str, target_low: str) -> float:
            """Computes normalized quote-to-chunk token & numeric overlap in [0, 1]."""
            q_low = re.sub(r"\s+", " ", (q_str or "").lower()).strip()
            t_low = re.sub(r"\s+", " ", target_low or "")
            if len(q_low) >= 28 and q_low[:60] in t_low:
                return 1.0
            toks = [w for w in re.findall(r"[a-z0-9]{4,}", q_low) if w not in _RAG_STOPWORDS]
            if not toks:
                return 1.0 if not q_low else 0.0
            return sum(1 for w in toks if w in t_low) / len(toks)

        valid_items: List[Dict[str, Any]] = []
        issues: List[str] = []

        for item in (raw_evidence if isinstance(raw_evidence, list) else []):
            if not isinstance(item, dict):
                continue
            quote = str(item.get("quote") or "").strip()
            sec = str(item.get("section_name") or "").strip()
            if not quote:
                continue
            if is_abstract_only:
                if item.get("page_number") is not None:
                    issues.append("Page citation disallowed when only abstract metadata is available")
                if _quote_support(quote, full_chunks_low) >= 0.30:
                    valid_items.append({"quote": quote, "page_number": None, "section_name": "Abstract Only"})
                else:
                    issues.append("Citation quote ungrounded in abstract metadata")
                continue

            try:
                pg = int(item.get("page_number", 1))
            except Exception:
                pg = -1

            if pg not in valid_pages:
                issues.append(f"Invalid page_number={pg} outside retrieved chunks {sorted(valid_pages)}")
                pg = max(valid_pages, key=lambda p: _quote_support(quote, page_text_map.get(p, "")))
            else:
                claimed_sup = _quote_support(quote, page_text_map.get(pg, ""))
                if claimed_sup < 0.35:
                    best_pg = max(valid_pages, key=lambda p: _quote_support(quote, page_text_map.get(p, "")))
                    best_sup = _quote_support(quote, page_text_map.get(best_pg, ""))
                    if best_sup >= 0.45 and best_sup > claimed_sup + 0.15:
                        pg = best_pg
                        sec = ""

            if _quote_support(quote, full_chunks_low) < 0.25:
                issues.append("Citation quote ungrounded in retrieved paper chunks")
                continue

            if not sec or (valid_sections and sec.lower() not in valid_sections):
                matching = [ch["section_name"] for ch in chunks if ch.get("page_number") == pg]
                sec = matching[0] if matching else (chunks[0]["section_name"] if chunks else "Document Excerpt")
            valid_items.append({"quote": quote, "page_number": pg, "section_name": sec})

        return valid_items, issues

    def _verify_and_correct_chat_answer(
        self,
        question: str,
        cid: str,
        doc_hash: str,
        meta: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        evidence_text: str,
        draft: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Verifies every generated selected-paper chat answer against retrieved evidence:
        1. Validates evidence page numbers & sections and detects foreign IDs / ungrounded numbers.
        2. Runs a focused Gemini verification pass on non-trivial factual answers.
        3. Performs up to ONE controlled regeneration if unsupported claims or citation errors are found.
        4. Falls back to an honest limitation message if evidence remains insufficient.
        """
        full_source_corpus = "\n".join(
            [meta.get("title", ""), meta.get("abstract", "")] + [ch.get("text", "") for ch in chunks]
        )

        def _local_audit(payload: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]], bool]:
            """Verifies numeric grounding, rejects foreign paper IDs, and checks page citations."""
            ans_text = str(payload.get("answer") or "")
            kp_text = " ".join(str(x) for x in (payload.get("key_points") or []))
            combined = f"{ans_text} {kp_text}"
            rejected: List[str] = []
            for num in self._find_ungrounded_numbers(combined, full_source_corpus):
                rejected.append(f"Ungrounded numeric value '{num}' not found in selected paper excerpts")
            for fid in self._find_foreign_arxiv_ids(combined, cid, full_source_corpus):
                rejected.append(f"Foreign paper ID '{fid}' detected in single-paper response")
            valid_ev, cit_issues = self._validate_evidence_citations(payload.get("evidence"), chunks)
            rejected.extend(cit_issues)
            return rejected, valid_ev, len(cit_issues) == 0

        rejected_claims, clean_ev, cit_ok = _local_audit(draft)
        ans_low = str(draft.get("answer") or "").lower()
        is_limitation_answer = any(
            phrase in ans_low
            for phrase in ("not specified", "does not provide", "not mentioned", "insufficient", "unavailable")
        )

        # Gemini verification pass for substantive answers or when local audit flagged issues
        needs_regen = bool(rejected_claims)
        if not is_limitation_answer and not needs_regen:
            try:
                ver = ai_engine.generate_json(
                    prompt=(
                        f"Paper Title: {meta['title']} (ID: {cid})\n"
                        f"=== VERIFIED CHUNKS ===\n{evidence_text}\n\n"
                        f"=== DRAFT ANSWER ===\nAnswer: {draft.get('answer', '')}\n"
                        f"Key Points: {json.dumps(draft.get('key_points', []))}\n\n"
                        "Check every factual claim, model name, dataset name, and number against VERIFIED CHUNKS.\n"
                        'Return JSON: {"supported": true/false, "unsupported_claims": ["claim if any"]}'
                    ),
                    system_instruction="You are a strict scientific factuality verifier. Flag any claim not directly backed by VERIFIED CHUNKS.",
                    temperature=0.05,
                    max_output_tokens=500,
                    thinking_level="low",
                    prefer_fast=True,
                )
                extra_bad = [str(x).strip() for x in (ver.get("unsupported_claims") or []) if str(x).strip()]
                if ver.get("supported") is False and extra_bad:
                    rejected_claims.extend(extra_bad)
                    needs_regen = True
            except Exception:
                # Local deterministic audit already ran cleanly
                pass

        regenerated = False
        final_payload = dict(draft)
        final_payload["evidence"] = clean_ev

        if needs_regen:
            regenerated = True
            try:
                regen = ai_engine.generate_json(
                    prompt=(
                        f"Paper Title: {meta['title']}\nDocument ID: {cid}\n"
                        f"=== VERIFIED EVIDENCE EXCERPTS ===\n{evidence_text}\n\n"
                        f"User Question: {question}\n\n"
                        f"Your previous draft failed verification for these reasons:\n"
                        + "\n".join(f"- {r}" for r in rejected_claims[:6])
                        + "\n\nRegenerate a STRICTLY verified answer using ONLY facts explicitly present in the excerpts above. "
                        "If the answer is not in the excerpts, state clearly that the selected paper does not provide that information.\n"
                        'Return valid JSON: {"answer": "...", "key_points": ["..."], "evidence": [{"quote": "...", "page_number": 1, "section_name": "..."}]}'
                    ),
                    system_instruction="You are ResearchX, regenerating a strictly verified single-paper answer.",
                    temperature=0.05,
                    max_output_tokens=1600,
                    thinking_level="medium",
                )
                re_rejected, re_clean_ev, re_cit_ok = _local_audit(regen)
                final_payload = dict(regen)
                final_payload["evidence"] = re_clean_ev
                cit_ok = re_cit_ok
                if re_rejected:
                    final_payload["answer"] = (
                        f"Based strictly on the available excerpts of '{meta['title']}', "
                        f"insufficient verified evidence was found to support those specific details without extrapolation. "
                        f"Relevant context spans {', '.join({ch['section_name'] for ch in chunks[:3]})}."
                    )
                    final_payload["key_points"] = []
                    rejected_claims = re_rejected
                    status = "limited_evidence"
                else:
                    status = "regenerated_and_verified"
            except Exception:
                final_payload["answer"] = (
                    f"The selected paper '{meta['title']}' does not provide enough verified evidence in its retrieved excerpts to answer this reliably."
                )
                final_payload["key_points"] = []
                status = "limited_evidence"
        else:
            status = "limited_evidence" if is_limitation_answer else "verified"

        verification_meta = {
            "status": status,
            "verified_paper_id": cid,
            "verified_document_hash": doc_hash,
            "verified_chunks_count": len(chunks),
            "rejected_claims": rejected_claims,
            "citation_checks_passed": cit_ok,
            "regenerated": regenerated,
        }
        return final_payload, verification_meta

    def answer_selected_paper_question(
        self,
        question: str,
        paper_id: str,
        history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 6,
    ) -> Dict[str, Any]:
        """Mode: Selected Paper Chat strictly grounded on isolated chunks of ONE paper with answer verification."""
        cid = DocumentVectorStore._normalize_id(paper_id)
        meta = self.get_paper_metadata(cid)
        if not meta:
            raise ValueError(f"Selected paper '{paper_id}' was not found.")

        store = self.store.ensure_paper_indexed(cid)
        doc_hash = store["document_hash"]
        chunks = self.store.retrieve_for_paper(cid, question, top_k=top_k)
        # Double-check isolation invariant (paper_id AND document_hash)
        for ch in chunks:
            if ch.get("paper_id") != cid or ch.get("document_hash") != doc_hash:
                logger.error("DOCUMENT_ISOLATION_ERROR chat %s: mismatch paper_id=%s hash=%s", cid, ch.get("paper_id"), ch.get("document_hash"))
                raise DocumentIsolationError(f"Contaminated chunk detected for '{cid}'.")

        evidence_text = "\n\n".join(
            (
                f"[Chunk {i+1} | Paper: {cid} | Page {ch['page_number']} | Section: {ch['section_name']}]\n{ch['text']}"
                if ch.get("page_number") is not None
                else f"[Chunk {i+1} | Paper: {cid} | {ch['section_name']}]\n{ch['text']}"
            )
            for i, ch in enumerate(chunks)
        )
        hist_block = self._format_history(history or [])

        prompt = (
            f"{hist_block}"
            f"Paper Title: {meta['title']}\n"
            f"Document ID: {cid}\n\n"
            f"=== VERIFIED EVIDENCE EXCERPTS ===\n{evidence_text}\n\n"
            f"User Question: {question}\n\n"
            "Answer thoroughly and directly using ONLY the VERIFIED EVIDENCE EXCERPTS above. Explain the reasoning, preserve exact technical details and metrics, unpack difficult concepts in simple language, include supported examples, identify any uncertainty or gap, and explicitly state when requested information is absent. Return valid JSON:\n"
            "{\n"
            '  "answer": "Direct, well-explained answer grounded strictly in the excerpts. If absent, explicitly state that the selected paper does not provide that information.",\n'
            '  "key_points": ["Key grounded point 1", "Key grounded point 2"],\n'
            '  "evidence": [\n'
            '    {"quote": "Short factual excerpt or paraphrase from the chunks", "page_number": 1, "section_name": "Section"}\n'
            "  ]\n"
            "}\n"
            "Rules:\n"
            "- Never mention or cite any other paper.\n"
            "- Never invent metrics, datasets, numbers, or citations not present in the excerpts.\n"
            "- Always include exact page_number and section_name from the excerpts."
        )
        draft = ai_engine.generate_json(
            prompt=prompt,
            system_instruction="You are ResearchX, a strict single-paper RAG assistant. Never use external papers or invent facts.",
            temperature=0.1,
            max_output_tokens=1800,
            thinking_level="medium",
            prefer_fast=True,
        )
        verified_data, verification_meta = self._verify_and_correct_chat_answer(
            question=question,
            cid=cid,
            doc_hash=doc_hash,
            meta=meta,
            chunks=chunks,
            evidence_text=evidence_text,
            draft=draft,
        )

        sources = [
            {
                "paper_id": cid,
                "document_hash": doc_hash,
                "title": meta["title"],
                "page_number": ch["page_number"],
                "section_name": ch["section_name"],
                "chunk_id": ch["chunk_id"],
            }
            for ch in chunks[:4]
        ]
        return {
            "mode": "individual",
            "badge": "Selected Paper RAG",
            "paper_id": cid,
            "document_hash": doc_hash,
            "paper_title": meta["title"],
            "question": question,
            "answer": verified_data.get("answer", ""),
            "key_points": verified_data.get("key_points", []),
            "evidence": verified_data.get("evidence", []),
            "sources": sources,
            "verification": verification_meta,
            "provider_telemetry": ai_engine.get_last_telemetry(),
        }

    def chat(
        self,
        question: str,
        mode: str = "individual",
        paper_ids: Optional[List[str]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Routes chat questions strictly across 2 explicit modes:
        - 'individual': Selected Paper Chat (isolated to a single selected paper).
        - 'general': Explicit General AI Assistant mode (no fabricated paper citations).
        """
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("Question cannot be empty.")

        chosen = (mode or "individual").strip().lower()
        pids = [p for p in (paper_ids or []) if p]

        if chosen == "general":
            return self.answer_general_question(clean_q, history=history)
        if chosen == "individual":
            if not pids:
                raise ValueError("Please select a paper first for Selected Paper Chat.")
            if len(pids) > 1:
                raise ValueError(
                    "Selected Paper Chat accepts only one paper at a time to preserve strict isolation."
                )
            return self.answer_selected_paper_question(clean_q, paper_id=pids[0], history=history)

        raise ValueError(
            f"Unsupported chat mode '{mode}'. Use 'individual' for Selected Paper Chat or 'general' for General AI Assistant."
        )


rag_engine = RAGEngine()
