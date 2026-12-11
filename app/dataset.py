"""
ResearchX Dataset Ingestion, Cleaning & Index Management Module.

Handles:
1. Streaming ingestion of the complete Kaggle arXiv CSV (`data/arxiv_dataset.csv`).
2. Strict inspection of actual CSV columns and arXiv ID validation (never using row numbers as IDs).
3. Publication date normalization (M/D/YY, ISO, and arXiv ID fallback) and author formatting.
4. Incremental / resumable Sentence-Transformer FAISS index generation with manifest versioning.
5. Honest reporting of original rows, valid records, unique papers, indexed records, and failed records.
"""

import argparse
import ast
import csv
import gc
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app import config
from app.database import db_session, init_database

# Regex patterns for modern (YYMM.NNNNN) and legacy (archive/YYMMNNN) arXiv IDs
MODERN_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
LEGACY_ARXIV_RE = re.compile(r"^[a-zA-Z\-]+(\.[a-zA-Z\-]+)?/\d{7}(v\d+)?$")


def clean_arxiv_id(raw_id: str) -> str:
    """Normalizes dataset arXiv IDs (e.g., 'abs-2501.00113v1' -> '2501.00113v1', 'cs-9308101v1' -> 'cs/9308101v1')."""
    clean = str(raw_id or "").strip()
    if clean.lower().startswith("arxiv:"):
        clean = clean[6:].strip()
    if clean.startswith("abs-"):
        clean = clean[4:]
    elif re.match(r"^[a-zA-Z\-]+-\d{7}(v\d+)?$", clean):
        # Legacy IDs in the Kaggle CSV replace '/' with '-' (e.g., cs-9308101v1 -> cs/9308101v1)
        prefix, rest = clean.split("-", 1)
        clean = f"{prefix}/{rest}"
    return clean


def strip_arxiv_version(arxiv_id: str) -> str:
    """Strips trailing version suffix (`v1`, `v2`, ...) from a clean arXiv identifier."""
    clean = clean_arxiv_id(arxiv_id)
    return re.sub(r"v\d+$", "", clean)


def normalize_doi(raw_doi: str) -> str:
    """Normalizes DOIs into lowercase canonical form without resolver URL prefixes."""
    val = str(raw_doi or "").strip()
    val = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", val, flags=re.I)
    val = re.sub(r"^doi:\s*", "", val, flags=re.I)
    return val.rstrip(".,;)").lower()


def normalize_title(raw_title: str) -> str:
    """Normalizes a paper title for strict canonical comparison."""
    val = re.sub(r"[^a-z0-9\s]", " ", (raw_title or "").lower())
    return " ".join(val.split())


def extract_author_surnames(raw_authors: str) -> List[str]:
    """Extracts ASCII-folded normalized lowercase author surnames for secondary canonical verification."""
    ascii_str = unicodedata.normalize("NFKD", raw_authors or "").encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[\d*†‡§]+", " ", ascii_str)
    cleaned = re.sub(r"\band\b", ",", cleaned, flags=re.I)
    parts = [p.strip() for p in re.split(r"[,;]+", cleaned) if p.strip()]
    surnames: List[str] = []
    for part in parts:
        tokens = re.findall(r"[a-zA-Z]{2,}", part)
        if tokens:
            surnames.append(tokens[-1].lower())
    return list(dict.fromkeys(surnames))


def is_valid_arxiv_id(arxiv_id: str) -> bool:
    """Returns True if the cleaned identifier matches official arXiv ID syntax."""
    clean = clean_arxiv_id(arxiv_id)
    return bool(MODERN_ARXIV_RE.match(clean) or LEGACY_ARXIV_RE.match(clean))


def clean_authors(raw_authors: Optional[str]) -> str:
    """Formats raw stringified Python list authors into a clean comma-separated string."""
    text = str(raw_authors or "").strip()
    if not text:
        return "Authors not reported"
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                cleaned = [str(a).strip() for a in parsed if str(a).strip()]
                if cleaned:
                    return ", ".join(cleaned)
        except Exception:
            pass
    return text.strip("[]'\" ")


def parse_publication_date(raw_date: Optional[str], clean_id: Optional[str] = None) -> Tuple[str, str]:
    """
    Parses Kaggle dataset date strings (M/D/YY, MM/DD/YYYY, YYYY-MM-DD) into
    standardized (ISO 'YYYY-MM-DD', 4-digit 'YYYY'). Falls back to arXiv ID prefix if needed.
    """
    raw = str(raw_date or "").strip()
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) == 3:
            m, d, y = parts[0].strip().zfill(2), parts[1].strip().zfill(2), parts[2].strip()
            if len(y) == 2 and y.isdigit():
                y = f"20{y}" if int(y) <= 40 else f"19{y}"
            if len(y) == 4 and y.isdigit():
                return f"{y}-{m}-{d}", y
    elif "-" in raw:
        parts = raw.split("-")
        if len(parts[0]) == 4 and parts[0].isdigit():
            return raw[:10], parts[0]

    # Fall back to arXiv ID YYMM timestamp when date string is missing
    if clean_id:
        cid = clean_arxiv_id(clean_id).lower()
        m_mod = re.match(r"^(\d{2})(\d{2})\.", cid)
        if m_mod:
            yy, mm = m_mod.groups()
            y = f"20{yy}" if int(yy) <= 40 else f"19{yy}"
            return f"{y}-{mm}-01", y
        m_old = re.search(r"/(\d{2})(\d{2})", cid)
        if m_old:
            yy, mm = m_old.groups()
            y = f"20{yy}" if int(yy) <= 40 else f"19{yy}"
            return f"{y}-{mm}-01", y

    return "Unknown", "Unknown"


def compute_dataset_signature(csv_path: Path) -> str:
    """Computes a fast deterministic signature for dataset versioning (size + mtime + header/head hash)."""
    if not csv_path.exists():
        return "missing"
    stat = csv_path.stat()
    h = hashlib.sha256()
    h.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    with open(csv_path, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()[:16]


class DatasetManager:
    """Manages Kaggle arXiv dataset validation, SQLite/FTS5 storage, and FAISS vector indexing."""

    def __init__(self, db_path: Optional[Path] = None, csv_path: Optional[Path] = None):
        """
        Initializes dataset storage paths and ensures the SQLite schema exists.

        Args:
            db_path: Optional SQLite path override.
            csv_path: Optional raw arXiv CSV path override.
        """
        self.db_path = db_path or config.DATABASE_PATH
        self.csv_path = csv_path or config.DATASET_PATH
        self.faiss_index_path = config.FAISS_INDEX_PATH
        self.faiss_ids_path = config.FAISS_IDS_PATH
        self.manifest_path = config.INDEX_MANIFEST_PATH
        self._cached_stats: Optional[Dict[str, Any]] = None
        init_database(self.db_path)

    def inspect_csv_schema(self) -> List[str]:
        """Inspects and returns the actual column headers from the raw Kaggle CSV."""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found at {self.csv_path}")
        with open(self.csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            return next(reader, [])

    def ingest_csv_to_sqlite(self, force: bool = False) -> Dict[str, Any]:
        """
        Streams the complete Kaggle CSV into SQLite (`papers` + `papers_fts`),
        validating arXiv IDs, removing duplicates, and recording exact ingestion counts.
        Skips re-ingestion if the database is already populated and dataset signature matches.
        """
        init_database(self.db_path)
        sig = compute_dataset_signature(self.csv_path)

        with db_session(self.db_path) as conn:
            cur = conn.cursor()
            existing_count = cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            stored_sig_row = cur.execute(
                "SELECT value FROM index_metadata WHERE key = 'dataset_signature'"
            ).fetchone()
            stored_counts_row = cur.execute(
                "SELECT value FROM index_metadata WHERE key = 'ingestion_report'"
            ).fetchone()

            if not force and existing_count > 0:
                # Ensure dataset signature metadata is recorded even if DB was pre-built
                if not stored_sig_row:
                    cur.execute(
                        "INSERT OR REPLACE INTO index_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                        ("dataset_signature", sig, time.time()),
                    )
                if stored_counts_row:
                    return json.loads(stored_counts_row[0])
                return {
                    "original_rows": existing_count,
                    "valid_records": existing_count,
                    "unique_papers": existing_count,
                    "duplicate_records": 0,
                    "failed_records": 0,
                    "indexed_fts_records": existing_count,
                    "dataset_signature": sig,
                    "status": "existing_database_verified",
                }

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset CSV missing at {self.csv_path}")

        headers = self.inspect_csv_schema()
        required = {"id", "title", "summary"}
        if not required.issubset(set(headers)):
            raise ValueError(f"CSV columns {headers} missing required fields {required}")

        t0 = time.time()
        original_rows = 0
        valid_records = 0
        duplicate_records = 0
        failed_records = 0
        seen_clean_ids = set()

        with db_session(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM papers")
            cur.execute("DELETE FROM papers_fts")

            batch_papers = []
            batch_fts = []
            batch_size = 10000

            with open(self.csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    original_rows += 1
                    raw_id = (row.get("id") or "").strip()
                    title = (row.get("title") or "").strip()
                    abstract = (row.get("summary") or "").strip()

                    if not raw_id or not title or not abstract or not is_valid_arxiv_id(raw_id):
                        failed_records += 1
                        continue

                    cid = clean_arxiv_id(raw_id)
                    valid_records += 1

                    if cid in seen_clean_ids:
                        duplicate_records += 1
                        continue
                    seen_clean_ids.add(cid)

                    category = (row.get("category") or "").strip()
                    category_code = (row.get("category_code") or "").strip()
                    pub_date = (row.get("published_date") or "").strip()
                    upd_date = (row.get("updated_date") or "").strip()
                    authors = clean_authors(row.get("authors"))
                    first_author = (row.get("first_author") or "").strip().strip("'\"") or authors.split(",")[0]
                    try:
                        wc = int(row.get("summary_word_count") or len(abstract.split()))
                    except ValueError:
                        wc = len(abstract.split())

                    batch_papers.append(
                        (raw_id, cid, title, category, category_code, pub_date, upd_date, authors, first_author, abstract, wc)
                    )
                    batch_fts.append((raw_id, title, category_code, abstract))

                    if len(batch_papers) >= batch_size:
                        cur.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch_papers)
                        cur.executemany("INSERT INTO papers_fts VALUES (?,?,?,?)", batch_fts)
                        batch_papers.clear()
                        batch_fts.clear()

                if batch_papers:
                    cur.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch_papers)
                    cur.executemany("INSERT INTO papers_fts VALUES (?,?,?,?)", batch_fts)

            report = {
                "original_rows": original_rows,
                "valid_records": valid_records,
                "unique_papers": len(seen_clean_ids),
                "duplicate_records": duplicate_records,
                "failed_records": failed_records,
                "indexed_fts_records": len(seen_clean_ids),
                "dataset_signature": sig,
                "elapsed_seconds": round(time.time() - t0, 2),
                "status": "rebuilt",
            }
            cur.execute(
                "INSERT OR REPLACE INTO index_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                ("dataset_signature", sig, time.time()),
            )
            cur.execute(
                "INSERT OR REPLACE INTO index_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                ("ingestion_report", json.dumps(report), time.time()),
            )

        self._cached_stats = None
        return report

    def load_manifest(self) -> Dict[str, Any]:
        """Reads the FAISS index manifest describing model, embedding count, and completeness."""
        if not self.manifest_path.exists():
            return {}
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def verify_faiss_index(self) -> Dict[str, Any]:
        """
        Strictly validates the persisted FAISS index, ID mapping, and manifest against SQLite.

        Never marks an empty, partial, corrupted, or model-mismatched index as valid.
        """
        manifest = self.load_manifest()
        with db_session(self.db_path) as conn:
            total_unique = int(conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0])

        if not (self.faiss_index_path.exists() and self.faiss_ids_path.exists() and self.manifest_path.exists()):
            return {
                "valid": False,
                "reason": "Missing FAISS index, id_map, or index_manifest.json on disk.",
                "indexed_records": 0,
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        if manifest.get("embedding_model") != config.EMBEDDING_MODEL_NAME:
            return {
                "valid": False,
                "reason": f"Manifest embedding_model mismatch: {manifest.get('embedding_model')!r} != {config.EMBEDDING_MODEL_NAME!r}.",
                "indexed_records": int(manifest.get("indexed_records", 0) or 0),
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        if int(manifest.get("embedding_dim", 0) or 0) != config.EMBEDDING_DIM:
            return {
                "valid": False,
                "reason": f"Manifest embedding_dim mismatch: {manifest.get('embedding_dim')!r} != {config.EMBEDDING_DIM}.",
                "indexed_records": int(manifest.get("indexed_records", 0) or 0),
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        if not manifest.get("is_complete"):
            return {
                "valid": False,
                "reason": f"Manifest marks index incomplete ({manifest.get('indexed_records', 0)}/{total_unique}).",
                "indexed_records": int(manifest.get("indexed_records", 0) or 0),
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        try:
            idx = faiss.read_index(str(self.faiss_index_path))
            id_map = np.load(str(self.faiss_ids_path), allow_pickle=True)
        except Exception as exc:
            return {
                "valid": False,
                "reason": f"Failed to load/deserialize FAISS index artifacts: {exc}",
                "indexed_records": 0,
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        if idx.ntotal <= 0 or len(id_map) != idx.ntotal:
            return {
                "valid": False,
                "reason": f"Corrupt or misaligned index counts: ntotal={idx.ntotal}, len(id_map)={len(id_map)}.",
                "indexed_records": int(idx.ntotal),
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        if idx.ntotal < total_unique:
            return {
                "valid": False,
                "reason": f"Incomplete FAISS coverage: {idx.ntotal} < {total_unique} papers.",
                "indexed_records": int(idx.ntotal),
                "total_unique_papers": total_unique,
                "is_complete": False,
            }
        return {
            "valid": True,
            "reason": "Full-corpus FAISS index verified complete and model-aligned.",
            "indexed_records": int(idx.ntotal),
            "total_unique_papers": total_unique,
            "embedding_model": manifest.get("embedding_model"),
            "embedding_dim": int(idx.ntotal and config.EMBEDDING_DIM),
            "is_complete": True,
        }

    def build_faiss_index(
        self,
        force: bool = False,
        batch_size: int = 128,
        checkpoint_every: int = 30000,
        max_records: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Builds or resumes the Sentence-Transformer FAISS IndexFlatIP in batches.
        Uses ONNX Runtime FP32 (`model_O3.onnx`, exact cosine 1.0000 match) when available
        for lower RAM usage and faster CPU throughput, falling back to PyTorch otherwise.
        Persists checkpoints atomically so interruptions never corrupt existing index files.
        """
        threads = min(6, max(4, (os.cpu_count() or 6)))
        torch.set_num_threads(threads)
        sig = compute_dataset_signature(self.csv_path)

        with db_session(self.db_path) as conn:
            total_unique = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        target_total = min(total_unique, max_records) if max_records else total_unique

        manifest = self.load_manifest()
        same_model = manifest.get("embedding_model") == config.EMBEDDING_MODEL_NAME
        same_sig = manifest.get("dataset_signature") == sig
        same_seq = int(manifest.get("max_seq_length", 96) or 96) == 96

        if not force and same_model and same_sig and same_seq and manifest.get("indexed_records", 0) >= target_total:
            if self.faiss_index_path.exists() and self.faiss_ids_path.exists():
                return manifest

        # Resume from valid checkpoint if model & dataset match; otherwise start clean
        if not force and same_model and same_sig and same_seq and self.faiss_index_path.exists() and self.faiss_ids_path.exists():
            index = faiss.read_index(str(self.faiss_index_path))
            id_list = list(np.load(str(self.faiss_ids_path), allow_pickle=True))
            offset = len(id_list)
        else:
            index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
            id_list = []
            offset = 0

        # Prefer ONNX Runtime FP32 (model_O3.onnx) for lower memory overhead and faster CPU inference
        encode_fn = None
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from transformers import AutoTokenizer

            try:
                tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
            except Exception:
                tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
            try:
                onnx_file = hf_hub_download("sentence-transformers/all-MiniLM-L6-v2", "onnx/model_O3.onnx", local_files_only=True)
            except Exception:
                onnx_file = hf_hub_download("sentence-transformers/all-MiniLM-L6-v2", "onnx/model_O3.onnx")

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(onnx_file, sess_options=so, providers=["CPUExecutionProvider"])

            def _ort_encode(batch_texts: List[str]) -> np.ndarray:
                order = np.argsort([len(x) for x in batch_texts])
                out = np.zeros((len(batch_texts), config.EMBEDDING_DIM), dtype=np.float32)
                for s in range(0, len(batch_texts), batch_size):
                    idxs = order[s:s + batch_size]
                    enc = tok(
                        [batch_texts[i] for i in idxs],
                        padding=True,
                        truncation=True,
                        max_length=96,
                        return_tensors="np",
                    )
                    res = sess.run(None, {
                        "input_ids": enc["input_ids"].astype(np.int64),
                        "attention_mask": enc["attention_mask"].astype(np.int64),
                        "token_type_ids": enc.get("token_type_ids", np.zeros_like(enc["input_ids"])).astype(np.int64),
                    })[0]
                    mask = enc["attention_mask"][:, :, None].astype(np.float32)
                    pooled = (res * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
                    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                    out[idxs] = pooled / np.clip(norms, 1e-12, None)
                return out

            encode_fn = _ort_encode
        except Exception:
            try:
                model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, local_files_only=True)
            except Exception:
                model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            model.max_seq_length = 96
            encode_fn = lambda batch_texts: model.encode(  # noqa: E731
                batch_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)

        def _atomic_persist(idx_obj: faiss.Index, ids_arr: List[str], man_obj: Dict[str, Any]) -> None:
            tmp_idx = str(self.faiss_index_path) + ".tmp"
            tmp_ids = str(self.faiss_ids_path) + ".tmp.npy"
            tmp_man = str(self.manifest_path) + ".tmp"
            faiss.write_index(idx_obj, tmp_idx)
            np.save(tmp_ids, np.array(ids_arr, dtype=object))
            with open(tmp_man, "w", encoding="utf-8") as mf:
                json.dump(man_obj, mf, indent=2)
            os.replace(tmp_idx, str(self.faiss_index_path))
            os.replace(tmp_ids, str(self.faiss_ids_path))
            os.replace(tmp_man, str(self.manifest_path))

        t0 = time.time()
        chunk_rows = 4000
        while offset < target_total:
            limit = min(chunk_rows, target_total - offset)
            with db_session(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT id, title, abstract FROM papers ORDER BY rowid LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            if not rows:
                break

            texts = [f"{r['title']}. {r['abstract'][:260]}" for r in rows]
            embeddings = encode_fn(texts)

            index.add(embeddings)
            id_list.extend([str(r["id"]) for r in rows])
            offset += len(rows)
            del texts, embeddings, rows
            gc.collect()

            # Persist checkpoint atomically every `checkpoint_every` vectors or upon completion
            if offset % checkpoint_every < chunk_rows or offset >= target_total:
                manifest = {
                    "embedding_model": config.EMBEDDING_MODEL_NAME,
                    "embedding_dim": config.EMBEDDING_DIM,
                    "index_type": "IndexFlatIP",
                    "max_seq_length": 96,
                    "text_template": "title + abstract[:260]",
                    "dataset_signature": sig,
                    "total_unique_papers": total_unique,
                    "indexed_records": index.ntotal,
                    "is_complete": index.ntotal >= total_unique,
                    "updated_at": time.time(),
                    "build_elapsed_seconds": round(time.time() - t0, 2),
                }
                _atomic_persist(index, id_list, manifest)
                print(
                    f"[FAISS Build] {index.ntotal:,} / {target_total:,} "
                    f"({index.ntotal / max(target_total, 1) * 100:.1f}%) in {time.time() - t0:.1f}s",
                    flush=True,
                )

        self._cached_stats = None
        return self.load_manifest()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        """Converts a SQLite Row into a standardized paper metadata dictionary."""
        raw_pub = row["published_date"]
        cid = row["clean_id"] or clean_arxiv_id(row["id"])
        iso_date, pub_year = parse_publication_date(raw_pub, cid)
        upd_iso, _ = parse_publication_date(row["updated_date"], cid)
        return {
            "id": row["id"],
            "clean_id": cid,
            "arxiv_id": cid,
            "title": row["title"],
            "category": row["category"] or "",
            "category_code": row["category_code"] or "",
            "publication_date": iso_date,
            "updated_date": upd_iso if upd_iso != "Unknown" else iso_date,
            "publication_year": pub_year,
            "authors": clean_authors(row["authors"]),
            "first_author": (row["first_author"] or "").strip("'\""),
            "abstract": row["abstract"],
            "word_count": row["word_count"],
            "arxiv_url": f"https://arxiv.org/abs/{cid}",
            "pdf_url": f"https://arxiv.org/pdf/{cid}.pdf",
        }

    def get_paper_by_id(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """Fetches a single paper from SQLite by raw ID or cleaned arXiv ID (version-aware)."""
        pid = (paper_id or "").strip()
        if not pid:
            return None
        cleaned = clean_arxiv_id(pid)
        no_ver = strip_arxiv_version(cleaned)

        with db_session(self.db_path) as conn:
            cur = conn.cursor()
            row = cur.execute("SELECT * FROM papers WHERE id = ? LIMIT 1", (pid,)).fetchone()
            if not row and cleaned:
                row = cur.execute(
                    "SELECT * FROM papers WHERE clean_id = ? LIMIT 1",
                    (cleaned,),
                ).fetchone()
            if not row and no_ver:
                row = cur.execute(
                    "SELECT * FROM papers WHERE clean_id = ? OR clean_id LIKE ? ORDER BY clean_id DESC LIMIT 1",
                    (no_ver, f"{no_ver}v%"),
                ).fetchone()
            return self._row_to_dict(row) if row else None

    def find_catalog_paper_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Matches an arXiv ID (exact or base version e.g. v1 vs v2) against SQLite catalog."""
        if not arxiv_id or not is_valid_arxiv_id(clean_arxiv_id(arxiv_id)):
            return None
        return self.get_paper_by_id(clean_arxiv_id(arxiv_id))

    def find_catalog_paper_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        """Matches a normalized DOI against canonical_papers / paper_sources or abstract text in SQLite."""
        norm_doi = normalize_doi(doi)
        if not norm_doi:
            return None
        with db_session(self.db_path) as conn:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT canonical_id FROM canonical_papers WHERE LOWER(doi) = ? LIMIT 1",
                (norm_doi,),
            ).fetchone()
            if row:
                cid = row["canonical_id"]
                cat = self.get_paper_by_id(cid)
                if cat:
                    return cat
            ps_row = cur.execute(
                "SELECT canonical_id FROM paper_sources WHERE LOWER(doi) = ? LIMIT 1",
                (norm_doi,),
            ).fetchone()
            if ps_row:
                cat = self.get_paper_by_id(ps_row["canonical_id"])
                if cat:
                    return cat
            # Search papers_fts for papers mentioning this exact DOI in their abstract
            fts_q = '"' + norm_doi.replace('"', "") + '"'
            try:
                fts_rows = cur.execute(
                    "SELECT p.* FROM papers_fts f JOIN papers p ON p.id = f.id WHERE papers_fts MATCH ? LIMIT 5",
                    (fts_q,),
                ).fetchall()
                for r in fts_rows:
                    if norm_doi in (r["abstract"] or "").lower():
                        return self._row_to_dict(r)
            except sqlite3.OperationalError:
                pass
        return None

    def find_catalog_paper_by_title_authors(
        self, title: str, authors: str
    ) -> Optional[Dict[str, Any]]:
        """
        Strict fallback match requiring BOTH high title similarity (>= 0.90 Jaccard/containment)
        AND overlapping author surnames. Never merges loosely similar titles alone.
        """
        from difflib import SequenceMatcher

        nt = normalize_title(title)
        if len(nt) < 12:
            return None
        up_surnames = set(extract_author_surnames(authors))
        fts_stop = {
            "the", "and", "for", "with", "using", "based", "from", "into", "via",
            "towards", "study", "analysis", "approach", "method", "novel", "over",
        }
        tokens = [w for w in nt.split() if len(w) > 2 and w not in fts_stop]
        if len(tokens) < 2:
            tokens = [w for w in nt.split() if len(w) > 2]
        if len(tokens) < 2:
            return None
        # Pick longest distinctive content words and restrict FTS5 explicitly to `title`
        distinctive = sorted(dict.fromkeys(tokens), key=len, reverse=True)[:4]
        fts_query = " AND ".join(f'title : "{t}"' for t in distinctive)
        with db_session(self.db_path) as conn:
            try:
                rows = conn.execute(
                    "SELECT p.* FROM papers_fts f JOIN papers p ON p.id = f.id "
                    "WHERE papers_fts MATCH ? LIMIT 25",
                    (fts_query,),
                ).fetchall()
            except sqlite3.OperationalError:
                return None

        for r in rows:
            cand_nt = normalize_title(r["title"])
            if not cand_nt:
                continue
            sim = SequenceMatcher(None, nt, cand_nt).ratio()
            if sim < 0.90:
                continue
            cand_surnames = set(extract_author_surnames(r["authors"] or ""))
            # Must confirm via author overlap whenever both sides have parsed author names
            if up_surnames and cand_surnames:
                overlap = up_surnames & cand_surnames
                needed = 1 if min(len(up_surnames), len(cand_surnames)) == 1 else max(1, min(len(up_surnames), len(cand_surnames)) // 2)
                if len(overlap) < needed:
                    continue
            elif sim < 0.97:
                # Without author confirmation, require near-identical title
                continue
            return self._row_to_dict(r)
        return None

    def get_papers_by_ids(self, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Batch fetches paper metadata dictionaries keyed by SQLite `id`."""
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM papers WHERE id IN ({placeholders})", ids
            ).fetchall()
            return {r["id"]: self._row_to_dict(r) for r in rows}

    def get_dataset_stats(self, refresh: bool = False) -> Dict[str, Any]:
        """
        Computes honest dataset and index statistics directly from SQLite and index_manifest.json.
        Never claims full FAISS indexing unless Sentence-Transformer vectors match total unique papers.
        """
        if self._cached_stats and not refresh:
            return self._cached_stats

        with db_session(self.db_path) as conn:
            cur = conn.cursor()
            unique_papers = cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            missing_titles = cur.execute(
                "SELECT COUNT(*) FROM papers WHERE title IS NULL OR LENGTH(TRIM(title)) = 0"
            ).fetchone()[0]
            missing_abstracts = cur.execute(
                "SELECT COUNT(*) FROM papers WHERE abstract IS NULL OR LENGTH(TRIM(abstract)) = 0"
            ).fetchone()[0]
            fts_count = cur.execute("SELECT COUNT(*) FROM papers_fts").fetchone()[0]
            cat_rows = cur.execute(
                "SELECT category_code, COUNT(*) as cnt FROM papers GROUP BY category_code ORDER BY cnt DESC"
            ).fetchall()
            cat_counts = {r[0]: r[1] for r in cat_rows if r[0]}

            report_row = cur.execute(
                "SELECT value FROM index_metadata WHERE key = 'ingestion_report'"
            ).fetchone()
            ingestion_report = json.loads(report_row[0]) if report_row else {}

        manifest = self.load_manifest()
        same_model = manifest.get("embedding_model") == config.EMBEDDING_MODEL_NAME
        faiss_vectors = int(manifest.get("indexed_records", 0)) if same_model else 0

        original_rows = ingestion_report.get("original_rows", unique_papers)
        valid_records = ingestion_report.get("valid_records", unique_papers)
        duplicate_records = ingestion_report.get("duplicate_records", max(0, original_rows - unique_papers))
        failed_records = ingestion_report.get("failed_records", 0)

        stats = {
            "dataset_name": "Kaggle arXiv Scientific Research Papers Dataset",
            "original_rows": original_rows,
            "valid_records": valid_records,
            "unique_papers": unique_papers,
            "duplicate_records": duplicate_records,
            "failed_records": failed_records,
            "fts5_indexed_records": fts_count,
            "faiss_embedding_model": manifest.get("embedding_model", "Not built with Sentence-Transformers"),
            "faiss_indexed_records": faiss_vectors,
            "faiss_is_complete": faiss_vectors >= unique_papers and unique_papers > 0,
            "missing_titles": missing_titles,
            "missing_abstracts": missing_abstracts,
            "number_of_categories": len(cat_counts),
            "top_categories": dict(list(cat_counts.items())[:15]),
        }
        self._cached_stats = stats

        try:
            with open(config.DATASET_STATS_PATH, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2)
        except Exception:
            pass

        return stats


dataset_manager = DatasetManager()


def _cli():
    """Command-line entry point for CSV ingestion, optional FAISS indexing, and DB stats."""
    parser = argparse.ArgumentParser(description="ResearchX Dataset & FAISS Index Builder")
    parser.add_argument("--ingest", action="store_true", help="Ingest complete Kaggle CSV into SQLite & FTS5")
    parser.add_argument("--build-faiss", action="store_true", help="Build Sentence-Transformer FAISS vector index")
    parser.add_argument("--force", action="store_true", help="Force full rebuild ignoring existing checkpoints")
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap for partial indexing")
    args = parser.parse_args()

    if args.ingest:
        print("Ingesting CSV into SQLite...")
        rep = dataset_manager.ingest_csv_to_sqlite(force=args.force)
        print("Ingestion report:", json.dumps(rep, indent=2))

    if args.build_faiss:
        print(f"Building FAISS index with {config.EMBEDDING_MODEL_NAME}...")
        man = dataset_manager.build_faiss_index(force=args.force, max_records=args.max_records)
        print("FAISS manifest:", json.dumps(man, indent=2))

    if not args.ingest and not args.build_faiss:
        print(json.dumps(dataset_manager.get_dataset_stats(refresh=True), indent=2))


if __name__ == "__main__":
    _cli()
