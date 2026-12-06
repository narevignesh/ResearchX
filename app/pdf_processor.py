"""
ResearchX PDF Processing & Upload Registry Module.

Handles:
1. Downloading & caching arXiv PDFs into `data/uploads/` without duplicate downloads.
2. Validating user-uploaded PDFs (extension, size <= 50MB, %PDF- header).
3. Extracting text in proper reading order via PyMuPDF (`sort=True`), preserving
   page numbers, section headings, Page 1 font-size metadata (title, authors, abstract),
   and SHA-256 document hashes.
4. Caching extracted document JSON by SHA-256 hash to avoid slow re-parsing.
5. Persisting user-uploaded paper metadata in `data/uploads/uploaded_papers_registry.json`.
"""

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import requests

from app import config
from app.dataset import clean_arxiv_id, is_valid_arxiv_id

SECTION_PATTERNS: List[Tuple[str, str]] = [
    (r"(?i)^\s*(abstract)\b", "Abstract"),
    (r"(?i)^\s*(\d+\.?\s*)?(introduction)\b", "Introduction"),
    (r"(?i)^\s*(\d+\.?\s*)?(related\s+work|background|literature\s+review)\b", "Related Work"),
    (r"(?i)^\s*(\d+\.?\s*)?(method|methodology|proposed\s+method|approach|architecture|materials\s+and\s+methods)\b", "Methodology"),
    (r"(?i)^\s*(\d+\.?\s*)?(experiment|experimental\s+setup|implementation\s+details|evaluation)\b", "Experiments"),
    (r"(?i)^\s*(\d+\.?\s*)?(results?|empirical\s+results?|findings)\b", "Results"),
    (r"(?i)^\s*(\d+\.?\s*)?(discussion|ablation\s+study|analysis)\b", "Discussion"),
    (r"(?i)^\s*(\d+\.?\s*)?(conclusion|concluding\s+remarks)\b", "Conclusion"),
    (r"(?i)^\s*(\d+\.?\s*)?(limitations?|future\s+work|future\s+directions?)\b", "Limitations & Future Work"),
    (r"(?i)^\s*(references|bibliography)\b", "References"),
]

ARXIV_HEADERS = {
    "User-Agent": "ResearchX-Academic-Assistant/3.0 (scientific literature analysis)"
}


class PDFProcessor:
    """Extracts structured text, metadata, and page-grounded chunks from PDF files."""

    def __init__(self, chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._last_arxiv_request = 0.0
        self._download_lock = threading.Lock()

    @staticmethod
    def compute_pdf_hash(pdf_path: Path) -> str:
        """Computes SHA-256 hash of PDF bytes for integrity verification and caching."""
        sha = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            while block := f.read(65536):
                sha.update(block)
        return sha.hexdigest()

    @staticmethod
    def clean_text(text: str) -> str:
        """Joins hyphenated line breaks and normalizes whitespace."""
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def detect_section(line: str, current_section: str) -> str:
        """Detects academic section headings from short lines."""
        candidate = line.strip()
        if len(candidate) < 3 or len(candidate) > 80:
            return current_section
        for pattern, name in SECTION_PATTERNS:
            if re.search(pattern, candidate):
                return name
        return current_section

    def get_cached_pdf_path(self, arxiv_id: str) -> Optional[Path]:
        """Returns local PDF path if an arXiv paper has already been downloaded."""
        clean = clean_arxiv_id(arxiv_id).replace("/", "_")
        no_ver = re.sub(r"v\d+$", "", clean)
        candidates = [
            config.UPLOADS_DIR / f"{clean}.pdf",
            config.UPLOADS_DIR / f"{no_ver}.pdf",
        ]
        for path in candidates:
            if path.exists() and path.stat().st_size > 1024:
                return path
        return None

    def download_arxiv_pdf(self, arxiv_id: str, force: bool = False) -> Dict[str, Any]:
        """Downloads an official arXiv PDF if not cached, with thread lock & atomic write."""
        clean = clean_arxiv_id(arxiv_id)
        if not is_valid_arxiv_id(clean):
            return {"success": False, "error": f"Invalid arXiv ID: {arxiv_id}"}

        if not force:
            cached = self.get_cached_pdf_path(clean)
            if cached:
                return {
                    "success": True,
                    "status": "cached",
                    "file_path": str(cached),
                    "file_size_bytes": cached.stat().st_size,
                }

        target_path = config.UPLOADS_DIR / f"{clean.replace('/', '_')}.pdf"
        tmp_path = target_path.with_suffix(".pdf.tmp")
        urls = [
            f"https://arxiv.org/pdf/{clean}.pdf",
            f"https://export.arxiv.org/pdf/{clean}",
        ]

        with self._download_lock:
            if not force:
                cached = self.get_cached_pdf_path(clean)
                if cached:
                    return {
                        "success": True,
                        "status": "cached",
                        "file_path": str(cached),
                        "file_size_bytes": cached.stat().st_size,
                    }

            last_error = "arXiv PDF unavailable"
            for url in urls:
                elapsed = time.time() - self._last_arxiv_request
                if elapsed < 2.0:
                    time.sleep(2.0 - elapsed)
                try:
                    resp = requests.get(url, headers=ARXIV_HEADERS, timeout=(10.0, 45.0), allow_redirects=True)
                    self._last_arxiv_request = time.time()
                    if resp.status_code == 200 and resp.content.startswith(b"%PDF-"):
                        with open(tmp_path, "wb") as f:
                            f.write(resp.content)
                        tmp_path.replace(target_path)
                        return {
                            "success": True,
                            "status": "downloaded",
                            "file_path": str(target_path),
                            "file_size_bytes": len(resp.content),
                        }
                    last_error = f"arXiv PDF unavailable (HTTP {resp.status_code})"
                except Exception as exc:
                    last_error = f"PDF download error: {exc}"
            return {"success": False, "error": last_error}

    def extract_page1_metadata(self, doc: pymupdf.Document, fallback_name: str = "") -> Dict[str, str]:
        """
        Inspects Page 1 font-size spans to identify the paper title, authors, and abstract,
        ignoring arXiv margin stamps.
        """
        title = ""
        authors = ""
        abstract = ""
        if len(doc) == 0:
            return {"title": fallback_name, "authors": "Authors not reported", "abstract": ""}

        page1 = doc.load_page(0)
        page_dict = page1.get_text("dict") or {}
        spans_info: List[Tuple[float, float, str]] = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                y0 = line["bbox"][1]
                line_text_parts = []
                max_size = 0.0
                for sp in line.get("spans", []):
                    txt = sp.get("text", "").strip()
                    if not txt:
                        continue
                    # Skip vertical arXiv sidebar stamp
                    if "arxiv:" in txt.lower() and sp["bbox"][0] < 40:
                        continue
                    line_text_parts.append(txt)
                    max_size = max(max_size, float(sp.get("size", 0.0)))
                joined = " ".join(line_text_parts).strip()
                if joined:
                    spans_info.append((y0, max_size, joined))

        if spans_info:
            top_spans = [s for s in spans_info if s[0] < 360 and len(s[2]) > 4]
            if top_spans:
                max_font = max(s[1] for s in top_spans)
                title_lines = [s[2] for s in top_spans if s[1] >= max_font * 0.88]
                title = " ".join(title_lines).strip()

                # Candidate author lines sit just below the title before "Abstract"
                title_end_y = max((s[0] for s in top_spans if s[1] >= max_font * 0.88), default=0.0)
                author_lines = [
                    s[2]
                    for s in spans_info
                    if title_end_y < s[0] < title_end_y + 130
                    and "abstract" not in s[2].lower()
                    and not s[2].lower().startswith(("1.", "keywords", "index terms"))
                ]
                if author_lines:
                    authors = ", ".join(author_lines[:3])

        # Extract Abstract block from Page 1 plain sorted text
        p1_text = page1.get_text("text", sort=True) or ""
        abs_match = re.search(
            r"(?is)\babstract\b[\s:\-\u2014]*\n*(.*?)(?=\n\s*(?:1\.?\s*introduction|keywords|index\s+terms)\b|\Z)",
            p1_text,
        )
        if abs_match:
            abstract = self.clean_text(abs_match.group(1))[:1800]
        elif p1_text:
            abstract = self.clean_text(p1_text)[:900]

        clean_fallback = re.sub(r"^user_upload_\d+_", "", fallback_name).replace(".pdf", "").replace("_", " ").strip()
        return {
            "title": title or clean_fallback or "Uploaded Research Document",
            "authors": authors or "Authors not specified in PDF header",
            "abstract": abstract,
        }

    def _split_into_chunks(
        self,
        text: str,
        paper_id: str,
        doc_hash: str,
        page_number: int,
        section_name: str,
        start_idx: int,
        is_uploaded: bool,
    ) -> List[Dict[str, Any]]:
        """Splits page text into overlapping sentence-aware chunks with full provenance metadata."""
        if not text:
            return []
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: List[Dict[str, Any]] = []
        buf = ""
        idx = start_idx

        for sent in sentences:
            if len(buf) + len(sent) + 1 <= self.chunk_size:
                buf = f"{buf} {sent}".strip()
            else:
                if buf:
                    chunks.append(
                        self._make_chunk_dict(
                            paper_id, doc_hash, page_number, section_name, idx, buf, is_uploaded
                        )
                    )
                    idx += 1
                    overlap_tail = buf[-self.chunk_overlap :] if len(buf) > self.chunk_overlap else ""
                    buf = f"{overlap_tail} {sent}".strip()
                else:
                    # Single long sentence fallback
                    for pos in range(0, len(sent), self.chunk_size):
                        piece = sent[pos : pos + self.chunk_size].strip()
                        if piece:
                            chunks.append(
                                self._make_chunk_dict(
                                    paper_id, doc_hash, page_number, section_name, idx, piece, is_uploaded
                                )
                            )
                            idx += 1
                    buf = ""

        if buf:
            chunks.append(
                self._make_chunk_dict(
                    paper_id, doc_hash, page_number, section_name, idx, buf, is_uploaded
                )
            )
        return chunks

    @staticmethod
    def _make_chunk_dict(
        paper_id: str,
        doc_hash: str,
        page_number: int,
        section_name: str,
        idx: int,
        text: str,
        is_uploaded: bool,
    ) -> Dict[str, Any]:
        """Creates a standardized provenance-tracked chunk record."""
        record = {
            "paper_id": paper_id,
            "arxiv_id": None if is_uploaded else paper_id,
            "upload_id": paper_id if is_uploaded else None,
            "document_hash": doc_hash,
            "page_number": page_number,
            "section_name": section_name,
            "chunk_id": f"{paper_id}_p{page_number}_c{idx}",
            "text": text,
            "source_type": "pdf_fulltext",
        }
        return record

    def extract_document(self, pdf_path: Path, paper_id: str) -> Dict[str, Any]:
        """
        Extracts metadata, section-tagged page text, and chunks from a local PDF.
        Uses SHA-256 disk caching so identical PDFs are never re-parsed unnecessarily.
        """
        if not pdf_path.exists():
            return {"success": False, "error": f"PDF file not found: {pdf_path}"}

        doc_hash = self.compute_pdf_hash(pdf_path)
        cache_file = config.UPLOADS_DIR / f".cache_{doc_hash[:16]}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as cf:
                    cached = json.load(cf)
                # Update chunk paper_id cleanly if invoked under an alias
                for ch in cached.get("chunks", []):
                    ch["paper_id"] = paper_id
                cached["paper_id"] = paper_id
                cached["from_cache"] = True
                return cached
            except Exception:
                pass

        is_uploaded = paper_id.startswith("upload_")
        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            return {"success": False, "error": f"Corrupted or unreadable PDF: {exc}"}

        try:
            if len(doc) == 0:
                return {"success": False, "error": "Uploaded PDF has 0 pages."}

            meta = self.extract_page1_metadata(doc, fallback_name=pdf_path.name)
            current_section = "Abstract"
            pages_summary: List[Dict[str, Any]] = []
            all_chunks: List[Dict[str, Any]] = []
            sections_found: List[str] = ["Abstract"]
            chunk_idx = 0

            for p_idx in range(len(doc)):
                page_num = p_idx + 1
                page = doc.load_page(p_idx)
                blocks = page.get_text("blocks", sort=True) or []
                page_lines: List[str] = []

                for blk in blocks:
                    blk_txt = (blk[4] or "").strip()
                    if not blk_txt:
                        continue
                    first_line = blk_txt.splitlines()[0].strip()
                    new_sec = self.detect_section(first_line, current_section)
                    if new_sec != current_section:
                        current_section = new_sec
                        if new_sec not in sections_found:
                            sections_found.append(new_sec)
                    page_lines.append(blk_txt)

                cleaned_page = self.clean_text("\n".join(page_lines))
                if not cleaned_page:
                    continue

                pages_summary.append({
                    "page_number": page_num,
                    "section_name": current_section,
                    "char_count": len(cleaned_page),
                })

                page_chunks = self._split_into_chunks(
                    text=cleaned_page,
                    paper_id=paper_id,
                    doc_hash=doc_hash,
                    page_number=page_num,
                    section_name=current_section,
                    start_idx=chunk_idx,
                    is_uploaded=is_uploaded,
                )
                all_chunks.extend(page_chunks)
                chunk_idx += len(page_chunks)

            result = {
                "success": True,
                "paper_id": paper_id,
                "document_hash": doc_hash,
                "total_pages": len(doc),
                "metadata": meta,
                "sections_found": sections_found,
                "pages": pages_summary,
                "chunks": all_chunks,
                "from_cache": False,
            }
            try:
                with open(cache_file, "w", encoding="utf-8") as cf:
                    json.dump(result, cf)
            except Exception:
                pass
            return result
        finally:
            doc.close()

    def process_arxiv_paper(self, arxiv_id: str) -> Dict[str, Any]:
        """Ensures an arXiv PDF is cached/downloaded and returns its extracted chunks."""
        clean = clean_arxiv_id(arxiv_id)
        dl = self.download_arxiv_pdf(clean)
        if not dl.get("success"):
            return dl
        return self.extract_document(Path(dl["file_path"]), paper_id=clean)


class UploadedPaperRegistry:
    """Manages persistent metadata for user-uploaded PDFs in `data/uploads/`."""

    def __init__(self, registry_path: Optional[Path] = None):
        self.registry_path = registry_path or config.UPLOAD_REGISTRY_PATH
        self._papers: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.registry_path.exists():
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                # Repair legacy upload file paths after folder reorganization
                for pid, rec in raw.items():
                    fp = rec.get("file_path", "")
                    if fp and not Path(fp).exists():
                        candidate = config.UPLOADS_DIR / Path(fp).name
                        if candidate.exists():
                            rec["file_path"] = str(candidate)
                    self._papers[pid] = rec
            except Exception:
                self._papers = {}

    def _save(self) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self._papers, f, indent=2, ensure_ascii=False)

    def register_upload(self, pdf_path: Path, original_filename: str) -> Dict[str, Any]:
        """Validates, extracts, caches, and registers an uploaded PDF document."""
        doc_hash = PDFProcessor.compute_pdf_hash(pdf_path)
        upload_id = f"upload_{doc_hash[:10]}"

        ext = pdf_processor.extract_document(pdf_path, paper_id=upload_id)
        if not ext.get("success"):
            raise ValueError(ext.get("error", "Failed to parse uploaded PDF."))

        meta = ext["metadata"]
        pub_year = str(time.localtime().tm_year)
        record = {
            "id": upload_id,
            "clean_id": upload_id,
            "upload_id": upload_id,
            "title": meta["title"],
            "original_filename": original_filename,
            "authors": meta["authors"],
            "publication_date": pub_year,
            "publication_year": pub_year,
            "category": "Uploaded Research Paper",
            "category_code": "uploaded",
            "abstract": meta["abstract"],
            "total_pages": ext["total_pages"],
            "sections_found": ext["sections_found"],
            "document_hash": doc_hash,
            "file_path": str(pdf_path),
            "is_uploaded": True,
            "uploaded_at": time.time(),
        }
        self._papers[upload_id] = record
        self._save()
        return record

    def get_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        clean = (paper_id or "").strip()
        return self._papers.get(clean)

    def list_papers(self) -> List[Dict[str, Any]]:
        return list(self._papers.values())

    def remove_paper(self, paper_id: str) -> None:
        if (paper_id or "").strip() in self._papers:
            self._papers.pop(paper_id.strip(), None)
            self._save()


pdf_processor = PDFProcessor()
uploaded_paper_registry = UploadedPaperRegistry()
