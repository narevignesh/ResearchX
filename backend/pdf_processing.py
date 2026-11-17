import re
import hashlib
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pymupdf

import config
from backend.arxiv import arxiv_service

SECTION_PATTERNS = [
    (r"(?i)\b(abstract)\b", "Abstract"),
    (r"(?i)\b(1\.?\s*introduction|introduction)\b", "Introduction"),
    (r"(?i)\b(\d\.?\s*related\s+work|background|prior\s+work)\b", "Related Work"),
    (r"(?i)\b(\d\.?\s*method|methodology|proposed\s+method|architecture|model|formulation)\b", "Methodology"),
    (r"(?i)\b(\d\.?\s*experiment|experimental\s+setup|evaluation|implementation\s+details)\b", "Experiments"),
    (r"(?i)\b(\d\.?\s*results?|empirical\s+results?|findings)\b", "Results"),
    (r"(?i)\b(\d\.?\s*discussion|ablation\s+study|analysis)\b", "Discussion"),
    (r"(?i)\b(\d\.?\s*conclusion|concluding\s+remarks|summary)\b", "Conclusion"),
    (r"(?i)\b(\d\.?\s*limitations?|future\s+work|future\s+directions?)\b", "Limitations & Future Work"),
    (r"(?i)\b(references|bibliography)\b", "References")
]

class PDFProcessor:
    """
    Scientific PDF Parser and Multi-Granularity Chunking Engine.
    - Two-column layout sorting via PyMuPDF blocks.
    - Academic section tracking and heading classification.
    - Standard sentence-aware chunking (600-800 chars).
    - Hierarchical Parent-Child chunking (Parents: 900-1400 chars; Children: 200-300 chars).
    - SHA-256 PDF integrity hashing for anti-contamination.
    """
    def __init__(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

    @staticmethod
    def compute_pdf_hash(pdf_path: Path) -> str:
        """Computes SHA-256 hash of PDF binary for document version verification."""
        sha = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            while chunk := f.read(65536):
                sha.update(chunk)
        return sha.hexdigest()

    def clean_extracted_text(self, text: str) -> str:
        """Removes hyphenated line-breaks, extra whitespace, and control chars."""
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def identify_section(self, line: str, current_section: str) -> str:
        """Checks if a short text line matches a standard research paper section heading."""
        clean_line = line.strip()
        if len(clean_line) > 60 or len(clean_line) < 3:
            return current_section

        for pattern, section_name in SECTION_PATTERNS:
            if re.search(pattern, clean_line):
                return section_name
        return current_section

    def extract_document(self, pdf_path: Path, paper_id: str) -> Dict[str, Any]:
        """
        Parses PDF, extracts text using sorted block layout, tracks sections,
        and generates both standard chunks and parent-child chunk hierarchies.
        """
        if not pdf_path.exists():
            return {
                "success": False,
                "error": f"PDF file does not exist at {pdf_path}",
                "paper_id": paper_id
            }

        pdf_hash = self.compute_pdf_hash(pdf_path)

        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to open PDF (corrupted or unreadable format): {str(e)}",
                "paper_id": paper_id
            }

        total_pages = len(doc)
        if total_pages == 0:
            doc.close()
            return {
                "success": False,
                "error": "PDF document contains 0 pages (empty file).",
                "paper_id": paper_id
            }

        pages_data = []
        full_text_chars = 0
        current_section = "Abstract"
        raw_chunks = []
        parent_chunks = []
        child_chunks = []
        
        chunk_counter = 0
        parent_counter = 0
        child_counter = 0

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            page = doc.load_page(page_idx)
            
            # Use sorted blocks (sort=True) for correct two-column academic reading order
            blocks = page.get_text("blocks", sort=True) or []
            page_text_blocks = []

            for b in blocks:
                # b: (x0, y0, x1, y1, text, block_no, block_type)
                b_text = b[4].strip()
                if not b_text:
                    continue
                
                # Check for section headers inside block
                for line in b_text.split("\n"):
                    l_strip = line.strip()
                    if l_strip:
                        current_section = self.identify_section(l_strip, current_section)

                clean_b_text = self.clean_extracted_text(b_text)
                if len(clean_b_text) > 10:
                    page_text_blocks.append(clean_b_text)

            page_full_text = "\n\n".join(page_text_blocks)
            full_text_chars += len(page_full_text)

            pages_data.append({
                "page_number": page_num,
                "section": current_section,
                "char_count": len(page_full_text),
                "text": page_full_text
            })

            # 1. Standard sentence-aware chunking (600-800 chars)
            page_chunks = self._chunk_page_text(
                page_full_text, 
                paper_id=paper_id, 
                page_number=page_num, 
                section=current_section,
                start_chunk_idx=chunk_counter,
                pdf_hash=pdf_hash
            )
            raw_chunks.extend(page_chunks)
            chunk_counter += len(page_chunks)

            # 2. Parent-Child Chunking
            # Parents: 1000-1400 chars (broad academic context)
            # Children: 200-300 chars (granular precision retrieval targeting)
            p_chunks, c_chunks = self._create_parent_child_chunks(
                page_full_text,
                paper_id=paper_id,
                page_number=page_num,
                section=current_section,
                start_parent_idx=parent_counter,
                start_child_idx=child_counter,
                pdf_hash=pdf_hash
            )
            parent_chunks.extend(p_chunks)
            child_chunks.extend(c_chunks)
            parent_counter += len(p_chunks)
            child_counter += len(c_chunks)

        metadata = self.extract_metadata(doc, pages_data, pdf_path.name)
        tables = self.extract_tables_and_captions(doc)
        doc.close()

        is_scanned = full_text_chars < (total_pages * 50)
        warning = "Document appears to be scanned or contains little selectable text." if is_scanned else None

        return {
            "success": True,
            "paper_id": paper_id,
            "file_name": pdf_path.name,
            "pdf_hash": pdf_hash,
            "total_pages": total_pages,
            "total_characters": full_text_chars,
            "total_chunks": len(raw_chunks),
            "total_parent_chunks": len(parent_chunks),
            "total_child_chunks": len(child_chunks),
            "is_scanned_warning": warning,
            "metadata": metadata,
            "tables": tables,
            "pages": pages_data,
            "chunks": raw_chunks,
            "parent_chunks": parent_chunks,
            "child_chunks": child_chunks
        }

    def _chunk_page_text(
        self, 
        text: str, 
        paper_id: str, 
        page_number: int, 
        section: str, 
        start_chunk_idx: int,
        pdf_hash: str = ""
    ) -> List[Dict[str, Any]]:
        """Splits page text into overlapping chunks respecting sentence boundaries."""
        if not text:
            return []

        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks = []
        current_chunk_sentences = []
        current_length = 0
        local_idx = start_chunk_idx

        for sent in sentences:
            sent_len = len(sent)
            if current_length + sent_len > self.chunk_size and current_chunk_sentences:
                chunk_str = " ".join(current_chunk_sentences).strip()
                if len(chunk_str) >= 40:
                    chunks.append({
                        "paper_id": paper_id,
                        "document_id": f"doc_{paper_id}",
                        "pdf_hash": pdf_hash,
                        "chunk_id": f"{paper_id}_p{page_number}_c{local_idx}",
                        "page_number": page_number,
                        "section_title": section,
                        "chunk_text": chunk_str,
                        "char_count": len(chunk_str)
                    })
                    local_idx += 1

                overlap_sents = []
                overlap_len = 0
                for s in reversed(current_chunk_sentences):
                    if overlap_len + len(s) <= self.chunk_overlap:
                        overlap_sents.insert(0, s)
                        overlap_len += len(s)
                    else:
                        break
                current_chunk_sentences = overlap_sents + [sent]
                current_length = overlap_len + sent_len
            else:
                current_chunk_sentences.append(sent)
                current_length += sent_len

        if current_chunk_sentences:
            chunk_str = " ".join(current_chunk_sentences).strip()
            if len(chunk_str) >= 40:
                chunks.append({
                    "paper_id": paper_id,
                    "document_id": f"doc_{paper_id}",
                    "pdf_hash": pdf_hash,
                    "chunk_id": f"{paper_id}_p{page_number}_c{local_idx}",
                    "page_number": page_number,
                    "section_title": section,
                    "chunk_text": chunk_str,
                    "char_count": len(chunk_str)
                })

        return chunks

    def _create_parent_child_chunks(
        self,
        text: str,
        paper_id: str,
        page_number: int,
        section: str,
        start_parent_idx: int,
        start_child_idx: int,
        pdf_hash: str = ""
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Creates hierarchical Parent-Child chunks:
        - Parent chunks: 1100 chars (broad context for LLM generation)
        - Child chunks: 250 chars (focused granularity for high-precision retrieval)
        """
        if not text:
            return [], []

        sentences = re.split(r"(?<=[.!?])\s+", text)
        parents = []
        children = []
        p_idx = start_parent_idx
        c_idx = start_child_idx

        # Generate Parents
        parent_size = 1100
        parent_overlap = 150
        curr_parent_sents = []
        curr_len = 0

        for sent in sentences:
            if curr_len + len(sent) > parent_size and curr_parent_sents:
                p_text = " ".join(curr_parent_sents).strip()
                p_id = f"{paper_id}_p{page_number}_par{p_idx}"
                parent_obj = {
                    "parent_id": p_id,
                    "paper_id": paper_id,
                    "pdf_hash": pdf_hash,
                    "page_number": page_number,
                    "section_title": section,
                    "chunk_text": p_text,
                    "char_count": len(p_text)
                }
                parents.append(parent_obj)

                # Divide this parent into small child chunks (250 chars)
                c_sents = []
                c_len = 0
                for cs in curr_parent_sents:
                    if c_len + len(cs) > 250 and c_sents:
                        child_text = " ".join(c_sents).strip()
                        children.append({
                            "chunk_id": f"{paper_id}_p{page_number}_ch{c_idx}",
                            "parent_id": p_id,
                            "paper_id": paper_id,
                            "pdf_hash": pdf_hash,
                            "page_number": page_number,
                            "section_title": section,
                            "chunk_text": child_text,
                            "parent_text": p_text
                        })
                        c_idx += 1
                        c_sents = [cs]
                        c_len = len(cs)
                    else:
                        c_sents.append(cs)
                        c_len += len(cs)

                if c_sents:
                    children.append({
                        "chunk_id": f"{paper_id}_p{page_number}_ch{c_idx}",
                        "parent_id": p_id,
                        "paper_id": paper_id,
                        "pdf_hash": pdf_hash,
                        "page_number": page_number,
                        "section_title": section,
                        "chunk_text": " ".join(c_sents).strip(),
                        "parent_text": p_text
                    })
                    c_idx += 1

                p_idx += 1
                curr_parent_sents = [sent]
                curr_len = len(sent)
            else:
                curr_parent_sents.append(sent)
                curr_len += len(sent)

        # Remaining parent
        if curr_parent_sents:
            p_text = " ".join(curr_parent_sents).strip()
            p_id = f"{paper_id}_p{page_number}_par{p_idx}"
            parents.append({
                "parent_id": p_id,
                "paper_id": paper_id,
                "pdf_hash": pdf_hash,
                "page_number": page_number,
                "section_title": section,
                "chunk_text": p_text,
                "char_count": len(p_text)
            })
            children.append({
                "chunk_id": f"{paper_id}_p{page_number}_ch{c_idx}",
                "parent_id": p_id,
                "paper_id": paper_id,
                "pdf_hash": pdf_hash,
                "page_number": page_number,
                "section_title": section,
                "chunk_text": p_text[:250],
                "parent_text": p_text
            })

        return parents, children

    def extract_tables_and_captions(self, doc_or_path: Any) -> Dict[str, Any]:
        """Extracts detected tables and table/figure captions across all pages."""
        should_close = False
        if isinstance(doc_or_path, (str, Path)):
            doc = pymupdf.open(str(doc_or_path))
            should_close = True
        else:
            doc = doc_or_path

        extracted_tables = []
        extracted_captions = []
        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                
                # 1. PyMuPDF built-in table finder
                try:
                    table_finder = page.find_tables()
                    if table_finder and table_finder.tables:
                        for t_idx, tab in enumerate(table_finder.tables):
                            extracted_tables.append({
                                "page_number": page_num,
                                "table_index": t_idx + 1,
                                "bbox": list(tab.bbox),
                                "row_count": tab.row_count,
                                "col_count": tab.col_count,
                                "headers": tab.header.names if tab.header else [],
                                "extract": tab.extract()[:8]
                            })
                except Exception:
                    pass

                # 2. Text caption detection for tables and figures
                text = page.get_text("text") or ""
                captions = re.findall(r"(?i)\b((?:Table|Figure|Fig\.)\s+\d+[:.]?\s*[^\n]+)", text)
                for cap in captions[:5]:
                    extracted_captions.append({
                        "page_number": page_num,
                        "caption": cap.strip()
                    })
        finally:
            if should_close:
                doc.close()

        return {"tables": extracted_tables, "captions": extracted_captions}

    def extract_metadata(
        self, 
        doc_or_path: Any, 
        pages_data: Optional[List[Dict[str, Any]]] = None, 
        raw_filename: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extracts title, authors, affiliations, abstract, keywords, and section mapping.
        Accepts either a pymupdf.Document or a Path/str to the PDF file.
        """
        should_close = False
        if isinstance(doc_or_path, (str, Path)):
            pdf_path = Path(doc_or_path)
            doc = pymupdf.open(str(pdf_path))
            should_close = True
            if raw_filename is None:
                raw_filename = pdf_path.name
        else:
            doc = doc_or_path
            if raw_filename is None:
                raw_filename = getattr(doc, "name", "uploaded_document.pdf")

        if pages_data is None:
            pages_data = []
            for i, page in enumerate(doc):
                pages_data.append({"page_number": i + 1, "text": page.get_text("text") or ""})

        fallback_title = raw_filename.replace(".pdf", "").replace("_", " ").replace("-", " ")
        if fallback_title.lower().startswith("user upload "):
            fallback_title = re.sub(r"(?i)^user upload \d+ ", "", fallback_title)
        fallback_title = fallback_title.title()

        title = ""
        authors = ""
        abstract = ""
        keywords: List[str] = []
        extracted_sections: Dict[str, str] = {}

        if len(doc) > 0:
            page0 = doc[0]
            
            # --- 1. Title Extraction via Font Size Analysis ---
            try:
                blocks_dict = page0.get_text("dict").get("blocks", [])
                spans = []
                for b in blocks_dict:
                    if "lines" in b:
                        for l in b["lines"]:
                            line_spans = []
                            for s in l["spans"]:
                                t = s["text"].strip()
                                if t:
                                    line_spans.append((s["size"], t))
                            if line_spans:
                                spans.append(line_spans)

                valid_spans = []
                for line in spans:
                    line_text = " ".join(t for _, t in line).strip()
                    if (
                        re.search(r"(?i)arxiv:\d+\.\d+", line_text)
                        or "permission to" in line_text.lower()
                        or "rights reserved" in line_text.lower()
                        or "all rights" in line_text.lower()
                    ):
                        continue
                    max_size = max(s[0] for s in line)
                    if len(line_text) >= 4:
                        valid_spans.append((max_size, line_text))

                if valid_spans:
                    valid_spans.sort(key=lambda x: x[0], reverse=True)
                    top_cand = valid_spans[0][1]
                    if len(valid_spans) > 1 and abs(valid_spans[0][0] - valid_spans[1][0]) < 1.0:
                        top_cand = f"{valid_spans[0][1]} {valid_spans[1][1]}"
                    title = top_cand
            except Exception:
                pass

            if not title:
                doc_title = doc.metadata.get("title", "").strip() if doc.metadata else ""
                if doc_title and len(doc_title) > 5 and not doc_title.lower().endswith(".pdf"):
                    title = doc_title
                else:
                    title = fallback_title

            # --- 2. Abstract Extraction ---
            text_p0 = page0.get_text("text") or ""
            text_p1 = doc[1].get_text("text") if len(doc) > 1 else ""
            combined_header_text = text_p0 + "\n\n" + text_p1

            abs_match = re.search(
                r"(?i)\babstract\b[\s:—\-]*(.*?)(?=\b(?:1\.?\s*)?introduction\b|\bkeywords\b|\bindex terms\b|\Z)",
                combined_header_text,
                re.DOTALL
            )
            if abs_match:
                abs_raw = abs_match.group(1).strip()
                abs_clean = re.sub(r"\s+", " ", abs_raw)
                abstract = abs_clean[:2000]

            if not abstract and len(pages_data) > 0:
                first_text = pages_data[0]["text"]
                abstract = first_text[:800]

            # --- 3. Author Extraction ---
            try:
                title_clean = title.split(":")[0].strip()
                title_pos = text_p0.find(title_clean)
                abs_pos = re.search(r"(?i)\babstract\b", text_p0)
                if title_pos != -1 and abs_pos:
                    sub = text_p0[title_pos + len(title_clean):abs_pos.start()].strip()
                    lines = [l.strip() for l in sub.split("\n") if l.strip()]
                    author_lines = [
                        l for l in lines 
                        if "@" not in l 
                        and not any(w in l.lower() for w in ["university", "department", "institute", "laboratory", "center", "school", "college", "corporation", "inc.", "llc", "ltd"])
                    ]
                    if author_lines:
                        authors = ", ".join(author_lines[:5])
            except Exception:
                pass

            if not authors:
                doc_author = doc.metadata.get("author", "").strip() if doc.metadata else ""
                authors = doc_author if doc_author else "Authors not reported in document header"

            # --- 4. Keywords Extraction ---
            kw_match = re.search(
                r"(?i)\b(?:keywords|index\s+terms)\b[\s:—\-]*(.*?)(?=\n\n|\b(?:1\.?\s*)?introduction\b|\Z)",
                combined_header_text,
                re.DOTALL
            )
            if kw_match:
                raw_kw = kw_match.group(1).strip()
                raw_kw = re.sub(r"\s+", " ", raw_kw)
                keywords = [k.strip() for k in re.split(r"[,;•\n]", raw_kw) if len(k.strip()) >= 2][:10]

        # --- 5. Aggregated Section Text ---
        for p in pages_data:
            sec_name = p.get("section", "General")
            if sec_name not in extracted_sections:
                extracted_sections[sec_name] = []
            extracted_sections[sec_name].append(p["text"])

        section_map = {k: "\n\n".join(v) for k, v in extracted_sections.items()}

        result = {
            "title": title.strip(),
            "authors": authors.strip(),
            "abstract": abstract.strip(),
            "keywords": keywords,
            "sections": section_map
        }
        if should_close:
            try:
                doc.close()
            except Exception:
                pass
        return result

    def process_arxiv_paper(self, arxiv_id: str) -> Dict[str, Any]:
        """
        High-level wrapper: checks cache / downloads PDF from arXiv,
        then extracts and chunks the document.
        """
        dl_res = arxiv_service.download_pdf(arxiv_id)
        if not dl_res.get("success"):
            return dl_res

        pdf_path = Path(dl_res["file_path"])
        extract_res = self.extract_document(pdf_path, paper_id=arxiv_id)
        extract_res["download_status"] = dl_res.get("status")
        extract_res["file_size_bytes"] = dl_res.get("file_size_bytes")
        return extract_res

# Singleton instance
pdf_processor = PDFProcessor()


class UploadedPaperRegistry:
    """
    Registry for managing user-uploaded research papers.
    Preserves document identity, extracted metadata, section breakdowns,
    and chunk references across sessions.
    """
    def __init__(self, registry_file: Optional[Path] = None):
        self.registry_file = registry_file or (config.UPLOADS_DIR / "uploaded_papers_registry.json")
        self._papers: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if self.registry_file.exists():
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    self._papers = json.load(f)
            except Exception:
                self._papers = {}

    def _save(self):
        try:
            with open(self.registry_file, "w", encoding="utf-8") as f:
                json.dump(self._papers, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[UploadedPaperRegistry Warning] Failed to save registry: {e}")

    def register_paper(self, pdf_path: Any, original_filename: Optional[str] = None) -> Dict[str, Any]:
        """
        Extracts, registers, and stores metadata for an uploaded PDF.
        Supports both a file path and a pre-extracted metadata dictionary.
        Assigns a persistent unique paper_id (e.g. upload_1794586850).
        """
        if isinstance(pdf_path, dict):
            meta_dict = pdf_path
            path_val = Path(meta_dict.get("file_path") or config.UPLOADS_DIR / "sample.pdf")
            orig_name = original_filename or meta_dict.get("filename") or path_val.name
            sha = meta_dict.get("pdf_hash") or (PDFProcessor.compute_pdf_hash(path_val) if path_val.exists() else "a1b2c3d4e5f6")
            paper_id = meta_dict.get("id") or f"upload_{sha[:10]}"
            pub_year = str(time.localtime().tm_year)

            record = {
                "id": paper_id,
                "clean_id": paper_id,
                "title": meta_dict.get("title") or orig_name.replace(".pdf", "").replace("_", " ").title(),
                "original_filename": orig_name,
                "authors": meta_dict.get("authors") or "Authors not reported in document header",
                "first_author": (meta_dict.get("authors") or "Unknown").split(",")[0].strip(),
                "published_date": pub_year,
                "publication_date": pub_year,
                "category": "Uploaded Research Paper",
                "category_code": "uploaded",
                "categories": "uploaded",
                "abstract": meta_dict.get("abstract") or "",
                "summary": meta_dict.get("abstract") or "",
                "word_count": len(meta_dict.get("abstract", "")) // 5,
                "total_pages": meta_dict.get("total_pages", 1),
                "pdf_hash": sha,
                "file_path": str(path_val),
                "uploaded_at": time.time(),
                "is_uploaded": True,
                "tables": meta_dict.get("tables", []),
                "captions": meta_dict.get("captions", [])
            }
            self._papers[paper_id] = record
            self._save()
            return record

        path_val = Path(pdf_path)
        orig_name = original_filename or path_val.name
        sha = PDFProcessor.compute_pdf_hash(path_val)
        paper_id = f"upload_{sha[:10]}"

        if paper_id in self._papers and Path(self._papers[paper_id].get("file_path", "")).exists():
            return self._papers[paper_id]

        ext_res = pdf_processor.extract_document(path_val, paper_id=paper_id)
        if not ext_res.get("success"):
            raise ValueError(f"Failed to process PDF: {ext_res.get('error', 'Unknown extraction error')}")

        meta = ext_res.get("metadata", {})
        title = meta.get("title") or orig_name.replace(".pdf", "").replace("_", " ").title()
        authors = meta.get("authors") or "Authors not reported in document header"
        abstract = meta.get("abstract") or (ext_res["pages"][0]["text"][:600] if ext_res.get("pages") else "")
        keywords = meta.get("keywords") or []

        pub_year = str(time.localtime().tm_year)

        record = {
            "id": paper_id,
            "clean_id": paper_id,
            "title": title,
            "original_filename": orig_name,
            "authors": authors,
            "first_author": authors.split(",")[0].strip() if authors else "Unknown",
            "published_date": pub_year,
            "publication_date": pub_year,
            "category": "Uploaded Research Paper",
            "category_code": "uploaded",
            "categories": "uploaded",
            "abstract": abstract,
            "summary": abstract,
            "word_count": ext_res.get("total_characters", 0) // 5,
            "total_pages": ext_res.get("total_pages", 1),
            "pdf_hash": sha,
            "file_path": str(path_val),
            "uploaded_at": time.time(),
            "is_uploaded": True,
            "tables": ext_res.get("tables", []),
            "keywords": keywords
        }
        self._papers[paper_id] = record
        self._save()
        return record

    def get_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        clean = paper_id.strip()
        if clean in self._papers:
            return self._papers[clean]
        for pid, pdata in self._papers.items():
            if pid == clean or pdata.get("clean_id") == clean or pdata.get("original_filename") == clean:
                return pdata
        return None

    def list_papers(self) -> List[Dict[str, Any]]:
        return list(self._papers.values())

    def delete_paper(self, paper_id: str) -> bool:
        if paper_id in self._papers:
            del self._papers[paper_id]
            self._save()
            return True
        return False

uploaded_paper_registry = UploadedPaperRegistry()
