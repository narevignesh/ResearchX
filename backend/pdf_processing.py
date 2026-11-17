import re
import hashlib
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
