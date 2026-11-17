import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Optional
import httpx
import requests

import config

class ArxivService:
    """
    Manages interaction with the arXiv export API, metadata extraction,
    PDF downloading, caching, and rate limiting.
    """
    ARXIV_API_BASE = "http://export.arxiv.org/api/query"
    ARXIV_PDF_BASE = "https://arxiv.org/pdf"
    ARXIV_ABS_BASE = "https://arxiv.org/abs"
    
    HEADERS = {
        "User-Agent": "ResearchX-Autonomous-Assistant/1.0 (academic research literature analyzer; mailto:contact@researchx.ai)"
    }

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or config.UPLOADS_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_request_time = 0.0
        self.min_interval = 3.0  # Respect arXiv 3-second request policy

    @staticmethod
    def clean_id(arxiv_id: str) -> str:
        """Strips 'arXiv:' prefixes, 'abs-' prefixes, version suffixes if needed, and whitespace."""
        clean = re.sub(r"^arxiv:\s*", "", arxiv_id.strip(), flags=re.IGNORECASE)
        if clean.startswith("abs-"):
            clean = clean[4:]
        return clean

    @staticmethod
    def validate_id(arxiv_id: str) -> bool:
        clean = ArxivService.clean_id(arxiv_id)
        # Modern: YYMM.NNNNN(vN)? or Legacy: arch-ive/YYMMNNN
        modern = r"^\d{4}\.\d{4,5}(v\d+)?$"
        legacy = r"^[a-zA-Z\-]+(\.[a-zA-Z\-]+)?/\d{7}(v\d+)?$"
        return bool(re.match(modern, clean) or re.match(legacy, clean))

    def get_cached_pdf_path(self, arxiv_id: str) -> Optional[Path]:
        clean = self.clean_id(arxiv_id).replace("/", "_")
        pdf_path = self.cache_dir / f"{clean}.pdf"
        if pdf_path.exists() and pdf_path.stat().st_size > 1024:  # At least 1KB
            return pdf_path
        return None

    def fetch_metadata(self, arxiv_id: str) -> Dict[str, Any]:
        """Fetches authoritative metadata from arXiv Atom API."""
        clean = self.clean_id(arxiv_id)
        if not self.validate_id(clean):
            return {"error": f"Invalid arXiv identifier format: '{arxiv_id}'"}

        self._respect_rate_limit()

        params = {"id_list": clean}
        try:
            resp = requests.get(self.ARXIV_API_BASE, params=params, headers=self.HEADERS, timeout=10.0)
            if resp.status_code != 200:
                return {"error": f"arXiv API error (HTTP {resp.status_code})"}

            # Parse XML Atom response
            root = ET.fromstring(resp.content)
            # Atom namespace
            ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
            
            entry = root.find("atom:entry", ns)
            if entry is None or entry.find("atom:title", ns) is None:
                return {"error": f"Paper '{clean}' not found on arXiv"}

            title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
            summary = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
            published = entry.find("atom:published", ns).text[:10] if entry.find("atom:published", ns) is not None else ""
            updated = entry.find("atom:updated", ns).text[:10] if entry.find("atom:updated", ns) is not None else published

            authors = []
            for author_node in entry.findall("atom:author", ns):
                name_node = author_node.find("atom:name", ns)
                if name_node is not None and name_node.text:
                    authors.append(name_node.text.strip())

            categories = []
            primary_cat_node = entry.find("arxiv:primary_category", ns)
            primary_cat = primary_cat_node.attrib.get("term", "") if primary_cat_node is not None else ""
            for cat in entry.findall("atom:category", ns):
                term = cat.attrib.get("term")
                if term and term not in categories:
                    categories.append(term)

            pdf_link = f"{self.ARXIV_PDF_BASE}/{clean}.pdf"
            abs_link = f"{self.ARXIV_ABS_BASE}/{clean}"

            return {
                "id": clean,
                "title": title,
                "abstract": summary,
                "authors": ", ".join(authors),
                "first_author": authors[0] if authors else "Unknown",
                "categories": " ".join(categories) or primary_cat,
                "category_code": primary_cat or (categories[0] if categories else ""),
                "publication_date": published,
                "updated_date": updated,
                "arxiv_abstract_url": abs_link,
                "arxiv_pdf_url": pdf_link,
                "source": "arXiv Official API"
            }
        except Exception as e:
            return {"error": f"Failed to retrieve arXiv metadata: {str(e)}"}

    def download_pdf(self, arxiv_id: str, force_redownload: bool = False) -> Dict[str, Any]:
        """
        Downloads the original PDF from arXiv and stores it in cache.
        Prevents duplicate downloads and handles HTTP/network errors gracefully.
        """
        clean = self.clean_id(arxiv_id)
        if not self.validate_id(clean):
            return {
                "success": False,
                "arxiv_id": clean,
                "error": f"Invalid arXiv identifier format: '{arxiv_id}'"
            }

        cached_path = self.get_cached_pdf_path(clean)
        if cached_path and not force_redownload:
            return {
                "success": True,
                "arxiv_id": clean,
                "status": "cached",
                "file_path": str(cached_path),
                "file_size_bytes": cached_path.stat().st_size,
                "message": f"PDF retrieved from local cache ({round(cached_path.stat().st_size / 1024, 1)} KB)"
            }

        pdf_url = f"{self.ARXIV_PDF_BASE}/{clean}.pdf"
        target_path = self.cache_dir / f"{clean.replace('/', '_')}.pdf"

        self._respect_rate_limit()

        try:
            start_time = time.time()
            # Follow redirects as arXiv often redirects /pdf/id to /pdf/id.pdf
            resp = requests.get(pdf_url, headers=self.HEADERS, timeout=3.5, stream=True)
            
            if resp.status_code == 404:
                return {
                    "success": False,
                    "arxiv_id": clean,
                    "error": f"PDF not found on arXiv (HTTP 404) at {pdf_url}"
                }
            elif resp.status_code != 200:
                return {
                    "success": False,
                    "arxiv_id": clean,
                    "error": f"arXiv PDF download failed with HTTP status {resp.status_code}"
                }

            # Check content type or size
            content_type = resp.headers.get("content-type", "").lower()
            if "html" in content_type:
                return {
                    "success": False,
                    "arxiv_id": clean,
                    "error": "arXiv returned HTML instead of a PDF document (likely rate-limited or blocked)"
                }

            with open(target_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=32768):
                    if chunk:
                        f.write(chunk)

            file_size = target_path.stat().st_size
            if file_size < 1024:
                target_path.unlink(missing_ok=True)
                return {
                    "success": False,
                    "arxiv_id": clean,
                    "error": "Downloaded PDF was corrupted or smaller than 1 KB."
                }

            elapsed = round(time.time() - start_time, 2)
            return {
                "success": True,
                "arxiv_id": clean,
                "status": "downloaded",
                "file_path": str(target_path),
                "file_size_bytes": file_size,
                "download_time_seconds": elapsed,
                "message": f"Successfully downloaded PDF ({round(file_size / (1024*1024), 2)} MB in {elapsed}s)"
            }

        except requests.exceptions.Timeout:
            return {
                "success": False,
                "arxiv_id": clean,
                "error": "Connection timed out while downloading PDF from arXiv."
            }
        except requests.exceptions.RequestException as e:
            return {
                "success": False,
                "arxiv_id": clean,
                "error": f"Network exception during PDF download: {str(e)}"
            }
        except Exception as e:
            return {
                "success": False,
                "arxiv_id": clean,
                "error": f"Unexpected error during PDF download: {str(e)}"
            }

    def _respect_rate_limit(self):
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request_time = time.time()

# Singleton instance
arxiv_service = ArxivService()
