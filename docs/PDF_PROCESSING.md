# ResearchX PDF Processing & Document Ingestion

ResearchX uses PyMuPDF (`fitz`) to extract structured academic content from uploaded PDFs and cached arXiv documents.

---

## 1. Document Extraction Pipeline

```
           Uploaded PDF Document (<= 50 MB)
                         |
           Header Validation (Magic Bytes: %PDF-)
                         |
           PyMuPDF Text & Span Analysis (Page 1)
                         |
     +-------------------+-------------------+
     |                                       |
     v                                       v
Font Size Span Analysis              Table & Caption Extraction
- Ignore arXiv header stamps         - page.find_tables()
- Detect maximum font size span      - Regex caption matching:
- Extract Title & Authors              (Table \d+: ..., Figure \d+: ...)
- Extract Abstract & Headings
     |                                       |
     +-------------------+-------------------+
                         |
                         v
             UploadedPaperRegistry
     - Assign unique ID: upload_<md5_hash>
     - Persist metadata to uploaded_papers_registry.json
                         |
                         v
             DocumentChunkStore Ingestion
     - Parent Chunks (800 chars, 150 overlap)
     - Child Chunks (250 chars, 50 overlap)
     - Per-Paper FAISS (384-D) & BM25Okapi Indexes
```

---

## 2. Page 1 Font-Size Span Analysis

Standard PDF text extractors collapse all text lines into a flat string, frequently misidentifying arXiv headers (e.g., *"arXiv:2303.01234v1 [cs.CV] 2 Mar 2023"*) or running author affiliations as the paper title.

ResearchX solves this via font span introspection:
1. **Exclude Header Margins:** Text blocks occurring within the top 50 points of Page 1 are evaluated and discarded if they contain arXiv stamps, dates, or copyright lines.
2. **Title Detection:** The algorithm inspects the `size` attribute of every text span on Page 1. The span or consecutive cluster of spans possessing the maximum font size ($\ge 13.0\text{ pt}$) is identified as the document title.
3. **Authors Detection:** Spans situated between the title block and the abstract heading (or first occurrence of "Abstract") with font sizes between 8.5 pt and 12 pt are extracted as authors and affiliations.
4. **Abstract Detection:** Content following the "Abstract" heading until the first numbered section (e.g., "1. Introduction") is cleanly isolated as the abstract.

---

## 3. Table and Caption Extraction

- **Tables:** Extracted using `page.find_tables()`, converting cells to structured row dictionaries with header rows cleanly separated from data rows.
- **Captions:** Extracted using regular expressions matching academic patterns:
  - `^(?:Table|Tab\.)\s*(\d+)[:.]\s*(.*)`
  - `^(?:Figure|Fig\.)\s*(\d+)[:.]\s*(.*)`

---

## 4. UploadedPaperRegistry

All user-uploaded papers are tracked through `backend/pdf_processing.py::UploadedPaperRegistry`:
- **Identity:** Unique, stable MD5 hash of the file contents (`upload_<hash>`).
- **Persistence:** Metadata is saved to `uploads/uploaded_papers_registry.json`.
- **Isolation:** Uploaded papers are kept in an isolated registry and are seamlessly queried alongside the 287k arXiv corpus during combined synthesis.
