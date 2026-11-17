import sys
import unittest
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from backend.pdf_processing import pdf_processor, uploaded_paper_registry
from backend.rag_pipelines import rag_manager
from backend.research_analysis import research_analysis_service


class TestPDFUploadWorkflow(unittest.TestCase):
    """
    Validates Workflow A: Direct Uploaded PDF Analysis
    1. PyMuPDF metadata & table extraction (title, authors, abstract, tables)
    2. UploadedPaperRegistry registration
    3. DocumentChunkStore isolated indexing
    4. 19-Section Individual Summary generation
    5. Grounded Chatbot Q&A on the uploaded paper
    """
    @classmethod
    def setUpClass(cls):
        # Locate a sample PDF from arxiv_cache or generate a test PDF
        cached_pdfs = list((config.DATASET_DIR / "arxiv_cache").glob("*.pdf"))
        if cached_pdfs:
            cls.test_pdf = cached_pdfs[0]
        else:
            cls.test_pdf = config.UPLOADS_DIR / "sample_test_paper.pdf"
            if not cls.test_pdf.exists():
                import fitz
                doc = fitz.open()
                page = doc.new_page()
                page.insert_text((50, 80), "Deep Residual Learning for Scalable Neural Systems", fontsize=18)
                page.insert_text((50, 120), "Alex Mercer, Sarah Connor, David Bowman", fontsize=11)
                page.insert_text((50, 160), "Abstract\nWe present a residual learning framework to ease the training of networks that are substantially deeper than those used previously.", fontsize=10)
                page.insert_text((50, 220), "1. Introduction\nDeep convolutional neural networks have led to a series of breakthroughs for image classification.", fontsize=10)
                doc.save(str(cls.test_pdf))
                doc.close()

    def test_01_metadata_extraction(self):
        meta = pdf_processor.extract_metadata(self.test_pdf)
        self.assertIsNotNone(meta)
        self.assertTrue(len(meta.get("title", "")) > 5, "Title should be successfully extracted from PDF")
        self.assertTrue(len(meta.get("abstract", "")) > 10, "Abstract should be successfully extracted")
        
        tables_captions = pdf_processor.extract_tables_and_captions(self.test_pdf)
        self.assertIn("tables", tables_captions)
        self.assertIn("captions", tables_captions)

    def test_02_paper_registry(self):
        meta = pdf_processor.extract_metadata(self.test_pdf)
        meta["filename"] = self.test_pdf.name
        meta["file_path"] = str(self.test_pdf.resolve())
        record = uploaded_paper_registry.register_paper(meta)
        self.assertIsNotNone(record)
        self.assertTrue(record["id"].startswith("upload_"), "Uploaded paper ID must start with upload_")
        
        # Verify retrieval from registry
        retrieved = uploaded_paper_registry.get_paper(record["id"])
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["id"], record["id"])
        self.assertEqual(retrieved["title"], record["title"])

    def test_03_chunk_indexing_and_isolation(self):
        meta = pdf_processor.extract_metadata(self.test_pdf)
        meta["filename"] = self.test_pdf.name
        meta["file_path"] = str(self.test_pdf.resolve())
        record = uploaded_paper_registry.register_paper(meta)
        paper_id = record["id"]

        idx_res = rag_manager.store.ensure_paper_indexed(paper_id)
        self.assertTrue(idx_res.get("success"), "Indexing should succeed")
        store = rag_manager.store.get_store(paper_id)
        self.assertIsNotNone(store, "DocumentChunkStore must index uploaded paper")
        self.assertTrue(len(store.get("child_chunks", [])) > 0, "Uploaded paper must have child chunks")
        self.assertIsNotNone(store.get("faiss_index"), "Uploaded paper must have an isolated FAISS index")
        self.assertIsNotNone(store.get("bm25_index") or store.get("bm25"), "Uploaded paper must have a BM25 index")

    def test_04_individual_summary_19_sections(self):
        meta = pdf_processor.extract_metadata(self.test_pdf)
        meta["filename"] = self.test_pdf.name
        meta["file_path"] = str(self.test_pdf.resolve())
        record = uploaded_paper_registry.register_paper(meta)
        paper_id = record["id"]

        res = research_analysis_service.summarize_paper(paper_id, summary_type="detailed")
        self.assertTrue(res.get("success"), f"Summary failed: {res.get('error')}")
        self.assertIn("executive_summary", res)
        self.assertTrue(len(res["executive_summary"]) > 40, "Executive summary paragraph must be substantial")

        summary_md = res.get("full_summary_markdown", "")
        self.assertIn("Executive Summary", summary_md)
        self.assertIn("Paper Information", summary_md)
        self.assertIn("Proposed Methodology", summary_md)
        self.assertIn("Models and Algorithms", summary_md)
        self.assertIn("Overall Conclusion", summary_md)

    def test_05_grounded_chat(self):
        meta = pdf_processor.extract_metadata(self.test_pdf)
        meta["filename"] = self.test_pdf.name
        meta["file_path"] = str(self.test_pdf.resolve())
        record = uploaded_paper_registry.register_paper(meta)
        paper_id = record["id"]

        chat_res = research_analysis_service.answer_question(
            question="What is the main problem addressed in this paper?",
            paper_ids=[paper_id],
            mode="individual"
        )
        self.assertTrue(chat_res.get("success"))
        self.assertEqual(chat_res.get("chat_mode"), "individual")
        self.assertIn("**Answer**", chat_res.get("answer", ""))
        self.assertIn("**Key Points**", chat_res.get("answer", ""))


if __name__ == "__main__":
    unittest.main()
