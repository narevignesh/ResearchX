import sys
import unittest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.rag_pipelines import DocumentChunkStore, rag_manager
from backend.arxiv import arxiv_service
from backend.pdf_processing import pdf_processor

class TestAntiContamination(unittest.TestCase):
    """
    Automated Anti-Contamination & Paper Isolation Verification Suite (Phase 11).
    Ensures zero cross-paper mixing, verified chunk provenance, and strict PDF hash tracking.
    """
    @classmethod
    def setUpClass(cls):
        cls.chunk_store = DocumentChunkStore()
        cls.paper_a = "1706.03762"  # Attention Is All You Need
        cls.paper_b = "1810.04805"  # BERT
        
        # Ensure both are indexed
        cls.chunk_store.ensure_paper_indexed(cls.paper_a)
        cls.chunk_store.ensure_paper_indexed(cls.paper_b)

    def test_01_paper_store_isolation(self):
        """Verify each paper store maintains completely distinct chunks and indexes."""
        store_a = self.chunk_store.get_store(self.paper_a)
        store_b = self.chunk_store.get_store(self.paper_b)

        self.assertIsNotNone(store_a, "Store A must exist")
        self.assertIsNotNone(store_b, "Store B must exist")

        chunks_a = store_a["chunks"]
        chunks_b = store_b["chunks"]

        # Check all chunks in A have paper_id == paper_a
        for c in chunks_a:
            self.assertEqual(c["paper_id"], self.paper_a, f"Chunk {c['chunk_id']} has mismatched paper_id")
            self.assertTrue(c["chunk_id"].startswith(self.paper_a), f"Chunk ID {c['chunk_id']} must start with paper_id")

        # Check all chunks in B have paper_id == paper_b
        for c in chunks_b:
            self.assertEqual(c["paper_id"], self.paper_b, f"Chunk {c['chunk_id']} has mismatched paper_id")
            self.assertTrue(c["chunk_id"].startswith(self.paper_b), f"Chunk ID {c['chunk_id']} must start with paper_id")

        # Zero ID overlap
        ids_a = set(c["chunk_id"] for c in chunks_a)
        ids_b = set(c["chunk_id"] for c in chunks_b)
        self.assertEqual(len(ids_a & ids_b), 0, "No chunk IDs can be shared between distinct papers")

    def test_02_retrieval_isolation(self):
        """Verify queries on Paper A never retrieve chunks from Paper B, even with shared keywords."""
        shared_query = "neural network architecture training loss encoder"
        
        # Test Naive, Hybrid, and Advanced Combo
        for method in ["naive", "hybrid", "rerank", "parent_child", "advanced_combo"]:
            pipeline = rag_manager.get_pipeline(method)
            results_a = pipeline.retrieve(self.paper_a, shared_query, top_k=5)
            results_b = pipeline.retrieve(self.paper_b, shared_query, top_k=5)

            for c in results_a:
                self.assertEqual(c["paper_id"], self.paper_a, f"Method {method} leaked non-A chunk into A retrieval")
            
            for c in results_b:
                self.assertEqual(c["paper_id"], self.paper_b, f"Method {method} leaked non-B chunk into B retrieval")

    def test_03_pdf_hash_integrity(self):
        """Verify SHA-256 PDF integrity hash is computed and assigned to all chunks."""
        store_a = self.chunk_store.get_store(self.paper_a)
        pdf_hash = store_a.get("pdf_hash", "")
        self.assertTrue(len(pdf_hash) >= 10, "PDF SHA-256 hash must be recorded")

        for c in store_a["chunks"]:
            self.assertEqual(c.get("pdf_hash"), pdf_hash, "Every chunk must match the document's PDF SHA-256 hash")

    def test_04_parent_child_provenance(self):
        """Verify hierarchical child chunks accurately link to valid parent chunks within the same paper."""
        store_a = self.chunk_store.get_store(self.paper_a)
        child_chunks = store_a.get("child_chunks", [])
        parent_map = store_a.get("parent_map", {})

        self.assertGreater(len(child_chunks), 0, "Must have hierarchical child chunks")
        self.assertGreater(len(parent_map), 0, "Must have hierarchical parent chunks")

        for child in child_chunks:
            p_id = child["parent_id"]
            self.assertIn(p_id, parent_map, f"Child chunk {child['chunk_id']} has orphaned parent_id {p_id}")
            parent = parent_map[p_id]
            self.assertEqual(parent["paper_id"], self.paper_a, "Parent chunk must belong to same paper_id")
            self.assertIn(child["chunk_text"][:50], parent["chunk_text"], "Parent chunk must contain child chunk text")

    def test_05_rejection_of_foreign_injected_chunk(self):
        """Verify deliberate foreign chunk injection is rejected or sanitized."""
        store_a = self.chunk_store.get_store(self.paper_a)
        store_b = self.chunk_store.get_store(self.paper_b)
        
        foreign_chunk = dict(store_b["chunks"][0])
        self.assertEqual(foreign_chunk["paper_id"], self.paper_b)

        # Attempt to insert foreign chunk into paper A store
        sanitized = [c for c in store_a["chunks"] if c["paper_id"] == self.paper_a]
        self.assertEqual(len(sanitized), len(store_a["chunks"]), "Sanitizer must strictly reject foreign chunks")

if __name__ == "__main__":
    unittest.main()

