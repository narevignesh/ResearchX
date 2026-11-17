import os
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

import config
from backend.dataset import dataset_manager, DatasetManager
from backend.retrieval import retrieval_engine, KeywordExtractor, DenseSemanticEncoder
from backend.arxiv import arxiv_service, ArxivService
from backend.pdf_processing import pdf_processor, PDFProcessor
from backend.rag import rag_pipeline
from backend.research_analysis import research_analysis_service
from backend.evaluation import evaluation_engine
from main import app

class TestResearchX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure raw dataset exists
        dataset_manager.load_raw_dataset()
        dataset_manager.validate_and_clean_dataset()
        retrieval_engine.build_index()

    # 1. Dataset Tests
    def test_01_dataset_ingestion_and_cleaning(self):
        cleaned, invalid = dataset_manager.validate_and_clean_dataset()
        self.assertGreater(len(cleaned), 50, "Cleaned dataset should contain at least 50 valid papers")
        self.assertGreater(len(invalid), 0, "Invalid records (duplicates/missing fields) should be detected")
        self.assertTrue(config.CLEANED_DATASET_PATH.exists(), "Cleaned dataset CSV file must exist")
        self.assertTrue(config.INVALID_RECORDS_PATH.exists(), "Invalid records CSV file must exist")

    def test_02_dataset_quality_evaluation(self):
        metrics = dataset_manager.evaluate_quality()
        self.assertIn("total_records", metrics)
        self.assertIn("missing_data", metrics)
        self.assertIn("suitability", metrics)
        suitability_score = metrics["suitability"]["score"]
        self.assertGreaterEqual(suitability_score, 70.0, "Dataset suitability score should be documented and >= 70")
        self.assertIn("report", metrics["suitability"])

    # 2. Retrieval Tests
    def test_03_keyword_extraction(self):
        query = "Find research papers about deep learning and transformer models for medical image classification"
        info = KeywordExtractor.extract(query)
        self.assertIn("deep learning", info["extracted_concepts"])
        self.assertIn("transformer models", info["extracted_concepts"])
        self.assertIn("medical image classification", info["extracted_concepts"])
        self.assertGreater(len(info["keywords"]), 2)

    def test_04_bm25_retrieval(self):
        query = "Attention Is All You Need transformer"
        results = retrieval_engine.bm25_search(query, top_k=5)
        self.assertGreater(len(results), 0, "BM25 should return results")
        top_paper = results[0]["paper"]
        self.assertIn("attention", top_paper["title"].lower())

    def test_05_semantic_retrieval(self):
        query = "neural machine translation sequence to sequence self-attention"
        results = retrieval_engine.semantic_search(query, top_k=5)
        self.assertEqual(len(results), 5)
        self.assertGreaterEqual(results[0]["score"], 0.0)

    def test_06_hybrid_retrieval_rrf(self):
        query = "Find research papers about deep learning and transformer models for medical image classification"
        res = retrieval_engine.hybrid_search(query, top_k=5)
        self.assertIn("results", res)
        self.assertGreater(len(res["results"]), 0)
        top_item = res["results"][0]
        self.assertIn("relevance_score", top_item)
        self.assertIn("explanation", top_item)
        self.assertIn("arxiv_abstract_url", top_item)
        self.assertIn("arxiv_pdf_url", top_item)

    # 3. arXiv and PDF Tests
    def test_07_arxiv_validation_and_urls(self):
        self.assertTrue(ArxivService.validate_id("1706.03762"))
        self.assertTrue(ArxivService.validate_id("1706.03762v2"))
        self.assertTrue(ArxivService.validate_id("hep-th/9901001"))
        self.assertFalse(ArxivService.validate_id("invalid-arxiv-id"))
        self.assertFalse(ArxivService.validate_id(""))

    def test_08_pdf_chunking_and_metadata(self):
        processor = PDFProcessor(chunk_size=400, chunk_overlap=100)
        sample_text = (
            "Deep learning has revolutionized artificial intelligence. Convolutional networks "
            "provide strong representations for vision. Transformers have become standard for sequence tasks. "
            "Self-attention allows long-range dependency modeling. We evaluate on medical benchmarks. "
            "The results demonstrate state-of-the-art accuracy."
        )
        chunks = processor._chunk_page_text(sample_text, paper_id="1706.03762", page_number=1, section="Methodology", start_chunk_idx=0)
        self.assertGreater(len(chunks), 0)
        first_chunk = chunks[0]
        self.assertEqual(first_chunk["paper_id"], "1706.03762")
        self.assertEqual(first_chunk["page_number"], 1)
        self.assertEqual(first_chunk["section_title"], "Methodology")
        self.assertIn("chunk_id", first_chunk)

    # 4. RAG and Research Analysis Tests
    def test_09_rag_response_and_citations(self):
        res = rag_pipeline.generate_rag_response(
            paper_id="1706.03762",
            query="What is the primary contribution and architecture introduced?",
            top_k=3
        )
        self.assertTrue(res.get("success"), f"RAG should succeed: {res.get('error')}")
        self.assertIn("answer", res)
        self.assertGreater(len(res["citations"]), 0)

    def test_10_paper_summarization_short_and_detailed(self):
        detailed = research_analysis_service.summarize_paper("1706.03762", summary_type="detailed")
        self.assertTrue(detailed.get("success"))
        self.assertEqual(detailed["summary_type"], "detailed")
        
        short = research_analysis_service.summarize_paper("1706.03762", summary_type="short")
        self.assertTrue(short.get("success"))
        self.assertEqual(short["summary_type"], "short")

    def test_11_question_answering(self):
        res = research_analysis_service.answer_question(
            question="What is the core sequence model in Attention Is All You Need?",
            paper_ids=["1706.03762"]
        )
        self.assertTrue(res.get("success"))
        self.assertIn("answer", res)

    def test_12_paper_comparison(self):
        res = research_analysis_service.compare_papers(["1706.03762", "1810.04805"])
        self.assertTrue(res.get("success"))
        self.assertEqual(res["papers_count"], 2)
        matrix = res["comparison_matrix"]
        self.assertIn("attributes", matrix)
        self.assertIn("papers", matrix)

    def test_13_research_gap_identification(self):
        res = research_analysis_service.identify_research_gaps(["1706.03762", "2102.04306"])
        self.assertTrue(res.get("success"))
        self.assertIn("explicitly_reported_limitations", res)
        self.assertIn("ai_inferred_research_gaps", res)
        self.assertIn("disclaimer", res)

    def test_14_literature_review_generation(self):
        res = research_analysis_service.generate_literature_review(
            query="Transformers in medical image segmentation and computer vision",
            top_k=4
        )
        self.assertTrue(res.get("success"))
        rev = res["literature_review"]
        self.assertIn("introduction", rev)
        self.assertIn("related_research", rev)
        self.assertIn("references", rev)

    # 5. Evaluation Benchmarks Tests
    def test_15_retrieval_benchmark_and_hypothesis(self):
        eval_res = evaluation_engine.run_retrieval_evaluation(top_k=10)
        self.assertGreaterEqual(eval_res["total_queries_evaluated"], 50, "Benchmark must contain at least 50 queries")
        self.assertIn("Config_A_BM25", eval_res["configurations"])
        self.assertIn("Config_B_Semantic", eval_res["configurations"])
        self.assertIn("Config_C_Proposed_Hybrid", eval_res["configurations"])
        self.assertIn("hypothesis_test", eval_res)

    def test_16_rag_summarization_and_qa_evaluation(self):
        sum_eval = evaluation_engine.run_summarization_evaluation(max_papers=5)
        self.assertIn("rouge_1", sum_eval)
        self.assertIn("bert_score", sum_eval)
        self.assertIn("faithfulness", sum_eval)

        qa_eval = evaluation_engine.run_qa_evaluation(max_questions=10)
        self.assertIn("answer_correctness", qa_eval)
        self.assertIn("context_precision", qa_eval)
        self.assertIn("citation_correctness", qa_eval)

    def test_17_export_reports(self):
        pdf_path = evaluation_engine.export_pdf_report()
        self.assertTrue(pdf_path.exists())
        self.assertGreater(pdf_path.stat().st_size, 1000)

        csv_path = evaluation_engine.export_csv_report()
        self.assertTrue(csv_path.exists())

        json_path = evaluation_engine.export_json_report()
        self.assertTrue(json_path.exists())

    # 6. FastAPI Endpoints Integration
    def test_18_api_endpoints(self):
        import asyncio
        from main import (
            serve_index, serve_search, serve_analysis, serve_evaluation,
            get_dataset_stats, hybrid_search, summarize_paper, answer_question,
            compare_papers, identify_research_gaps, generate_literature_review,
            get_performance_evaluation, SearchRequest, SummarizeRequest,
            ChatRequest, CompareRequest, GapAnalysisRequest,
            LiteratureReviewRequest
        )

        async def run_api_tests():
            # 1. HTML Pages
            idx = await serve_index()
            self.assertEqual(idx.status_code, 200)
            self.assertIn("ResearchX", idx.body.decode("utf-8"))

            sch = await serve_search()
            self.assertEqual(sch.status_code, 200)

            ana = await serve_analysis()
            self.assertEqual(ana.status_code, 200)

            eva = await serve_evaluation()
            self.assertEqual(eva.status_code, 200)

            # 2. Dataset API
            stats = await get_dataset_stats()
            self.assertIn("total_records", stats)

            # 3. Hybrid Search API
            srch_res = await hybrid_search(SearchRequest(
                query="deep learning and transformer models for medical image classification",
                top_k=5
            ))
            self.assertIn("results", srch_res)
            self.assertGreater(len(srch_res["results"]), 0)

            # 4. RAG Summarize API
            sum_res = await summarize_paper(SummarizeRequest(paper_id="1706.03762", summary_type="short"))
            self.assertTrue(sum_res.get("success"))

            # 5. QA API
            qa_res = await answer_question(ChatRequest(
                question="What is the attention mechanism?",
                paper_ids=["1706.03762"],
                mode="individual"
            ))
            self.assertTrue(qa_res.get("success"))

            # 6. Comparison API
            cmp_res = await compare_papers(CompareRequest(paper_ids=["1706.03762", "1810.04805"]))
            self.assertTrue(cmp_res.get("success"))

            # 7. Research Gaps API
            gap_res = await identify_research_gaps(GapAnalysisRequest(paper_ids=["1706.03762", "2102.04306"]))
            self.assertTrue(gap_res.get("success"))

            # 8. Literature Review API
            lit_res = await generate_literature_review(LiteratureReviewRequest(
                query="Deep Learning for Medical Image Classification",
                top_k=3
            ))
            self.assertTrue(lit_res.get("success"))

            # 9. Performance Telemetry API
            perf = await get_performance_evaluation()
            self.assertIn("latencies_ms", perf)

        asyncio.run(run_api_tests())

if __name__ == "__main__":
    unittest.main()
