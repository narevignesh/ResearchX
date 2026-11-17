import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.retrieval import retrieval_engine

test_queries = [
    # Medical Science & Oncology
    "what is blood cancer",
    "leukemia classification",
    "brain tumor segmentation",
    "lung cancer detection",
    "pneumonia detection chest x-ray",
    "skin cancer melanoma classification",
    
    # Computer Science & Machine Learning
    "transformer for medical image classification",
    "vision transformer for object detection",
    "reinforcement learning for robotics",
    "graph neural networks for molecular graphs",
    "diffusion models for image generation",
    "contrastive learning for self-supervised representation",
    "low rank adaptation lora fine tuning",
    "retrieval augmented generation question answering",
    
    # Natural Language Processing & Speech
    "large language models instruction tuning",
    "automatic speech recognition acoustic model",
    "machine translation transformer",
    "biomedical text mining entity recognition",
    
    # Physics & Quantum Computing
    "quantum error correction stabilizer codes",
    "quantum computing variational algorithms",
    "high energy physics particle track reconstruction",
    
    # Biology & Bioinformatics
    "protein structure prediction alphafold",
    "single cell rna sequencing trajectory inference",
    "genomic sequence classification deep learning",
    
    # Engineering & Robotics
    "autonomous driving object detection lidar",
    "robotic manipulation grasping reinforcement learning",
    "federated learning privacy preserving machine learning",
    
    # Ambiguous & Complex Queries
    "attention is all you need",
    "deep residual learning for image recognition",
    "yolo real-time object detection"
]

def run_test():
    print(f"=================================================================")
    print(f"BENCHMARKING RETRIEVAL RELEVANCE ACROSS {len(test_queries)} SCIENTIFIC TOPICS")
    print(f"=================================================================\n")

    passed_count = 0
    for idx, q in enumerate(test_queries, 1):
        res = retrieval_engine.hybrid_search(q, top_k=5)
        results = res.get("results", [])
        total_found = len(results)
        strongly_relevant = res.get("strongly_relevant_count", 0)
        top_paper = results[0] if results else None
        
        status = "PASS" if total_found > 0 and results[0]["relevance_score"] >= 0.75 else "WARN"
        if status == "PASS":
            passed_count += 1
            
        print(f"[{idx:02d}/{len(test_queries)}] Query: '{q}'")
        print(f"     Status: {status} | Top Score: {results[0]['relevance_score']*100:.0f}% ({results[0]['relevance_tier']}) | Candidates: {total_found}")
        if top_paper:
            p = top_paper["paper"]
            print(f"     Top Paper: [{p['id']}] {p['title'][:70]}")
            print(f"     Reason: {top_paper['explanation']}")
        print()

    print(f"=================================================================")
    print(f"SUMMARY: {passed_count}/{len(test_queries)} queries retrieved verified relevant research papers ({passed_count/len(test_queries)*100:.1f}%)")
    print(f"=================================================================")

if __name__ == "__main__":
    run_test()

