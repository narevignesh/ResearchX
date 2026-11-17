import os
import sys
import time
import sqlite3
import numpy as np
import faiss
from pathlib import Path

BASE_DIR = Path.cwd()
DB_PATH = BASE_DIR / "dataset" / "researchx_papers.db"
VECTOR_DIR = BASE_DIR / "vector_store"
VECTOR_DIR.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_PATH = VECTOR_DIR / "arxiv_faiss.index"
ID_MAP_PATH = VECTOR_DIR / "arxiv_id_map.npy"

# Import DenseSemanticEncoder
sys.path.insert(0, str(BASE_DIR))
from backend.retrieval import DenseSemanticEncoder

def build_faiss_index():
    print(f"Building FAISS vector index for complete 287,421 dataset from {DB_PATH}...")
    t0 = time.time()
    
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM papers")
    total_papers = cursor.fetchone()[0]
    print(f"Total papers to encode and index: {total_papers:,}")

    encoder = DenseSemanticEncoder(dimension=384)
    index = faiss.IndexFlatIP(384)

    batch_size = 15000
    id_list = []
    offset = 0

    while offset < total_papers:
        b_t0 = time.time()
        cursor.execute("SELECT id, title, category_code, abstract FROM papers LIMIT ? OFFSET ?", (batch_size, offset))
        rows = cursor.fetchall()
        if not rows:
            break

        texts = []
        for r in rows:
            id_list.append(r[0])
            # Emphasize title and category for high semantic discrimination
            texts.append(f"{r[1]}. {r[1]}. {r[2]}. {r[3][:400]}")

        vectors = encoder.encode(texts)
        index.add(vectors)

        offset += len(rows)
        b_time = time.time() - b_t0
        print(f"Indexed {offset:,} / {total_papers:,} papers ({offset/total_papers*100:.1f}%) in {time.time()-t0:.1f}s [{len(rows)/b_time:.1f} docs/sec]...", flush=True)

    conn.close()

    print(f"\nWriting FAISS index to {FAISS_INDEX_PATH}...")
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print(f"Saving ID map ({len(id_list):,} entries) to {ID_MAP_PATH}...")
    np.save(str(ID_MAP_PATH), np.array(id_list))

    total_time = time.time() - t0
    print(f"--- FAISS Semantic Index Build Complete ---")
    print(f"Total Vectors: {index.ntotal:,}")
    print(f"Total Time: {total_time:.2f}s")
    print(f"FAISS Index File Size: {FAISS_INDEX_PATH.stat().st_size / (1024*1024):.1f} MB")

if __name__ == "__main__":
    build_faiss_index()
