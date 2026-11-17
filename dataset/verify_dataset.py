import os
import sqlite3
from pathlib import Path

db_path = Path("dataset/researchx_papers.db")
csv_path = Path("dataset/arXiv_scientific_dataset.csv")

print("========================================")
print("RESEARCHX DATASET AUDIT & VERIFICATION")
print("========================================")

if csv_path.exists():
    print(f"Original CSV: {csv_path} ({os.path.getsize(csv_path):,} bytes / {os.path.getsize(csv_path)/(1024*1024):.2f} MB)")
else:
    print(f"Original CSV not found at {csv_path}")

if db_path.exists():
    print(f"SQLite DB: {db_path} ({os.path.getsize(db_path):,} bytes / {os.path.getsize(db_path)/(1024*1024):.2f} MB)")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    cur.execute("SELECT COUNT(*) FROM papers")
    total_records = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(DISTINCT id) FROM papers")
    unique_ids = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM papers WHERE title IS NULL OR length(trim(title)) = 0")
    missing_titles = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM papers WHERE abstract IS NULL OR length(trim(abstract)) = 0")
    missing_abstracts = cur.fetchone()[0]
    
    cur.execute("SELECT MIN(published_date), MAX(published_date) FROM papers")
    date_min, date_max = cur.fetchone()
    
    cur.execute("SELECT COUNT(DISTINCT category_code) FROM papers")
    num_categories = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM papers_fts")
    fts_records = cur.fetchone()[0]
    
    conn.close()
    
    print(f"Total Original Records in DB: {total_records:,}")
    print(f"Unique Publication Records:   {unique_ids:,}")
    print(f"Duplicate Records:            {total_records - unique_ids}")
    print(f"Missing Titles:               {missing_titles}")
    print(f"Missing Abstracts:            {missing_abstracts}")
    print(f"Indexed in SQLite FTS5 BM25:  {fts_records:,}")
    print(f"Number of Categories:         {num_categories}")
    print(f"Publication Date Range:       {date_min} to {date_max}")

# Vector store audit
faiss_path = Path("vector_store/arxiv_faiss.index")
id_map_path = Path("vector_store/arxiv_id_map.npy")
if faiss_path.exists() and id_map_path.exists():
    import numpy as np
    import faiss
    idx = faiss.read_index(str(faiss_path))
    ids = np.load(id_map_path)
    print(f"Dense Vectors in FAISS Index: {idx.ntotal:,} (dimension: {idx.d})")
    print(f"Indexed IDs in ID Map:        {len(ids):,}")

# PDF audit
pdf_dir = Path("uploads")
pdfs = list(pdf_dir.glob("*.pdf"))
print(f"PDFs Downloaded in uploads/:  {len(pdfs)}")
total_pdf_bytes = sum(p.stat().st_size for p in pdfs)
print(f"Total PDF Storage:            {total_pdf_bytes:,} bytes ({total_pdf_bytes/(1024*1024):.2f} MB)")
print("========================================")

