import os
import sys
import csv
import time
import sqlite3
import re
from pathlib import Path

BASE_DIR = Path.cwd()
DATASET_CSV = BASE_DIR / "dataset" / "arXiv_scientific_dataset.csv"
DB_PATH = BASE_DIR / "dataset" / "researchx_papers.db"

def clean_arxiv_id(raw_id: str) -> str:
    """Normalizes raw ID into canonical arXiv ID."""
    clean = raw_id.strip()
    if clean.startswith("abs-"):
        clean = clean[4:]
    elif clean.startswith("cs-"):
        clean = "cs/" + clean[3:]
    return clean

def build_sqlite_db():
    print(f"Building SQLite database from {DATASET_CSV}...")
    t0 = time.time()
    
    if DB_PATH.exists():
        DB_PATH.unlink()
        
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    # 1. Main Papers Table
    cursor.execute("""
    CREATE TABLE papers (
        id TEXT PRIMARY KEY,
        clean_id TEXT,
        title TEXT NOT NULL,
        category TEXT,
        category_code TEXT,
        published_date TEXT,
        updated_date TEXT,
        authors TEXT,
        first_author TEXT,
        abstract TEXT NOT NULL,
        word_count INTEGER
    )
    """)
    cursor.execute("CREATE INDEX idx_clean_id ON papers(clean_id)")
    cursor.execute("CREATE INDEX idx_cat_code ON papers(category_code)")
    cursor.execute("CREATE INDEX idx_pub_date ON papers(published_date)")

    # 2. FTS5 Virtual Table for Fast BM25 Search
    cursor.execute("""
    CREATE VIRTUAL TABLE papers_fts USING fts5(
        id UNINDEXED,
        title,
        category_code,
        abstract,
        tokenize = 'porter ascii'
    )
    """)

    total_records = 0
    unique_ids = set()
    duplicate_records = 0
    invalid_records = 0
    batch_papers = []
    batch_fts = []
    batch_size = 10000

    with open(DATASET_CSV, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_records += 1
            raw_id = row.get("id", "").strip()
            title = row.get("title", "").strip()
            abstract = row.get("summary", "").strip()
            
            if not raw_id or not title or not abstract:
                invalid_records += 1
                continue
                
            clean_id = clean_arxiv_id(raw_id)
            if raw_id in unique_ids:
                duplicate_records += 1
                continue
            unique_ids.add(raw_id)

            cat = row.get("category", "").strip()
            cat_code = row.get("category_code", "").strip()
            pub_date = row.get("published_date", "").strip()
            up_date = row.get("updated_date", "").strip()
            authors = row.get("authors", "").strip()
            first_author = row.get("first_author", "").strip()
            try:
                wc = int(row.get("summary_word_count", 0))
            except:
                wc = len(abstract.split())

            batch_papers.append((raw_id, clean_id, title, cat, cat_code, pub_date, up_date, authors, first_author, abstract, wc))
            batch_fts.append((raw_id, title, cat_code, abstract))

            if len(batch_papers) >= batch_size:
                cursor.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch_papers)
                cursor.executemany("INSERT INTO papers_fts VALUES (?,?,?,?)", batch_fts)
                conn.commit()
                batch_papers = []
                batch_fts = []
                if total_records % 50000 == 0:
                    print(f"Processed {total_records:,} records in {time.time() - t0:.1f}s...")

        if batch_papers:
            cursor.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch_papers)
            cursor.executemany("INSERT INTO papers_fts VALUES (?,?,?,?)", batch_fts)
            conn.commit()

    conn.close()
    elapsed = time.time() - t0
    print(f"\n--- SQLite Database Build Complete ---")
    print(f"Original Records: {total_records:,}")
    print(f"Invalid Records: {invalid_records:,}")
    print(f"Duplicate Records: {duplicate_records:,}")
    print(f"Indexed Valid Records: {len(unique_ids):,}")
    print(f"Elapsed Time: {elapsed:.2f}s")
    print(f"Database Size: {DB_PATH.stat().st_size / (1024*1024):.1f} MB")

if __name__ == "__main__":
    build_sqlite_db()

