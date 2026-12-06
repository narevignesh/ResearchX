"""
ResearchX Database Module.

Manages SQLite connections, table schemas, FTS5 full-text indexing,
and persistent caching tables for paper summaries and literature reviews.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from app import config


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Opens a configured SQLite connection with Row dictionary access."""
    target = db_path or config.DATABASE_PATH
    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Context manager ensuring SQLite connections are committed or closed cleanly."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database(db_path: Optional[Path] = None) -> None:
    """
    Initializes required database tables without overwriting existing paper rows.

    Tables:
    - papers: Core Kaggle arXiv metadata repository
    - papers_fts: SQLite FTS5 Porter/ASCII index for BM25 keyword search
    - index_metadata: Dataset/FAISS version tracking and record counts
    - summary_cache: Document-hash + model keyed cache for individual summaries
    - literature_cache: Query + paper-IDs + model keyed cache for literature reviews
    """
    with db_session(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS papers (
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
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_clean_id ON papers(clean_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cat_code ON papers(category_code)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pub_date ON papers(published_date)")

        # Create FTS5 table only if absent so pre-built 287k index stays intact
        fts_exists = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='papers_fts'"
        ).fetchone()
        if not fts_exists:
            cursor.execute("""
                CREATE VIRTUAL TABLE papers_fts USING fts5(
                    id UNINDEXED,
                    title,
                    category_code,
                    abstract,
                    tokenize = 'porter ascii'
                )
            """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS index_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS summary_cache (
                cache_key TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                document_hash TEXT NOT NULL,
                model_name TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_summary_paper ON summary_cache(paper_id)"
        )

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS literature_cache (
                cache_key TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                paper_ids_json TEXT NOT NULL,
                model_name TEXT NOT NULL,
                review_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
