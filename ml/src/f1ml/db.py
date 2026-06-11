"""Shared SQLite helpers for the ml pipeline."""

from __future__ import annotations

import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = REPO_ROOT / "data" / "f1.db"
SCHEMA_PATH = REPO_ROOT / "shared" / "schema.sql"
FEATURES_SQL_PATH = REPO_ROOT / "shared" / "features.sql"
MODEL_DIR = REPO_ROOT / "model"
ARTIFACTS_DIR = REPO_ROOT / "ml" / "artifacts"


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA_PATH.read_text())
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Additive migrations for databases created before a schema column existed."""
    try:
        conn.execute("ALTER TABLE races ADD COLUMN has_sprint INTEGER NOT NULL DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # column already exists
