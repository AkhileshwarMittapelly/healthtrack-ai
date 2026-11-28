"""Tiny SQLite persistence for saved results. All queries are parameterised."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from app import config


@contextmanager
def _connect():
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS results (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 created_at TEXT NOT NULL,
                 symptoms TEXT NOT NULL,
                 predictions TEXT NOT NULL)"""
        )
        yield conn
        conn.commit()
    finally:
        conn.close()


def save_result(symptoms: list[str], predictions: list[dict]) -> int:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO results (created_at, symptoms, predictions) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), json.dumps(symptoms), json.dumps(predictions)),
        )
        return cur.lastrowid


def list_results(limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM results ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "symptoms": json.loads(r["symptoms"]),
            "predictions": json.loads(r["predictions"]),
        }
        for r in rows
    ]
