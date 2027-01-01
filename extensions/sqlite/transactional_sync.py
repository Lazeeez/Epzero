"""Single-consumer example for projecting committed SQLite rows into Epzero."""

import sqlite3


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, embedding TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending_vectors (id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS vector_progress (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    submitted INTEGER NOT NULL, applied INTEGER NOT NULL
);
INSERT OR IGNORE INTO vector_progress VALUES (1, 0, 0);
CREATE TRIGGER IF NOT EXISTS progress_insert AFTER INSERT ON documents BEGIN
    UPDATE vector_progress SET submitted = submitted + 1;
END;
CREATE TRIGGER IF NOT EXISTS progress_update AFTER UPDATE ON documents BEGIN
    UPDATE vector_progress SET submitted = submitted + 1;
END;
CREATE TRIGGER IF NOT EXISTS progress_delete AFTER DELETE ON documents BEGIN
    UPDATE vector_progress SET submitted = submitted + 1;
END;
CREATE TRIGGER IF NOT EXISTS queue_insert AFTER INSERT ON documents BEGIN
    INSERT OR IGNORE INTO pending_vectors VALUES (new.id);
END;
CREATE TRIGGER IF NOT EXISTS queue_update AFTER UPDATE ON documents BEGIN
    INSERT OR IGNORE INTO pending_vectors VALUES (old.id);
    INSERT OR IGNORE INTO pending_vectors VALUES (new.id);
END;
CREATE TRIGGER IF NOT EXISTS queue_delete AFTER DELETE ON documents BEGIN
    INSERT OR IGNORE INTO pending_vectors VALUES (old.id);
END;
"""


def progress(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """Committed edits, last fully applied edit, outstanding document IDs."""
    return conn.execute(
        "SELECT submitted, applied, (SELECT count(*) FROM pending_vectors) FROM vector_progress"
    ).fetchone()


def drain(conn: sqlite3.Connection, limit: int = 100) -> int:
    """Apply one committed batch to an open 'docs' index. Retry after errors."""
    if conn.in_transaction:
        raise ValueError("Commit or roll back document changes before syncing")
    if limit < 1:
        raise ValueError("limit must be positive")
    # Serialize with document writers so acknowledging a row cannot lose a newer edit.
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(
            "SELECT p.id, d.embedding, d.body FROM pending_vectors p "
            "LEFT JOIN documents d ON d.id = p.id ORDER BY p.id LIMIT ?", (limit,)
        ).fetchall()
        for doc_id, embedding, body in rows:
            if embedding is None:
                conn.execute("SELECT epzero_remove('docs', ?)", (doc_id,))
            else:
                conn.execute(
                    "SELECT epzero_upsert('docs', ?, ?, ?, '{}')", (doc_id, embedding, body)
                )
        if rows:
            conn.execute("SELECT epzero_flush('docs')")
            conn.executemany("DELETE FROM pending_vectors WHERE id = ?", [(row[0],) for row in rows])
            # Multiple edits to one ID coalesce. A partial batch cannot claim
            # any particular prefix of the edit sequence has been applied.
            conn.execute("UPDATE vector_progress SET applied = submitted "
                         "WHERE NOT EXISTS (SELECT 1 FROM pending_vectors)")
        conn.execute("COMMIT")
        return len(rows)
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
