"""Single-consumer projection of committed SQLite documents into a 'docs' store."""

import json
import os
import sqlite3
from pathlib import Path


def load_epzero(conn: sqlite3.Connection, extension: str) -> None:
    """Load a trusted sqlite_epzero bundle and leave extension loading disabled."""
    path = Path(extension).resolve(strict=True)
    if os.name == "nt":
        import ctypes

        # Store Python may ignore PATH when SQLite resolves DLL dependencies.
        # Keep the adjacent C runtime loaded until SQLite owns its reference.
        _runtime = ctypes.WinDLL(str(path.with_name("epzero_c.dll")))
    conn.enable_load_extension(True)
    try:
        conn.load_extension(str(path))
    finally:
        conn.enable_load_extension(False)


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, embedding TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending_vectors (id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS vector_progress (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    submitted INTEGER NOT NULL, applied INTEGER NOT NULL
);
-- Backfill only when the projection is first installed. Reopening a database
-- must not enqueue an already indexed corpus.
INSERT OR IGNORE INTO pending_vectors
    SELECT id FROM documents WHERE NOT EXISTS (SELECT 1 FROM vector_progress);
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
-- SQLite can replace an inner OR IGNORE with the outer statement's policy.
-- Avoid attempting a conflicting insert in the first place.
CREATE TRIGGER IF NOT EXISTS queue_insert AFTER INSERT ON documents BEGIN
    INSERT INTO pending_vectors SELECT new.id
        WHERE NOT EXISTS (SELECT 1 FROM pending_vectors WHERE id = new.id);
END;
CREATE TRIGGER IF NOT EXISTS queue_update AFTER UPDATE ON documents BEGIN
    INSERT INTO pending_vectors SELECT old.id
        WHERE NOT EXISTS (SELECT 1 FROM pending_vectors WHERE id = old.id);
    INSERT INTO pending_vectors SELECT new.id
        WHERE NOT EXISTS (SELECT 1 FROM pending_vectors WHERE id = new.id);
END;
CREATE TRIGGER IF NOT EXISTS queue_delete AFTER DELETE ON documents BEGIN
    INSERT INTO pending_vectors SELECT old.id
        WHERE NOT EXISTS (SELECT 1 FROM pending_vectors WHERE id = old.id);
END;
"""


def _check_connection(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        raise ValueError("Commit or roll back document changes before syncing")
    if conn.execute("PRAGMA read_uncommitted").fetchone()[0]:
        raise ValueError("Document sync requires read_uncommitted=OFF")


def install(conn: sqlite3.Connection) -> None:
    """Atomically install the queue and seed it from an existing documents table."""
    _check_connection(conn)
    try:
        conn.execute("BEGIN IMMEDIATE")
        # Replace only legacy triggers owned by this helper. executescript()
        # can commit a pending transaction, so execute each DDL statement here.
        for event, refs in (("insert", ("new",)), ("update", ("old", "new")),
                            ("delete", ("old",))):
            name = "queue_" + event
            row = conn.execute(
                "SELECT sql FROM main.sqlite_master WHERE type='trigger' AND name=? COLLATE NOCASE",
                (name,),
            ).fetchone()
            if row is None:
                continue
            legacy = f"CREATE TRIGGER {name} AFTER {event.upper()} ON documents BEGIN "
            legacy += "".join(f"INSERT OR IGNORE INTO pending_vectors VALUES ({ref}.id); "
                              for ref in refs) + "END"
            sql = " ".join(row[0].split())
            if sql == legacy:
                conn.execute(f"DROP TRIGGER main.{name}")
            elif sql not in " ".join(SCHEMA.replace("IF NOT EXISTS ", "").split()):
                raise ValueError(f"Trigger name already in use: {name}")
        statement = ""
        for line in SCHEMA.splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                conn.execute(statement)
                statement = ""
        if statement.strip():
            raise ValueError("Incomplete projection schema")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def progress(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """Submitted edits, last fully applied edit, queued IDs in this SQLite snapshot."""
    return conn.execute(
        "SELECT submitted, applied, (SELECT count(*) FROM pending_vectors) FROM vector_progress"
    ).fetchone()


def drain(conn: sqlite3.Connection, limit: int = 100) -> int:
    """Return the number projected, including IDs edited again during this batch."""
    _check_connection(conn)
    if limit < 1:
        raise ValueError("limit must be positive")
    # Materialize a single committed snapshot, then release the read cursor.
    # Neither index writes nor durable I/O should hold SQLite's writer lock.
    rows = conn.execute(
        "SELECT p.id, d.embedding, d.body FROM pending_vectors p "
        "LEFT JOIN documents d ON d.id = p.id ORDER BY p.id LIMIT ?", (limit,)
    ).fetchall()
    if not rows:
        return 0
    for doc_id, embedding, body in rows:
        if embedding is None:
            conn.execute("SELECT epzero_remove('docs', ?)", (doc_id,))
        else:
            conn.execute(
                "SELECT epzero_upsert('docs', ?, ?, ?, '{}')", (doc_id, embedding, body)
            )
    conn.execute("SELECT epzero_flush('docs')")

    # A writer may have updated, removed or recreated a selected document.
    # Acknowledge only if the current projection still matches what we flushed.
    # Missing rows compare as (NULL, NULL) because both columns are NOT NULL.
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.executemany(
            "DELETE FROM pending_vectors WHERE id = ? AND "
            "(SELECT embedding FROM documents WHERE id = pending_vectors.id) COLLATE BINARY IS ? AND "
            "(SELECT body FROM documents WHERE id = pending_vectors.id) COLLATE BINARY IS ?", rows
        )
        conn.execute("UPDATE vector_progress SET applied = submitted "
                     "WHERE NOT EXISTS (SELECT 1 FROM pending_vectors)")
        conn.execute("COMMIT")
        return len(rows)
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


class ProjectionBusy(RuntimeError):
    """A bounded search could not catch up with committed document changes."""


def search_committed(conn: sqlite3.Connection, query, k: int = 10, ef: int = 64,
                     *, batch_size: int = 100, max_batches: int = 10) -> list[dict]:
    """Drain up to max_batches and search at a clean SQLite snapshot, or raise."""
    return _search(conn, "epzero_search('docs', ?, ?, ?)", (query, k, ef),
                   batch_size, max_batches)


def search_hybrid_committed(conn: sqlite3.Connection, query, text: str,
                            k: int = 10, ef: int = 64, *, vec_w: float = 1.0,
                            text_w: float = 1.0, batch_size: int = 100,
                            max_batches: int = 10) -> list[dict]:
    """Run dense + BM25 search at a clean snapshot of a text-enabled store."""
    return _search(conn, "epzero_search_hybrid('docs', ?, ?, ?, ?, ?, ?)",
                   (query, text, k, ef, vec_w, text_w), batch_size, max_batches)


def _search(conn, expression, params, batch_size, max_batches):
    _check_connection(conn)
    if max_batches < 0 or batch_size < 1:
        raise ValueError("max_batches must be nonnegative and batch_size must be positive")
    for attempt in range(max_batches + 1):
        # One SQL statement ties the freshness check to the search. A writer
        # committing later can enqueue the next batch without invalidating this read.
        result = conn.execute(
            "SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM pending_vectors) "
            f"THEN {expression} END", params
        ).fetchone()[0]
        if result is not None:
            return json.loads(result)
        if attempt < max_batches:
            drain(conn, batch_size)
    raise ProjectionBusy("Pending document edits remain. Drain the queue and retry.")
