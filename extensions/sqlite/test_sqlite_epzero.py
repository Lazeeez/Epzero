"""End-to-end test for the sqlite-epzero loadable SQLite3 extension."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import struct
import sys
import tempfile
from pathlib import Path

if __package__:
    from .transactional_sync import (SCHEMA, ProjectionBusy, drain, install, load_epzero,
                                     progress, search_committed, search_hybrid_committed)
else:
    from transactional_sync import (SCHEMA, ProjectionBusy, drain, install, load_epzero,
                                    progress, search_committed, search_hybrid_committed)


def check_transactions(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TRIGGER queue_delete AFTER DELETE ON other BEGIN SELECT 1; END")
    try:
        install(conn)
    except ValueError:
        assert not conn.in_transaction
    else:
        raise AssertionError("an unrelated trigger must not be replaced")
    conn.execute("DROP TRIGGER queue_delete")
    conn.executescript(SCHEMA)
    insert = "INSERT INTO documents VALUES (42, '[1,0,0,0]', 'committed')"
    search = "SELECT epzero_search('docs','[1,0,0,0]',1,32)"
    conn.execute("BEGIN")
    conn.execute(insert)
    try:
        drain(conn)
    except ValueError:
        pass
    else:
        raise AssertionError("uncommitted documents must never reach the index")
    conn.rollback()
    assert drain(conn) == 0
    assert not json.loads(conn.execute(search).fetchone()[0])
    conn.execute(insert)
    conn.execute("SAVEPOINT edit")
    conn.execute("DELETE FROM documents")
    conn.execute("ROLLBACK TO edit")
    conn.commit()
    assert drain(conn) == 1
    assert json.loads(conn.execute(search).fetchone()[0])[0]["id"] == 42
    conn.execute("UPDATE documents SET body = 'revised'")
    conn.execute("DELETE FROM documents")
    conn.commit()
    assert drain(conn) == 1
    assert not json.loads(conn.execute(search).fetchone()[0])
    # Replaying a deletion after a lost acknowledgement must also be safe.
    conn.execute("INSERT INTO pending_vectors VALUES (42)")
    conn.commit()
    assert drain(conn) == 1


def check_concurrent_edits(ext_path: str, tmp: str, journal: str) -> None:
    database = str(Path(tmp) / f"{journal}.db")
    store = str(Path(tmp) / f"{journal}-index")
    conn = sqlite3.connect(database, timeout=0)
    writer = sqlite3.connect(database, timeout=0)
    try:
        conn.execute(f"PRAGMA journal_mode={journal}")
        load_epzero(conn, ext_path)
        conn.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (store,))
        conn.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, embedding TEXT NOT NULL, body TEXT NOT NULL)")
        conn.executemany("INSERT INTO documents VALUES (?, '[1,0,0,0]', 'old')", [(1,), (2,), (3,)])
        for operation in (install, lambda c: search_committed(c, '[1,0,0,0]')):
            try:
                operation(conn)
            except ValueError:
                assert conn.in_transaction
            else:
                raise AssertionError("must not implicitly commit the caller's transaction")
        conn.commit()
        install(conn)
        assert progress(conn) == (0, 0, 3)
        try:
            search_committed(conn, '[1,0,0,0]', batch_size=1, max_batches=1)
        except ProjectionBusy:
            assert progress(conn) == (0, 0, 2)
        else:
            raise AssertionError("must not return partial search results")

        # Trigger a second connection precisely at the durable flush. With a
        # writer lock spanning the batch, this zero-timeout commit would fail.
        writer.execute("DELETE FROM documents WHERE id=1")
        writer.commit()
        changed = []
        def during_flush(statement):
            if statement.startswith("SELECT epzero_flush"):
                with writer:
                    writer.execute("INSERT INTO documents VALUES (1, '[0,1,0,0]', 'recreated')")
                    writer.execute("UPDATE documents SET body='edited' WHERE id=2")
                    writer.execute("DELETE FROM documents WHERE id=3")
                    writer.execute("INSERT INTO documents VALUES (4, '[0,0,1,0]', 'new')")
                changed.append(True)

        conn.set_trace_callback(during_flush)
        assert drain(conn) == 3
        conn.set_trace_callback(None)
        assert changed == [True] and progress(conn) == (5, 0, 4)
        try:
            search_committed(conn, '[1,0,0,0]', max_batches=0)
        except ProjectionBusy:
            pass
        else:
            raise AssertionError("a non-draining search must reject a stale index")
        hits = search_committed(conn, struct.pack("<4f", 0, 1, 0, 0), batch_size=2)
        assert hits[0]["id"] == 1 and {hit["id"] for hit in hits} == {1, 2, 4}
        assert progress(conn) == (5, 5, 0)
        install(conn)
        assert progress(conn) == (5, 5, 0)
        with writer:
            writer.execute("UPDATE documents SET id=7 WHERE id=2")
        assert search_committed(conn, '[1,0,0,0]', k=1)[0]["id"] == 7
        with writer:
            writer.execute("UPDATE documents SET embedding='[0,1]' WHERE id=7")
        try:
            search_committed(conn, '[0,1,0,0]')
        except sqlite3.OperationalError:
            assert not conn.in_transaction and progress(conn) == (7, 6, 1)
        else:
            raise AssertionError("projection errors must leave work pending")
        with writer:
            writer.execute("UPDATE documents SET embedding='[0,0,0,1]' WHERE id=7")
        assert search_committed(conn, '[0,0,0,1]', k=1)[0]["id"] == 7
        assert progress(conn) == (8, 8, 0)

        # Upgrade with an edit pending. An outer UPSERT used to override
        # INSERT OR IGNORE inside the trigger, aborting a second edit.
        conn.executescript("""
            DROP TRIGGER queue_update;
            CREATE TRIGGER queue_update AFTER UPDATE ON documents BEGIN
                INSERT OR IGNORE INTO pending_vectors VALUES (old.id);
                INSERT OR IGNORE INTO pending_vectors VALUES (new.id);
            END;
            UPDATE documents SET body='draft' WHERE id=7;
        """)
        install(conn)
        assert progress(conn) == (9, 8, 1)
        with writer:
            writer.execute("INSERT INTO documents VALUES (7,'[0,0,0,1]','release') "
                           "ON CONFLICT(id) DO UPDATE SET body=excluded.body")
            writer.execute("UPDATE OR FAIL documents SET body='release guide' WHERE id=7")
        writer.execute("UPDATE OR ABORT documents SET id=8 WHERE id=7")
        writer.rollback()
        assert progress(conn) == (11, 8, 1)
        try:
            search_hybrid_committed(conn, '[0,0,0,1]', 'release', max_batches=0)
        except ProjectionBusy:
            pass
        else:
            raise AssertionError("hybrid search must reject pending edits")
        hits = search_hybrid_committed(conn, '[0,1,0,0]', 'release', text_w=5.0)
        assert hits[0]["id"] == 7 and progress(conn) == (11, 11, 0)
    finally:
        writer.close()
        conn.close()


def check_ack_crash(ext_path: str, tmp: str) -> None:
    database = str(Path(tmp) / "queue.db")
    store = str(Path(tmp) / "queue-index")
    conn = sqlite3.connect(database)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO documents VALUES (?, '[1,0,0,0]', 'original')", [(1,), (2,)])
    conn.commit()
    reader = sqlite3.connect(database)
    assert progress(reader) == (2, 0, 2)
    child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), ext_path,
                            "--stop-before-ack", database, store], timeout=30)
    assert child.returncode == 73
    assert progress(reader) == (2, 0, 2)
    load_epzero(conn, ext_path)
    assert conn.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (store,)).fetchone()[0] == 1
    conn.execute("UPDATE documents SET body = 'revised' WHERE id = 1")
    assert progress(reader) == (2, 0, 2)
    conn.commit()
    assert drain(conn, limit=1) == 1
    assert progress(reader) == (3, 0, 1)
    assert drain(conn) == 1
    assert progress(reader) == (3, 3, 0)
    assert len(json.loads(conn.execute("SELECT epzero_search('docs','[1,0,0,0]',5,32)").fetchone()[0])) == 2
    conn.execute("SELECT epzero_close('docs')")
    conn.close()
    reader.close()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: test_sqlite_epzero.py <path-to-libsqlite_epzero>")
    ext_path = str(Path(sys.argv[1]).resolve())
    if sys.argv[2:3] == ["--stop-before-ack"]:
        conn = sqlite3.connect(sys.argv[3])
        load_epzero(conn, ext_path)
        conn.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (sys.argv[4],))
        conn.set_trace_callback(lambda sql: os._exit(73) if sql.startswith("DELETE FROM pending_vectors") else None)
        drain(conn, limit=1)
        raise AssertionError("acknowledgment was never reached")

    with tempfile.TemporaryDirectory(prefix="sqlite_epzero_test_") as tmp:
        for journal in ("WAL", "DELETE"):
            check_concurrent_edits(ext_path, tmp, journal)
        check_ack_crash(ext_path, tmp)
        store_dir = str(Path(tmp) / "store")
        conn = sqlite3.connect(":memory:")
        load_epzero(conn, ext_path)
        try:
            conn.execute("SELECT load_extension(?)", (ext_path,))
        except sqlite3.OperationalError as exc:
            assert "not authorized" in str(exc), exc
        else:
            raise AssertionError("extension loading was left enabled")

        ver = conn.execute("SELECT epzero_version()").fetchone()[0]
        assert ver == "1.5.1", f"unexpected version: {ver}"

        conn.execute("CREATE TABLE docs(id INTEGER PRIMARY KEY, title TEXT)")
        conn.execute("INSERT INTO docs VALUES (1, 'Checkout Error E-1042'), (2, 'Refund Policy'), (3, 'Tokyo Deployment')")

        count = conn.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (store_dir,)).fetchone()[0]
        assert count == 0

        conn.commit()
        check_transactions(conn)
        # Test both JSON float array and packed float32 BLOB inputs
        conn.execute(
            "SELECT epzero_upsert('docs', 1, '[1.0, 0.0, 0.0, 0.0]', 'checkout error E-1042 runbook', '{\"team\":\"payments\"}')"
        )
        blob2 = struct.pack("<4f", 0.95, 0.31225, 0.0, 0.0)
        conn.execute(
            "SELECT epzero_upsert('docs', 2, ?, 'refund policy overview', '{\"team\":\"support\"}')",
            (blob2,),
        )
        conn.execute(
            "SELECT epzero_upsert('docs', 3, '[0.0, 0.0, 1.0, 0.0]', 'tokyo cluster deployment guide', '{\"team\":\"infra\"}')"
        )
        conn.execute("SELECT epzero_flush('docs')")

        # Dense search joined back to SQLite table via json_each()
        dense_rows = conn.execute(
            """
            SELECT d.id, d.title, json_extract(h.value, '$.score') AS dist
            FROM json_each(epzero_search('docs', '[0.0, 0.0, 1.0, 0.0]', 2, 32)) AS h
            JOIN docs d ON d.id = json_extract(h.value, '$.id')
            ORDER BY dist ASC
            """
        ).fetchall()
        assert dense_rows[0][0] == 3, f"expected doc 3 first in dense search, got {dense_rows}"

        # Hybrid search: vector is closer to doc 2, but exact BM25 keyword E-1042 boosts doc 1 to #1
        hybrid_rows = conn.execute(
            """
            SELECT d.id, d.title, json_extract(h.value, '$.score') AS score
            FROM json_each(epzero_search_hybrid('docs', ?, 'E-1042', 2, 32, 1.0, 2.5)) AS h
            JOIN docs d ON d.id = json_extract(h.value, '$.id')
            ORDER BY score DESC
            """,
            (blob2,),
        ).fetchall()
        assert hybrid_rows[0][0] == 1, f"expected doc 1 first in hybrid search, got {hybrid_rows}"

        health = json.loads(conn.execute("SELECT epzero_health('docs')").fetchone()[0])
        assert health["live"] == 3, f"unexpected health: {health}"

        conn.execute("SELECT epzero_remove('docs', 3)")
        conn.execute("SELECT epzero_compact('docs')")
        conn.execute("SELECT epzero_close('docs')")
        conn.close()

        # Reopen in a fresh connection to verify crash-safe persistence
        conn2 = sqlite3.connect(":memory:")
        load_epzero(conn2, ext_path)
        reopened = conn2.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (store_dir,)).fetchone()[0]
        assert reopened == 2, f"expected 2 persisted docs after reopen, got {reopened}"
        conn2.close()

    print("sqlite-epzero E2E test PASSED (concurrent projection, crash replay, dense and hybrid JOINs, compact & reopen)")


if __name__ == "__main__":
    main()
