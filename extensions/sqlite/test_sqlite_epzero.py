"""End-to-end test for the sqlite-epzero loadable SQLite3 extension."""
from __future__ import annotations

import json
import os
import sqlite3
import struct
import sys
import tempfile
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: test_sqlite_epzero.py <path-to-libsqlite_epzero>")
    ext_path = str(Path(sys.argv[1]).resolve())

    with tempfile.TemporaryDirectory(prefix="sqlite_epzero_test_") as tmp:
        store_dir = str(Path(tmp) / "store")
        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        conn.load_extension(ext_path)

        ver = conn.execute("SELECT epzero_version()").fetchone()[0]
        assert ver == "1.4.1", f"unexpected version: {ver}"

        conn.execute("CREATE TABLE docs(id INTEGER PRIMARY KEY, title TEXT)")
        conn.execute("INSERT INTO docs VALUES (1, 'Checkout Error E-1042'), (2, 'Refund Policy'), (3, 'Tokyo Deployment')")

        count = conn.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (store_dir,)).fetchone()[0]
        assert count == 0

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
        conn2.enable_load_extension(True)
        conn2.load_extension(ext_path)
        reopened = conn2.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (store_dir,)).fetchone()[0]
        assert reopened == 2, f"expected 2 persisted docs after reopen, got {reopened}"
        conn2.close()

    print("sqlite-epzero E2E test PASSED (dense JOIN, hybrid RRF JOIN, BLOB+JSON vectors, compact & reopen)")


if __name__ == "__main__":
    main()
