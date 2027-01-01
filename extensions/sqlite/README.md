# `sqlite-epzero` — Loadable SQLite3 Extension

Use Epzero's C++20 SIMD HNSW + Okapi BM25 hybrid search and crash-safe CRC32C WAL directly inside SQLite queries—composable with SQLite's built-in `json_each()` for full SQL `JOIN`s.

## Transactions

**SQLite rollback does not undo direct calls to epzero_upsert or epzero_remove.**
These scalar functions mutate a separate store. A rolled-back row can still
occupy a search result slot, even if an SQL join hides it.

For rollback-safe document edits, use the [Python outbox example](transactional_sync.py).
Run `conn.executescript(SCHEMA)` once during setup, then edit `documents`
in ordinary SQLite transactions. After commit, call `drain(conn)` until it
returns zero, with the Epzero store open as `docs`. The triggers queue IDs
in the same transaction as the document. Rolling back discards those edits.

`progress(conn)` returns the submitted edit count, the last fully applied edit
count and the number of queued IDs. The applied count advances only when a
flush and acknowledgement leave the queue empty. Counts start when the
progress triggers are installed. Read from a separate connection to observe
only committed changes.

This is eventual consistency. Search can lag until the queue drains. A failed
batch can leave a partial projection, so retry before serving fresh results.
Use a persistent SQLite database and one consumer. Each batch holds a writer
lock through the Epzero flush. Keep batches small and backfill the queue
explicitly for documents created before the triggers were installed.

## Build

Built automatically alongside `epzero_c` when `-DEPZERO_BUILD_SQLITE_EXT=ON` (default when `-DEPZERO_BUILD_C_API=ON`):

```bash
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DEPZERO_BUILD_C_API=ON -DEPZERO_BUILD_SQLITE_EXT=ON
cmake --build build --target epzero_c sqlite_epzero
```

## Example (Python `sqlite3`)

```python
import json, sqlite3, struct

conn = sqlite3.connect(":memory:")
conn.enable_load_extension(True)
conn.load_extension("./build/libsqlite_epzero")

conn.execute("CREATE TABLE docs(id INTEGER PRIMARY KEY, title TEXT)")
conn.execute("INSERT INTO docs VALUES (1, 'Checkout Error E-1042'), (2, 'Refund Policy')")

conn.execute("SELECT epzero_open('docs', './epzero_docs_idx', 4, 'cosine', 1)")
conn.execute("SELECT epzero_upsert('docs', 1, '[1.0, 0.0, 0.0, 0.0]', 'checkout error E-1042', '{\"kind\":\"runbook\"}')")
conn.execute("SELECT epzero_upsert('docs', 2, ?, 'refund policy guide', '{\"kind\":\"faq\"}')",
             (struct.pack('<4f', 0.9, 0.4, 0.0, 0.0),))  # JSON array OR packed float32 BLOB

rows = conn.execute("""
    SELECT d.id, d.title, json_extract(h.value, '$.score') AS rrf_score
    FROM json_each(epzero_search_hybrid('docs', '[0.9, 0.4, 0.0, 0.0]', 'E-1042', 2, 32, 1.0, 2.0)) AS h
    JOIN docs d ON d.id = json_extract(h.value, '$.id')
    ORDER BY rrf_score DESC
""").fetchall()
print(rows)
```

## SQL Functions

| Function | Description |
|---|---|
| `epzero_version()` | Returns the linked Epzero engine version |
| `epzero_open(name, dir, dim [, metric [, enable_text]])` | Opens or creates a durable store under connection handle `name` |
| `epzero_upsert(name, id, vec_json_or_blob [, text [, meta_json]])` | Upserts dense vector (JSON array or packed little-endian `float32` BLOB), optional text & metadata |
| `epzero_remove(name, id)` | Tombstones `id` across dense, BM25, and metadata stores |
| `epzero_search(name, query, k [, ef])` | Dense HNSW search returning JSON `[{"id":...,"score":...}]` |
| `epzero_search_hybrid(name, query, text, k [, ef [, vec_w [, text_w]]])` | Hybrid HNSW + BM25 RRF search returning JSON |
| `epzero_health(name)` | Returns JSON health and layer-0 in-degree stats |
| `epzero_flush(name)` / `epzero_compact(name)` / `epzero_close(name)` | WAL flush, compaction, and handle cleanup (auto-closed on disconnect) |
