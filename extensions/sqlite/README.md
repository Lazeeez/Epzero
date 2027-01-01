# `sqlite-epzero` — Loadable SQLite3 Extension

Use Epzero's C++20 SIMD HNSW + Okapi BM25 hybrid search and crash-safe CRC32C WAL directly inside SQLite queries—composable with SQLite's built-in `json_each()` for full SQL `JOIN`s.

## Transactions

**SQLite rollback does not undo direct calls to epzero_upsert or epzero_remove.**
These scalar functions mutate a separate store. A rolled-back row can still
occupy a search result slot, even if an SQL join hides it.

For rollback-safe edits, use the [Python projection helper](transactional_sync.py)
with one consumer and a dedicated persistent index. The helper and its test
are included in the `sqlite/` directory of C API builds from this revision.
Put that directory on the Python import path. Use a SQLite build with
extension loading support. Keep the native libraries together in `lib/`.
On Linux and macOS retain both the unversioned and versioned libraries
(`libepzero_c.so.1` or `libepzero_c.1.dylib`). On Windows, `load_epzero`
loads the adjacent `epzero_c.dll` without changing
`PATH`. Only pass a trusted extension path. The helper disables extension
loading after initialization.

```python
import sqlite3
from transactional_sync import install, load_epzero, search_committed, search_hybrid_committed

conn = sqlite3.connect("documents.sqlite")
load_epzero(conn, "./lib/libsqlite_epzero.so")  # Linux. Use sqlite_epzero.dll on Windows.
conn.execute("SELECT epzero_open('docs', './docs-index', 4, 'cosine', 1)")
install(conn)
with conn:
    conn.execute("INSERT OR REPLACE INTO documents VALUES (?, ?, ?)",
                 (42, "[1,0,0,0]", "checkout runbook"))
print(search_committed(conn, "[1,0,0,0]", k=1))
print(search_hybrid_committed(conn, "[1,0,0,0]", "checkout", k=1, text_w=2.0))
conn.close()
```

`install` creates the schema and queues any existing documents on first setup.
Run it again on upgrade to migrate the queue triggers and preserve progress.
Multiple UPSERTs of one ID coalesce into one queued edit. The triggers record changes in the
document transaction, so rollback and savepoints apply to the queue too.
Use a consumer connection outside an active transaction with
`read_uncommitted` off. Direct mutations of the same index bypass the queue.

`search_committed` and `search_hybrid_committed` each project at most ten batches of 100 IDs by default.
Hybrid search requires a text-enabled store. Both search only if the queue is empty in the statement's SQLite
snapshot. A later commit can enqueue more work. Set `max_batches=0` to
check freshness without doing any projection. If work remains they raise
`ProjectionBusy`. Retry after draining more batches. Invalid vectors or
storage errors propagate to the caller and leave the batch queued.

`progress(conn)` returns the submitted edit count, the last fully applied edit
count and the number of queued IDs. The applied count advances only when a
flush and acknowledgement leave the queue empty. Counts start when the
progress triggers are installed. Read from a separate connection to observe
only committed changes.

For background synchronization call `drain(conn, limit=100)` until it returns
zero. It copies a snapshot, updates Epzero and flushes without holding a
SQLite writer lock. A short transaction then acknowledges only IDs whose
embedding and body still match that snapshot. The return value counts
projected IDs, including any that need another pass. Edits to one ID can
coalesce. Keep batches small to bound memory and writer lock time.

The stores remain eventually consistent. Raw searches can see a partial
projection after an error. Use one consumer for all drain and fresh search
calls. Multiple independent writers can edit the SQLite documents. A new
index for an existing queue needs an explicit rebuild, for example
`INSERT OR IGNORE INTO pending_vectors SELECT id FROM documents` followed
by a commit and drain into an empty index.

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
