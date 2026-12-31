# `sqlite-epzero` — Loadable SQLite3 Extension

Use Epzero's C++20 SIMD HNSW + Okapi BM25 hybrid search and crash-safe CRC32C WAL directly inside SQLite queries—composable with SQLite's built-in `json_each()` for full SQL `JOIN`s.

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
