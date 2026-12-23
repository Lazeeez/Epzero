# Included features

[Documentation](README.md) · [Python recipes](python-recipes.md) · [Known limitations](limitations.md)

What is in OSS 1.4.0, by area. For working examples, start with the [recipes](python-recipes.md).

## Kinds of search

| Search | Use it for | Details |
| --- | --- | --- |
| Dense (`Index`) | Embeddings | Builds the graph and picks settings for a recall target. `add_int8()` takes 8-bit vectors directly. |
| Keyword (`TextIndex`) | Exact words | BM25 with Unicode case folding, pairs of characters for Chinese, Japanese and Korean, `"exact phrases"`, `prefix*` and limited fuzzy matching (`term~`, `max_edits`). |
| Sparse (`SparseIndex`) | SPLADE, BGE-M3, BM42 | Block-Max WAND. Cleans up on its own once most entries are deleted. |
| Multi-vector (`MultiVectorIndex`) | ColBERT, ColPali | MaxSim on 32-bit or 8-bit vectors, with a graph over centroids as the first stage. |
| Binary (`BinaryIndex`) | 1-bit codes | Hamming distance, 32 times smaller than 32-bit floats. Parallel adds and searches, and filtered search from float vectors. |

A `Collection` combines these, stores document IDs and text, merges keyword and vector results, and can rerank with
ColBERT. It works with snapshots and with durable folders.

## Filters

- **Conditions:** equality, ranges, `$in`, `$nin`, `$exists`, `$prefix`, `$contains` (add `$icase` to ignore case), and
  `$and`, `$or`, `$not`.
- **Lists:** `$contains_any` and `$contains_all`.
- **Places:** `$geo_radius` on `{"lat": ..., "lon": ...}`, with exact distances.
- **Changes and counts:** `patch()`, `update_metadata()`, `update_metadata_many()` (all or nothing), `count()`, `facets()`
  and `stats()`.
- **Speed:** prefix searches use a sorted index. `Metadata.enable_trigram_index(field)` speeds up `$contains` on one field
  and costs extra memory. `Index.build_payload_links(groups)` helps category filters that keep about 0.5–10% of items.

## Durable storage

`Collection.open()` pairs a write-ahead log for vectors with one for documents. Both carry checksums. It grows on its own,
writes checkpoints and compacts while open. When several threads write with full syncing, their writes share one disk sync,
up to 64 at a time.

## HTTP server

`epzero-serve` needs no packages beyond Epzero itself. It offers a REST API described by OpenAPI 3.0, bearer tokens, TLS, Prometheus
metrics at `/metrics`, and limits on request size and time.

## GPU (CUDA, source build only)

Build with `EPZERO_BUILD_CUDA=ON`, or `AUTO` to use CUDA when it is found.

| Class | What it does |
| --- | --- |
| `GpuIndex` | Exact search with removal, replacement, compaction and filters |
| `GpuHnswIndex` | Graph search with `ef` up to 1024, optional 8-bit storage (`use_sq8=True`) and reranking on the GPU (`rerank_on_gpu=True`) |
| `MultiGpuIndex`, `MultiGpuHnswIndex` | The same, split across several GPUs |

PCA and exact neighbors for building can also run on the GPU.

## Processor support

On x86-64, Epzero picks AVX2, AVX-VNNI, AVX-512 or AVX-512 VNNI code when it starts. On ARM64 it uses NEON, and the faster
ARMv8.2 dot-product instructions where the processor has them (Graviton 2 and later, Ampere Altra, Apple Silicon).

## Cluster (experimental)

- **`epzero-node`** holds shards. Storage: `--quantization none|sq8|rabitq`, `--nav-dim`, `--code-bits`, `--half-vectors`, `--multivector-dim`, `--no-auto-grow`. Safety:
  `--min-in-sync-replicas`, `--auth-token`, `--tls-cert`, `--tls-key`, `--tls-ca`.
- **`epzero-router`** offers the search types at `/v1/{sparse,multivector,binary}/*` and maintenance at `/v1/admin/*`. It
  talks to nodes over TLS with a token (`-node-tls-ca`, `-node-auth-token-file`).
- **When a node fails**, the router switches to the copy. Shard epochs and `-min-isr` keep an old primary from accepting
  writes; `-strict-failover` and `WriteConcernQuorum` make this stricter. Reads can be hedged or strongly consistent.
  See [consistency](consistency.md) and [the cluster design](architecture.md#cluster).
