# epzero

**OSS 1.3.0** · Retry an import with `batch_id` or `epzero-collection upsert --batch-id`.
Preview maintenance with `collection.maintain(dry_run=True, max_refine_nodes=5000)`.
Back up the closed collection before upgrading, including both retry ledgers when present.
Performance figures apply to the versions measured.

An HNSW vector search library written from scratch in C++20, with Python bindings.

The [Python 1.0 contract](https://github.com/Lazeeez/Epzero/blob/main/docs/python-1.0-contract.md) describes the supported APIs, tested platforms, snapshot migration and concurrency limits. The distributed cluster and browser demo are experimental.

**Performance evidence:** numerical comparisons below are maintainer-run experiments, not independent benchmark rankings. See the [reproduction guide](https://github.com/Lazeeez/Epzero/blob/main/BENCHMARKS.md) for versions, settings and limitations.

- **Configures itself:** `epzero.build(vectors)` picks compression, the graph build and the search
  effort for your data and recall target, times memory prefetching on your CPU, saves the choices
  inside the index and tells you why it made each one. Any setting can be overridden.
- **Fast search:** hand-written SIMD kernels (AVX2, AVX-VNNI, AVX-512, NEON, ARMv8.2 SDOT) chosen
  at runtime, 8-bit and 4-bit SQ8/RaBitQ quantization, an optional walk on principal directions, and
  lock-free reads. On dedicated Intel Xeon Gold 6226 and AMD EPYC 7513 servers, one thread, at equal
  recall: 1.4-4.2× the queries per second of Glass, the fastest library we compared, on GIST1M,
  OpenAI DBpedia and DEEP10M, and 1.0-1.3× on GloVe-100 (with each dataset's best settings; see the
  project's scoreboard for every loss).
- **Optional native CUDA GPU backend:** build with `-DEPZERO_BUILD_CUDA=AUTO|ON` for `GpuIndex`
  (FP32/FP16 Tensor-Core GEMM exact search), `MultiGpuIndex`, `GpuHnswIndex` (warp-cooperative GPU
  HNSW traversal with live `add_batch()`, VRAM `compact()`, 4× SQ8 traversal + on-GPU FP16/FP32
  exact top-K rerank, `ef` up to 1024), `MultiGpuHnswIndex`, zero-rebuild `Index.to_gpu()`, and
  cuBLAS PCA/exact-kNN offload. CPU-only builds have zero CUDA dependencies.
- **Native multi-modal retrieval:** dense vectors + `TextIndex` v2 (BM25 with English stemming,
  UTF-8 Latin/Cyrillic folding, CJK bigrams, `"phrase"`, `prefix*`, fuzzy `~`) + `SparseIndex`
  (Block-Max WAND for SPLADE/BGE-M3/BM42) + `MultiVectorIndex` (ColBERT/ColPali MaxSim in FP32 or
  4× SQ8 with centroid HNSW pruning) + `BinaryIndex` (32× bit-packed Hamming HNSW with hardware
  POPCNT) + direct `Index.add_int8()`, all integrated into `Collection` and `epzero-serve`.
- **Metadata v2 & payload-aware links:** typed fields (`str`, `int`, `float`, `bool`, `list[str]`,
  `list[int]`, `{"lat", "lon"}` geo coordinates), exact/range/`$in`/`$nin`/`$exists`/`$prefix`/
  `$contains` (with opt-in 3-gram indexing), array `$contains_any`/`$contains_all`, Haversine
  `$geo_radius`, compound `$and`/`$or`/`$not`, in-place `patch()`, `facets()`/`stats()`, and
  `Index.build_payload_links()` shortcut edges for selective categorical filters.
- **Filtered search that picks its own strategy:** an exact scan, a filtered graph walk, or a
  two-hop walk (the idea behind ACORN), chosen per query by a cost model.
- **Recall you can see:** `RecallGuard` measures recall on a sample of live queries with a
  confidence interval and moves the search effort to hold a target; `explain()` says why any given
  item was not returned. With `per_query=True` each query also stops as soon as its answer settles,
  so easy queries cost less and hard ones search further.
- **Retrieval evaluation:** `epzero.ir` keeps documents under string ids, runs dense, keyword and
  hybrid retrieval, writes TREC run files and scores them against relevance judgements exactly as
  trec_eval does. On BEIR with all-MiniLM-L6-v2, hybrid reaches nDCG@10 0.713 on SciFact and 0.354 on
  NFCorpus, above either half alone.
- **Durable & servable:** `Database` (CRC32C leader/follower group-commit WAL + checkpoints),
  `Collection.open()` (crash-safe WAL-backed dense + text + metadata + sparse + multivector +
  binary collections), and the zero-dependency `epzero-serve` / `EpzeroServer` HTTP/REST server
  (OpenAPI 3.0, Bearer auth, native TLS, Prometheus `/metrics` and multimodal endpoints).
- **8-bit & 4-bit quantization:** SQ8 with exact re-ranking (stopped early per query), automatic
  4-bit SQ8 on flat high-dimensional spaces (`nav_dim == 0`, `dim >= 256`, `recall <= 0.96`),
  `BuildPreset` (`balanced`/`fast`/`streaming`/`high_recall`), and 4-bit Extended RaBitQ
  (`keep_vectors=False`, ~7.5× RAM compression).
- **Stays accurate as data changes:** `health()` says when an index needs recalibrating,
  requantizing, compacting or refining, `epzero.auto_maintain()` / `collection.maintain()` runs
  the needed fixes automatically, and `auto_shift_fallback=True` rescues severely shifted queries
  online with zero sample queries (reported via `search_stats()`).
- **LangChain, LlamaIndex and Haystack** stores, each passing its framework's own test suite,
  reading vectors directly from the engine and persisting native index files directly.

```bash
pip install epzero                 # the engine
pip install "epzero[langchain]"    # plus the LangChain vector store
pip install "epzero[llamaindex]"   # plus the LlamaIndex vector store
pip install "epzero[haystack]"     # plus the Haystack document store and retriever
```

## Quick start: let it configure itself

```python
import numpy as np
import epzero

vectors = np.random.rand(100_000, 768).astype(np.float32)
index = epzero.build(vectors, metric="cosine")       # chooses every setting (below)
labels, distances = index.search(vectors[:5], k=10)  # at the effort calibrated for recall 0.95
print(index.plan)                                    # what it chose, and why
```

`build` decides from the data: 8-bit compression, whether to walk on principal directions (high
dimensions with a concentrated spectrum), the build passes, the re-rank, and the beam width that
reaches your recall target, measured on rows held out of the graph. From the machine: the SIMD
kernel, the prefetch setting (timed on this CPU) and every core. Change anything:

```python
index = epzero.build(vectors, metric="cosine", recall=0.99)           # a different target
index = epzero.build(vectors, metric="cosine", preset="fast")         # or "balanced", "streaming", "high_recall"
index = epzero.build(vectors, metric="cosine", queries=my_queries)    # calibrate on real queries
index = epzero.build(vectors, metric="cosine", nav_dim=0, refine=False, M=32)  # override choices
plan = epzero.plan(vectors, metric="cosine")         # look before building, edit, then pass it in
index = epzero.build(vectors, plan=plan.replace(ef_construction=400))
labels, distances = index.search(queries, k=50, ef=200)               # per-call overrides
index.save("my.epz")                                 # the settings and reasons are saved inside it
index = epzero.Index.load("my.epz")                  # search() uses them again
```

`build` returns an ordinary `epzero.Index`: filters, deletes, `explain()` and `RecallGuard` all use
its settings. A saved index re-applies its prefetch setting only on the same kind of CPU (call
`tune_prefetch()` on another). The decisions are made in the C++ engine (`epzero/auto.h`), so C++
users get the same `build_auto()`.

If your queries differ from your data (text queries against image vectors, say), pass a few
hundred of them as `queries=`: recall calibrated on data rows is optimistic for those.

**Metadata v2 & payload-aware links.** Scalar, array, and geo fields per label, filtered in the engine:

```python
meta = epzero.Metadata()
meta.enable_trigram_index("title")
meta.set_many(labels, [
    {"source": "faq", "year": 2024, "tags": ["billing", "eu"], "loc": {"lat": 37.77, "lon": -122.42}, "title": "Invoice FAQ"},
    ...,
])
allowed = meta.select({"$and": [
    {"source": ["faq", "docs"], "year": {"$gte": 2022}},
    {"tags": {"$contains_any": ["billing"]}},
    {"loc": {"$geo_radius": {"lat": 37.78, "lon": -122.41, "radius_m": 5000}}},
    {"title": {"$contains": "invoice", "$icase": True}},
]})
labels, distances = index.search(queries, k=10, filter=index.filter(allowed))
index.build_payload_links([faq_labels, docs_labels])  # intra-group shortcut edges
```

**Multi-modal retrieval, CUDA GPU, durable WAL collections & HTTP/REST server:**

```python
# Sparse vectors (SPLADE / BGE-M3 / BM42) with exact Block-Max WAND
sparse = epzero.SparseIndex()
sparse.add(0, np.array([12, 88], dtype=np.uint32), np.array([1.4, 0.9], dtype=np.float32))
s_labels, s_scores = sparse.search(np.array([12], dtype=np.uint32), np.array([1.0], dtype=np.float32), k=10)

# ColBERT / ColPali late-interaction MaxSim (FP32 or 4x compressed SQ8)
mv = epzero.MultiVectorIndex(dim=128, metric="cosine", quantize_sq8=True)
mv.add(0, doc_tokens)                                # shape (n_tokens, 128)
m_labels, m_scores = mv.search(query_tokens, k=10)

# 32x bit-packed Binary Hamming HNSW (hardware POPCNT) & direct int8 ingestion
binary = epzero.BinaryIndex(dim_bits=1024)
binary.add_float(vectors)
b_labels, b_dists = binary.search_float(queries, k=10)

# Optional native CUDA GPU backend (when built with -DEPZERO_BUILD_CUDA=ON)
if epzero.gpu_available():
    gpu = index.to_gpu(use_sq8=True, rerank_on_gpu=True)  # 4x SQ8 traversal + on-GPU FP16 exact rerank
    g_labels, g_dists = gpu.search(queries, k=10, ef=64)

# Crash-safe multi-modal WAL collection (Database WAL + docs.wal) & zero-dependency REST server
col = epzero.Collection.open("./my_collection", dim=768, text=True, sparse=True, multivector_dim=128, binary=True,
                            embedding={"model": "nomic-embed-text-v1.5", "revision": "abc123"})  # checked on reopen
col.add(["doc-1"], vectors[:1], texts=["hello world"], metadatas=[{"lang": "en"}],
        batch_id="import-0001")                      # a retried batch with the same id is applied once
print(col.maintain(dry_run=True)["planned"])         # what maintenance would do, and how much
col.maintain()                                       # zero-knob health-driven maintenance
col.checkpoint()
print(epzero.estimate_memory(10_000_000, 768))       # steady-state, build-peak and compaction-peak bytes
# CLI server with OpenAPI 3.0 (/openapi.json), native TLS, Prometheus /metrics, and Bearer auth:
# epzero-serve --data-dir ./my_collection --port 8080 --auth-token "$TOKEN"
```

**After the build.** An index keeps changing. A batch that takes it past twice the size its beam
width was calibrated at recalibrates it on a few hundred of the batch's own rows (`add(..., recalibrate=False)`
to opt out); smaller batches and everything else are yours to check:

```python
print(index.health())          # growth since calibration, deleted share, code error, fit of the directions, advice
report = epzero.auto_maintain(index, queries=queries)  # closed-loop compact / retrain_nav / refine_links / recalibrate
labels, dists, stats = index.search_stats(queries, k=10)  # includes shift_fallbacks & shift_fallback_rate
print(index.check_queries(queries))   # do these queries look like the data? (text vs images: no)
index.recalibrate(queries)     # re-measure the beam width on real queries; saved in the profile
index.requantize()             # vectors drifted outside the 8-bit codes' ranges: refit and reconnect
guard = epzero.RecallGuard(index, sample_rate=0.01)   # or measure live recall and adjust as you go
```

When later vectors drift outside the ranges the 8-bit codes were fitted on, they are clipped and
the graph links chosen for them suffer: in a synthetic test with a 4 sd drift, the beam width needed
for recall 0.95 went from 12 to 200. `requantize()` refits the codes and reconnects the graph in about half a rebuild's
time, back to 12.

**An index that keeps growing.** In a graph index, a vector inserted early keeps gaining incoming links
from everything added near it later, and one inserted late has had no time to. So the newest vectors are
found less often than in a fresh build of the same data. Two options make an index grown in batches
behave like a rebuild:

```python
index = epzero.build(vectors, extra_backlinks=8)     # each insertion is also linked from 8 nearby nodes
...
first = len(index)                                   # before a batch (nothing removed since)
index.add(batch, labels=batch_labels)
index.refine_links(ef=100, first=first)              # at a checkpoint: reconnect the batch, all cores

index = epzero.Index.load(path)
index.set_extra_backlinks(8)                         # not saved with the index: set it again after load
```

Both are off by default. A one-off build gains nothing from them; they are for indexes that keep
growing. The checkpoint refine visits only the vectors added since `first`, so it takes a small
fraction of a rebuild's time.

## Configured by hand

```python
vectors = np.random.rand(100_000, 128).astype(np.float32)
index = epzero.Index(dim=128, metric="l2", max_elements=100_000, M=16, ef_construction=200)
index.add(vectors)                                   # labels 0..n-1 (or pass labels=); grows as needed

labels, distances = index.search(vectors[:5], k=10, ef=64)

# Filtered search: compile the allowed labels once, reuse across queries.
allowed = index.filter(np.arange(0, 100_000, 50))
labels, distances = index.search(vectors[:5], k=10, filter=allowed)

# Hold recall at 0.95 as the workload drifts, checking 1% of queries; per_query=True lets each
# query stop once its answer settles (cheaper for the same recall).
guard = epzero.RecallGuard(index, target=0.95, sample_rate=0.01, reference_ef=1024, per_query=True)
labels, distances = guard.search(vectors[:5], k=10)
print(guard.report())

# Optional: measure the best memory-prefetch setting for this machine and data (not saved).
index.tune_prefetch(vectors[:500])

index.save("vectors.epzero")
index = epzero.Index.load("vectors.epzero")

# Hybrid: keyword search on the same labels, merged with the vector search (optional native filter).
text = epzero.TextIndex()
text.add(None, documents)                            # labels 0..n-1, matching the index
labels, scores = epzero.hybrid_search(index, text, query_vector, "error E-1042 at checkout", k=10)
labels, scores = epzero.hybrid_search(index, text, query_vector, "error E-1042", k=10, filter=allowed_labels)
```

## LangChain

```python
from langchain_openai import OpenAIEmbeddings
from epzero.langchain import EpzeroVectorStore

store = EpzeroVectorStore.from_texts(texts, OpenAIEmbeddings(), metadatas=metadatas)
store.similarity_search("how do I reset my password?", k=4, filter={"source": "faq"})
store.max_marginal_relevance_search("pricing", k=4, fetch_k=20)
store.hybrid_search("error E-1042 at checkout", k=4)   # keywords + vectors
retriever = store.as_retriever(search_kwargs={"k": 8})

store.save_local("./store")
store = EpzeroVectorStore.load_local("./store", OpenAIEmbeddings())
```

Metadata filters are a dict of required values (a list means "any of"), or a callable on the
metadata. They are compiled into an Epzero filter, so both similarity search and `hybrid_search()`
filter natively in C++ instead of over-fetching and discarding. Vectors stay in the engine (no
duplicate Python vector array), and `save_local()`/`load_local()` persist native `index.epzero`,
`keywords.epzero` and `metadata.epzero` directly. The store passes LangChain's standard
vector-store test suite.

## LlamaIndex

```python
from llama_index.core import StorageContext, VectorStoreIndex
from epzero.llamaindex import EpzeroVectorStore

store = EpzeroVectorStore(metric="cosine")
index = VectorStoreIndex.from_documents(documents, storage_context=StorageContext.from_defaults(vector_store=store))
index.as_query_engine().query("How do I reset my password?")
store.persist("./epzero-store")        # EpzeroVectorStore.from_persist_path("./epzero-store")
```

Metadata filters (`==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `nin`, combined with AND or OR) run in the
engine, as do `doc_ids` and `node_ids`; `delete_ref_doc` removes a document's nodes. Vectors stay
in the engine and `persist()`/`from_persist_path()` save and load `index.epzero` directly without
rebuilding HNSW on load.

## Haystack

```python
from haystack import Pipeline
from epzero.haystack import EpzeroDocumentStore, EpzeroEmbeddingRetriever

store = EpzeroDocumentStore(metric="cosine")
store.write_documents(documents)       # Documents with embeddings
pipeline = Pipeline()
pipeline.add_component("retriever", EpzeroEmbeddingRetriever(document_store=store, top_k=5))
pipeline.run({"retriever": {"query_embedding": embedding,
                            "filters": {"field": "meta.lang", "operator": "==", "value": "en"}}})
```

Filters use Haystack's syntax and run in the engine wherever that gives exactly Haystack's answer;
the rest (ranges on dates, `None`) go to Haystack's reference implementation. The store passes
Haystack's document-store test suite.

## Retrieval evaluation

```python
from epzero import ir

corpus, queries, qrels = ir.load_beir("scifact")              # a BEIR dataset folder
collection = ir.Collection.build(list(corpus), doc_vectors, texts=list(corpus.values()), metric="cosine")
run = collection.retrieve(list(queries), vectors=query_vectors, texts=list(queries.values()),
                          k=100, mode="hybrid")                # or "dense", "keyword"
ir.write_run(run, "run.txt", tag="my-system")                  # TREC format, for CLEF or TREC
print(ir.evaluate(run, qrels))                                 # nDCG@10, R@100, MAP, MRR@10
```

`evaluate` matches trec_eval (tested against it, ties included) and also takes `per_query=True` and
measures like `P@5` or `nDCG@20`. Documents can be added, replaced and removed by id, and a collection
saves to a folder. `Collection.add` validates vectors and text before changing existing documents,
and stages replacements before removing their old records. A failed native insertion is cleaned up
but can leave graph tombstones; this is not a durable document transaction.

`collection.save(folder)` publishes vectors, text and document IDs as one generation through an
atomic manifest replacement. A failed save before publication leaves the previous snapshot readable.
`ir.Collection.load(folder)` also reads legacy folders. Saves retain old and unfinished generations,
so budget disk space for full snapshots. Wrapper operations on one Collection object are serialized.
Loads, saves and cleanup coordinate through a folder lock; direct native index access still needs
caller coordination. Separate loaded objects remain last-writer-wins when saved.
Windows folder locks also serialize readers and can time out under contention.
See [collection snapshot semantics](../../docs/file-format.md#collection-snapshots) for recovery,
compatibility and platform limits.

## Local collection command

The source package installs `epzero-collection` (also available as `python -m epzero.collection_cli`).
Provide one JSON object per line in `documents.jsonl`, using embeddings from your chosen model:

```json
{"id":"guide","vector":[1,0],"text":"Getting started with local search"}
{"id":"backup","vector":[0,1],"text":"Saving and restoring your documents"}
```

```bash
epzero-collection build ./documents documents.jsonl --metric cosine
epzero-collection query ./documents --vector '[1,0]' --k 2
epzero-collection query ./documents --mode keyword --text 'saving documents' --k 2
epzero-collection upsert ./documents updates.jsonl
epzero-collection remove ./documents guide
epzero-collection inspect ./documents
epzero-collection compact ./documents --threads 1    # rebuild the graph without tombstones, then save
epzero-collection prune ./documents --keep 2          # preview sizes and generation names
epzero-collection prune ./documents --keep 2 --apply  # explicit cleanup
```

`build` requires a new folder; `upsert` replaces matching IDs. Updates and removals hold a folder
lock across loading, mutation and saving, so cooperating CLI writers cannot overwrite each other's
updates. Inputs must have unique IDs, finite vectors of equal dimension, and text for every row or
none. Use the same embedding model and dimensions for documents and queries. Inputs are loaded into
memory; this command does not generate embeddings or provide a hosted search service.

`inspect` reports live documents, historical allocation counters (`label_slots` and
`retired_label_slots`), `live_label_entries`, native tombstones, capacity, estimated native bytes and
snapshot disk bytes. Historical counters are not allocated Python slots: the live-label maps and
version-2 metadata contain only live entries. Native bytes exclude Python and process overhead.
Cleanup keeps the committed snapshot plus
the newest unreferenced generations; those extras may include interrupted saves. Do not delete the
`.collection.lock` file or run cleanup alongside older library versions that do not acquire it.

`compact` removes graph tombstones and unused keyword storage through a rebuild and publishes the result under the same folder
lock as an update. It keeps document IDs and keyword data, but can change approximate search results.
It temporarily holds both graphs and text indexes and retains the next-label counter. Native
capacity is retained by default; `compact --shrink-capacity` reserves only the live graph size
(one slot for an empty collection). Later inserts can grow it again.
It rebuilds the live-label maps to release excess Python hash-table capacity. Its JSON report
distinguishes removed tombstones, live metadata entries and estimated native memory.
Compaction and snapshot cleanup serve different purposes; old snapshots remain until explicitly pruned.
The Python equivalent is `collection.compact(threads=1)`, followed by `collection.save(folder)`.
Pass `shrink_capacity=True` to reclaim graph capacity. `inspect` includes `text_storage`: live
documents, document slots, stored/live terms and postings. These counts are not process RSS.
The text index also reclaims dead vocabulary during its existing automatic cleanup trigger.

### From text to a searchable collection

From the repository root, install `pip install "./engine[embeddings]"` and supply an already downloaded Sentence Transformers
model directory. Input `texts.jsonl` contains one `{"id":"guide","text":"Your text"}` per line.

```bash
epzero-collection embed texts.jsonl vectors.jsonl --model ./models/my-encoder --batch-size 32
epzero-collection build ./documents vectors.jsonl --metric cosine
epzero-collection encode-query 'How do I save my documents?' --model ./models/my-encoder
epzero-collection query ./documents --vector '[paste the vector printed above]' --k 5
epzero-collection query ./documents --mode keyword --text 'save documents' --k 5
```

The encoder runs locally on CPU by default (`--device` selects another device). No model is
downloaded implicitly. Use the same model snapshot for documents, updates and queries; use
`--prefix` for a model's required document/query instructions. The model's default prompt is
disabled so the explicit prefix controls the input. Long texts follow the model's truncation
behavior: split them into meaningful chunks with stable IDs before ingestion. Source text is
retained for keyword indexing; query output returns IDs and scores, not stored source passages.
The collection does not persist or enforce encoder identity, so retain the model/configuration
with your application. [Sentence Transformers API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html).

`embed` batches text and vectors, retaining an ID set to reject duplicates. It refuses an
existing output file and publishes atomically only after encoding succeeds (via hard link on
POSIX and atomic no-overwrite rename on Windows). Collection `build` still loads the vector JSONL
into memory. The Python API `epzero.ingest.encode_jsonl(input, output, encode)` accepts any callable
that returns a finite, nonzero vector for each supplied text, without requiring this optional model
dependency. Embedding quality and source-document chunking remain application choices.

New saves use collection metadata version 2. Legacy folders and version-1 snapshots load without
changing native labels or keyword data; saving upgrades their metadata. Older collection readers
cannot read version 2. Migration can temporarily require memory for the old dense label array.
The fix bounds metadata entry count by live documents, not total process memory under arbitrary
updates; native capacity, text vocabulary and retained snapshots have separate storage costs.
Sparse maps have more overhead per live entry than a dense array, so the benefit is strongest after
replacement/deletion history accumulates; a newly built collection may use more metadata bytes.

## Platforms & Editions

Wheels for Linux (x86-64 and ARM64, glibc 2.28+), macOS (Apple silicon and Intel) and Windows (x64), Python 3.10 to 3.13. Elsewhere, `pip install epzero` builds from source (CMake 3.20+, a C++20 compiler).

- **Epzero Open Source (`epzero`, MIT):** This package on PyPI.
- **Epzero Pro (`1.3.0`, Proprietary):** Commercial edition adding the `SAH-SQ4` coupled subspace-rotated 4-bit engine, single-file disk-tiered `v7 mmap` with async prefetch and crash-safe `overlay.wal`-backed writable `MmapOverlay` (wired into `Collection.open(..., mmap_overlay=True)`, `epzero-serve`, and `epzero-node --mmap-overlay`), GPU-accelerated `SAH-SQ4` training/bridging, C++ automatic 4-bit/8-bit fallback (`measure_quantization`), and online Pro cluster RPCs (`RetrainSah`, `BridgeQueries`, `CheckQueries`), drop-in compatible with the `epzero` Python API. Inquiries: `licensing@epzero.dev`.

Live demo, benchmarks and design notes: https://epzero.dev/ · MIT license.
