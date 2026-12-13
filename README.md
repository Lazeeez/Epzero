# Epzero

**OSS 1.3.0** · Retry an import with `batch_id` or `epzero-collection upsert --batch-id`.
Preview maintenance with `collection.maintain(dry_run=True, max_refine_nodes=5000)`.
Back up the closed collection before upgrading, including both retry ledgers when present.
Performance figures apply to the versions measured.

[Release wheel pilot on Fashion-MNIST](docs/fashion-cpu-20261212.md) · [VIBE submission](https://github.com/vector-index-bench/vibe/pull/24)

A vector database built from scratch in C++20: HNSW (Hierarchical Navigable
Small World) approximate nearest-neighbor search, with hand-written SIMD kernels,
8-bit quantization, lock-free concurrent search and memory-system tuning. **It
configures itself:** `epzero.build(vectors)` chooses the compression, the graph
build and the search effort for your data and recall target, and times its
memory prefetching on your CPU (`pip install epzero`).

## Install and search

Use a clean Python environment for each edition. Both distributions expose the same `epzero` import.

```bash
python -m pip install "epzero==1.3.0" numpy
```

```python
import epzero
import numpy as np

rng = np.random.default_rng(42)
vectors = rng.standard_normal((10000, 128), dtype=np.float32)
queries = rng.standard_normal((10, 128), dtype=np.float32)
index = epzero.build(vectors, metric="cosine")
labels, distances = index.search(queries, k=10)
print(labels[0])
```

Start with auto and evaluate recall on your own held-out queries before changing compression or search effort. For persistent collections, read the [deployment guide](docs/collection-deployment.md) and [limitations](docs/limitations.md).

## Editions

**OSS 1.3.0** is the MIT-licensed engine in this repository. It includes dense, sparse, multi-vector, binary and keyword search, metadata filters and persistent collections. The stable release scope is the embedded CPU library. CUDA requires a separate build. Test cluster, browser and GPU deployments on their intended platforms.

**Pro 1.4.0** is separately licensed and adds SAH-SQ4, disk-tiered indexes and a writable overlay. [Compare editions](https://epzero.dev/download#editions) before selecting a deployment.

## Release benchmarks

We measured OSS 1.3.0 and Pro 1.4.0 on Intel Xeon Gold 6226 with one search thread. Each number is median batch QPS across three builds. Each build had to reach at least 95% recall. A dash means fewer than three builds qualified. Bold marks the highest observed median.

| Dataset | k | OSS auto | Pro auto | Pro SAH4-half | Glass | Glass SQ4 | hnswlib | FAISS HNSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 10 | 1,512 | **1,526** | 1,290 | — | — | 1,103 | 1,044 |
| COCO | 100 | 1,073 | 1,056 | 656 | **1,282** | — | 800 | 746 |
| GIST | 10 | 3,078 | **3,207** | 3,088 | 467 | — | 282 | 210 |
| GIST | 100 | 1,110 | 1,169 | **1,560** | 458 | — | 155 | 146 |
| GooAQ | 10 | 15,777 | 15,261 | **16,613** | 14,325 | 16,320 | 4,685 | 4,313 |
| GooAQ | 100 | 4,475 | 4,370 | 4,854 | 2,865 | **5,394** | 1,464 | 1,753 |

**Choosing a configuration.** OSS auto exceeded hnswlib and FAISS HNSW in all six comparisons at this floor. Pro SAH4-half was fastest on GIST at k=100, but trailed both auto modes on COCO at that depth. Glass SQ4 led GooAQ at k=100 and Glass led COCO at k=100. These are maintainer measurements. The methods reached different recall levels, and small differences can change across builds.

[Achieved recall, latency and complete sweeps](docs/server-cpu-20261213.md) · [Separate Fashion-MNIST pilot on a private system](docs/fashion-cpu-20261212.md) · [Explore four recall floors](https://epzero.dev/benchmarks)

## Architecture

```mermaid
flowchart LR
  subgraph core["C++20 engine (engine/)"]
    HNSW["HNSW index<br/>lock-free search, SQ8/SQ4/RaBitQ,<br/>payload links, auto-config"]
    MODAL["Multi-modal & metadata<br/>BM25 · Sparse (BMW) · ColBERT<br/>Binary HNSW · Metadata v2"]
    SIMD["Compute kernels<br/>AVX2 · AVX-512 · VNNI · NEON/SDOT<br/>WASM SIMD128 · CUDA/cuBLAS"]
    DB["Database<br/>CRC32C group-commit WAL,<br/>checkpoints, snapshots"]
    HNSW --> SIMD
    MODAL -- "hybrid search, filters" --> HNSW
    DB --> HNSW
  end
  core --> PY["Python package (pybind11)<br/>epzero.ir · Collection.open() · epzero-serve<br/>auto_maintain · LangChain · LlamaIndex · Haystack"]
  core --> BENCH["Benchmarks (bench/)<br/>vs. Glass, hnswlib, FAISS,<br/>USearch, VSAG"]
  core --> WASM["WebAssembly<br/>threaded + single-threaded"]
  core --> NODE["epzero-node<br/>(gRPC: SQ8/RaBitQ, TLS/auth, ISR,<br/>maintenance & replicated sidecars)"]
  WASM --> SITE["Website (web/)<br/>Svelte 5, three.js, CLIP in the browser"]
  NODE --> ROUTER["Go router (cluster/)<br/>sharding, quorum/ISR, failover,<br/>TLS/auth, admin & multi-modal HTTP"]
  PIPE["Dataset pipeline (pipeline/)<br/>CLIP, UMAP, int8, prebuilt graph"] --> SITE
```

| Directory | Contents |
|---|---|
| [`engine/`](engine) | The C++ library: HNSW, SIMD kernels, quantization, `Database` (WAL), snapshots, tests, benchmarks, Python bindings, the gRPC node server and the WebAssembly bindings |
| [`web/`](web) | The website: Svelte 5 pages, the three.js scene, Web Workers for the engine and the CLIP encoders, the service worker, and Playwright tests |
| [`cluster/`](cluster) | The Go router, its HTTP API and CLI, and the three-node failover test |
| [`proto/`](proto) | The gRPC service between the router and the nodes |
| [`pipeline/`](pipeline) | Builds the demo dataset from Open Images |
| [`bench/`](bench) | Local comparison harnesses |
| [`scripts/`](scripts) | Dataset downloads, the WebAssembly builds, and the Slurm job scripts for each benchmark round |
| [`deploy/`](deploy) | Terraform, systemd units and a rolling deploy script for the cluster |
| [`docs/`](docs) | Deployment, file formats, performance and limitations |

**Tech stack.**

| Area | Tools |
|---|---|
| Engine | C++20 (GCC, Clang, MSVC), CMake, AVX2 / AVX-VNNI / AVX-512 / NEON / ARMv8.2 SDOT / WASM SIMD128 intrinsics, optional CUDA + cuBLAS, pybind11 + scikit-build-core |
| Integrations | Zero-dependency HTTP/REST server (`epzero-serve`, OpenAPI 3.0), LangChain, LlamaIndex, Haystack; BEIR, TREC run files, VIBE and ann-benchmarks adapters |
| Cluster | Go 1.27, gRPC, Protocol Buffers, Prometheus text metrics |
| Web | Svelte 5, TypeScript, Vite, three.js, Emscripten (pthreads, SIMD), transformers.js on ONNX Runtime Web (CLIP ViT-B/32), service worker |
| Data | PyTorch + CLIP, UMAP, Open Images V7 |
| Testing and CI | CTest, ThreadSanitizer, AddressSanitizer + UBSan, libFuzzer, pytest, Go race detector, govulncheck, Porcupine, Playwright (Chromium, Firefox, WebKit), axe-core, GitHub Actions on x86-64, ARM64 and Windows, cibuildwheel, a recall and work regression gate |
| Benchmarking | [Reproducible release pilot](docs/fashion-cpu-20261212.md) and [paired CPU protocol](scripts/slurm/paired/README.md) |
| Hosting | Cloudflare Workers (static assets at the edge, the CLIP models in R2 behind a Worker), deployed from CI; Terraform for Oracle Cloud (Ampere A1) |

## Engine design

HNSW traverses sparse upper layers and expands a candidate set on the bottom layer. The search width `ef` controls how many candidates can compete for the result. Quantized traversal can reduce bytes read per visit. Reranking needs retained vectors and cannot recover an item the traversal never found.

For a filtered search, the planner can choose an exact scan or a graph walk. Measure at the filter selectivity your application actually sees. Monitor quality after insertion bursts and after compaction. [RecallGuard](docs/recall-guard.md) samples searches and can adapt the effort. See the [persistence contract](docs/file-format.md) before upgrading.

## Python

```bash
pip install epzero                 # wheels for Linux, macOS and Windows, Python 3.10-3.13
pip install "epzero[langchain]"    # plus the LangChain vector store ([llamaindex], [haystack] likewise)
pip install ./engine               # or build from this repository
```

```python
import numpy as np, epzero

# Configured for the data and this machine; search() then uses the calibrated settings
index = epzero.build(vectors, metric="cosine", recall=0.95)
labels, distances = index.search(queries, k=10)
print(index.plan)                               # every setting and why; pass any to override:
index = epzero.build(vectors, metric="cosine", nav_dim=0, M=32, queries=sample_queries)

# After the build (0.5): what it needs, and each fix in place
print(index.health())                           # growth, deleted share, code drift, fit of the directions, advice
print(index.check_queries(sample_queries))      # do the queries look like the data?
index.recalibrate(sample_queries)               # re-measure the beam width on real queries
index.requantize()                              # refit the 8-bit codes after the data drifted
index.add(more_vectors)                         # grows in place past its capacity

# Metadata v2 (arrays, geo-radius, trigram substring search) + payload-aware links
meta = epzero.Metadata()
meta.enable_trigram_index("title")
meta.set_many(labels, [{"lang": "en", "year": 2024, "tags": ["rag", "cpp"], "loc": {"lat": 37.77, "lon": -122.42}, "title": "Epzero Guide"}, ...])
allowed = meta.select({"$and": [
    {"tags": {"$contains_any": ["rag"]}},
    {"loc": {"$geo_radius": {"lat": 37.78, "lon": -122.41, "radius_m": 5000}}},
    {"title": {"$contains": "epzero", "$icase": True}},
]})
hits, _ = index.search(queries, k=10, filter=index.filter(allowed))
index.build_payload_links([en_labels, de_labels])  # shortcut edges for selective filters

# Multi-modal: Sparse (SPLADE/BGE-M3), ColBERT MaxSim, Binary HNSW, direct int8
sparse = epzero.SparseIndex()
sparse.add(0, np.array([12, 88], dtype=np.uint32), np.array([1.4, 0.9], dtype=np.float32))
s_labels, s_scores = sparse.search(np.array([12], dtype=np.uint32), np.array([1.0], dtype=np.float32), k=10)

colbert = epzero.MultiVectorIndex(dim=128, metric="cosine", quantize_sq8=True)
colbert.add(0, doc_token_embeddings)            # shape (n_tokens, 128)
c_labels, c_scores = colbert.search(query_token_embeddings, k=10)

binary = epzero.BinaryIndex(dim_bits=1024)
binary.add_float(vectors)                       # 32x sign-bit packed Hamming HNSW
b_labels, b_dists = binary.search_float(queries, k=10)

# Optional native CUDA GPU backend (when built with CUDA)
if epzero.gpu_available():
    gpu = index.to_gpu()                        # or epzero.GpuIndex(dim=128, metric="cosine", use_fp16=True)
    g_labels, g_dists = gpu.search(queries, k=10, ef=64)

# Crash-safe WAL-backed collection (vectors + text + metadata) & zero-dependency REST server
with epzero.Collection.open("./my_collection", dim=128, text=True) as col:
    col.add(["doc-1"], vectors[:1], texts=["hello world"], metadatas=[{"lang": "en"}])
    col.checkpoint()
# The REST server manages its own collection directories. Create collections through its API.
# epzero-serve --data-dir ./server-data --port 8080 --auth-token "$TOKEN"

# Retrieval experiments, scored as trec_eval scores them
from epzero import ir
corpus, queries_by_id, qrels = ir.load_beir("scifact")
collection = ir.Collection.build(list(corpus), doc_vectors, texts=list(corpus.values()), metric="cosine")
run = collection.retrieve(list(queries_by_id), vectors=query_vectors, texts=list(queries_by_id.values()), mode="hybrid")
print(ir.evaluate(run, qrels)); ir.write_run(run, "run.txt", tag="epzero-hybrid")

# Or by hand
index = epzero.Index(dim=128, metric="l2", max_elements=1_000_000, M=16, ef_construction=200)
index.add(vectors, threads=12)                  # labels default to 0..n-1
labels, distances = index.search(queries, k=10, ef=80, threads=1)
trace = index.trace(queries[0], k=10, ef=80)    # every hop, for visualization
index.save("sift.epzero"); index = epzero.Index.load("sift.epzero")

# 8-bit quantization: train on a sample, then add as usual
sq8 = epzero.Index(dim=128, quantization="sq8")
sq8.train(vectors[:100_000]); sq8.add(vectors, threads=12)

# Filtered search: a compiled filter is reused across queries
dogs = index.filter(dog_labels)                  # epzero.Filter: dogs.allowed, dogs.selectivity
labels, _ = index.search(queries, k=10, ef=80, filter=dogs)

# Recall you can see and keep
guard = epzero.RecallGuard(index, target=0.95, sample_rate=0.01, reference_ef=1024)
labels, _ = guard.search(queries, k=10)
print(guard.report())                           # per segment: ef, recall estimate, 95% interval
print(index.explain(queries[0], k=10, label=4217, ef=80))   # why it was or wasn't returned

# Durable collection with a write-ahead log and crash recovery
db = epzero.Database.open("./vectors.db", dim=128, sync="always")
db.upsert(vectors[:1000], labels=ids)           # one log write + fsync per batch
db.remove(42)
print(db.recovery())                            # what the last open() replayed or truncated
```

Batch calls release the GIL and run on C++ threads.

**LangChain.** `epzero.langchain.EpzeroVectorStore` is a LangChain vector store: add texts or
documents, search by similarity (with scores) or maximal marginal relevance (fetching candidate
vectors directly from the engine with no duplicate Python vector array), filter on metadata
(compiled into an Epzero filter, so the engine picks its filtered-search strategy), run
natively filtered `hybrid_search()`, delete and replace by id, and save/load native
`index.epzero`, `keywords.epzero`, and `metadata.epzero` directly. It passes LangChain's
standard vector-store conformance suite (`langchain-tests`) in CI, sync and async; that suite
also found a real engine bug (new vectors were unreachable after every existing one had been
deleted), now fixed.

```python
from epzero.langchain import EpzeroVectorStore

store = EpzeroVectorStore.from_texts(texts, embeddings, metadatas=metadatas)
docs = store.similarity_search("reset my password", k=4, filter={"source": "faq"})
retriever = store.as_retriever(search_kwargs={"k": 8})
```

**LlamaIndex and Haystack.** `epzero.llamaindex.EpzeroVectorStore` keeps nodes with their text
and metadata (vectors stay in the engine), runs LlamaIndex's metadata filters (`==`, `!=`,
ranges, `in`, `nin`, AND and OR) in the engine, deletes by reference document, and persists/loads
`index.epzero` directly without rebuilding HNSW on load. `epzero.haystack` has a
`DocumentStore` and an embedding retriever for pipelines, with Haystack's filter syntax run in
the engine wherever that gives exactly Haystack's answer. Each passes its framework's own test
suite in CI. [Four executed notebooks](examples/) show them, with a quick start and retrieval
evaluation on BEIR.

## WebAssembly

The same C++ core compiles to WebAssembly with a SIMD128 kernel as one more
dispatch level. Two modules are shipped:
- a **threaded** build, which runs builds and exact search on every core via
  Web Workers sharing memory;
- a **single-threaded** fallback, for pages that aren't cross-origin isolated.

In production Cloudflare sends the isolation and security headers
([`web/public/_headers`](web/public/_headers)); on a host that can't, a service
worker adds them (recovering by itself after a hard refresh, which bypasses it).
The same worker caches the site for offline use. The page also sets a Content Security Policy: only the
site's own code runs, with no `eval` (the bindings are built with
`-sDYNAMIC_EXECUTION=0`) and one inline script, the theme bootstrap, allowed by
a hash computed at build time. The whole C++ test suite also runs as
WebAssembly under Node in CI.

```bash
source emsdk/emsdk_env.sh
scripts/build_wasm.sh                 # -> web/public/wasm/{mt,st}
cd web && npm install && npm run dev  # http://localhost:5173/
npx playwright test                   # every end-to-end suite (see below)
```

The end-to-end suites run on every push: every page in Chromium (desktop
and touch phone, both themes), the core journeys in Firefox and WebKit, an
automated WCAG 2.1 AA audit (axe-core), the webcam path and every camera error,
offline use, a browser without WebGL, one without WebAssembly SIMD, and a
server that sends no isolation headers (the service worker's fallback). Deploying
to Cloudflare is described in [`web/DEPLOY.md`](web/DEPLOY.md).

The engine and both CLIP encoders run in Web Workers, so the page never blocks
on a search, an encode or an index rebuild. Other details of the site:
- **Fast first load.** Data files download in parallel and are read straight
  from the cache on repeat visits; the models load only once the index is
  ready, and are warmed in the background only on capable devices.
- **No layout shift.** Web fonts fall back to size-matched local fonts, and
  every live element (loading status, results sheet, debugger) reserves its
  space.
- **Machines without a GPU.** When WebGL runs on the CPU, the 3D scene detects
  it and switches to a calm mode that draws only when something changes, so
  the page stays responsive. Frame cost is measured everywhere, and quality
  steps down on slow GPUs.
- **Accessible.** WCAG 2.1 AA colour contrast in both themes, keyboard
  shortcuts (`?` lists them), reduced-motion support and screen-reader labels.

## Demo dataset

[`pipeline/build_dataset.py`](pipeline/build_dataset.py) builds the
explorer's data. It takes the Open Images V7 validation photos that are still
online (29,825 of 35,479), embeds them with CLIP ViT-B/32, lays them out in 2-D with UMAP, and exports compact binaries.
- int8 vectors with per-dimension scales,
- a 16-bit layout;
- metadata with each photo's author, license and source link;
- a **prebuilt HNSW graph** (links only, 1.3 MB), so browsers load the index
  in ~0.1 s instead of building it; `web/scripts/build-graph.sh` regenerates it.

Photos are CC BY 2.0 and hotlinked from Flickr with attribution, and labels
are CC BY 4.0. (Unsplash Lite was evaluated and rejected: its terms forbid
publishing any portion of the data.)

```bash
pip install torch transformers umap-learn pillow
python pipeline/build_dataset.py --work data/openimages --out web/public/data/openimages
```

## Cluster

`cluster/` holds the distributed version: C++ data nodes (`epzero-node`, gRPC,
each with its own write-ahead log, supporting `--quantization none|sq8|rabitq`,
`--nav-dim`, `--code-bits`, `--half-vectors`, `--no-keep-vectors`,
`--auth-token`, and `--tls-cert`/`--tls-key`) and a Go router in front of them.

- **Sharding and replication.** Each shard has a primary and a backup on
  different nodes. Writes go to the primary, which forwards them synchronously
  to an in-sync backup before acknowledging (the reply says if it couldn't:
  `replicated: false`); epochs act as fencing tokens so a demoted primary
  can't accept writes.
- **Many routers, one leader.** With `-etcd`, routers share the shard map through etcd: all
  of them serve traffic, and an elected leader fails shards over, with every map change a
  compare-and-swap fenced by its election key. Without etcd a single router keeps the map in
  a local file.
- **Read consistency.** `strong` reads only primaries and is linearizable;
  `eventual` also reads in-sync backups, hedged, for lower tail latency.
  [What each guarantees, and how it is tested →](docs/consistency.md)
- **Failover and recovery.** The router health-checks every node, promotes the
  backup when a primary stops answering, and catches a returning node up from
  its peer (log records, or a snapshot when it's too far behind).
- **Queries.** Fanned out to every shard with hedged requests (the other copy
  is asked if the first is slow), then the top-k is merged.
- **API.** `POST /v1/search` is open; `upsert`, `remove` and the chaos
  `crash` endpoint need a bearer token, compared in constant time. Request
  bodies are size-limited, vectors are validated, and the server has read,
  write and idle timeouts. `GET /metrics` serves Prometheus metrics.

```bash
cmake --build build --target epzero_node
cd cluster && EPZERO_NODE_BIN=../build/epzero-node go test -race -tags integration ./...
```

CI runs that test on every push: three real nodes, a primary killed mid-traffic,
failover, recovery, and a check that no acknowledged write was lost. It also runs
`cluster/sim`: the same router against simulated nodes on a virtual clock
(`testing/synctest`), with crashes, partitions and lossy links, and checks the
read/write history with [Porcupine](https://github.com/anishathalye/porcupine).
The site's cluster page is that simulation, compiled to WebAssembly
(`scripts/build_sim_wasm.sh`). It also
checks formatting and scans for known vulnerabilities reachable from the code.
`deploy/` has the Terraform (Oracle Cloud Always Free, Ampere A1), systemd
units and a rolling-restart deploy script; credentials stay outside the
repository.

## Build and test

[BENCHMARKS.md](BENCHMARKS.md) explains how to check both the private system and server results.

Linux, macOS or WSL2, CMake ≥ 3.20, GCC ≥ 13 or Clang ≥ 17; Windows with
MSVC (Visual Studio 2022) for the engine and the Python package; Go ≥ 1.27 for
the cluster; Node ≥ 22 for the site.

```bash
cmake -S engine -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure

build/bench_distance
build/bench_recall --synthetic --n 100000

scripts/download_sift1m.sh
build/bench_recall --base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs \
                   --gt data/sift/sift_groundtruth.ivecs --queries 10000
```

Sanitizers: `-DEPZERO_SANITIZE=thread` or `-DEPZERO_SANITIZE=address,undefined`.
Fuzzing (Clang): `-DEPZERO_BUILD_FUZZ=ON` builds libFuzzer targets for snapshot
loading, graph import, write-ahead-log recovery, the text index and the metadata index. CI runs GCC
and Clang on x86-64, GCC on AArch64 (NEON), MSVC on Windows, both sanitizer configurations, a minute
of fuzzing per target plus every past finding, the regression gate on recall and work per query, the
Python tests (with the LangChain, LlamaIndex and Haystack suites), and the test suite as WebAssembly
under Node. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to propose a change and measure it.

See [benchmarking](BENCHMARKS.md) for version checks and comparison data.

## License

Epzero Open Source (this repository) is licensed under the [MIT License](LICENSE). The demo's photos are not: each keeps its own
license from its author (credited, with a link to the source, wherever a photo is shown).

**Epzero Pro** (proprietary `SAH-SQ4` edition) is maintained and licensed separately. For commercial or evaluation licensing, contact **licensing@epzero.dev**.
