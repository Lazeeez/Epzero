# How Epzero fits together

[Documentation](README.md) · [Engine design](#engine-design) · [WebAssembly](#webassembly) · [Demo dataset](#demo-dataset) · [Cluster](#cluster)

Python calls the C++ engine in process. The browser builds the same search core for WebAssembly. A distributed installation adds a Go router in front of the native nodes. Only the first path is needed for the [Python quickstart](quickstart.md).

## Repository map

```mermaid
flowchart LR
  subgraph core["C++20 engine (engine/)"]
    HNSW["HNSW index<br/>concurrent search, SQ8/SQ4/RaBitQ,<br/>payload links, auto-config"]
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
| [`engine/`](../engine) | The C++ library: HNSW, SIMD kernels, quantization, `Database` (WAL), snapshots, tests, benchmarks, Python bindings, the gRPC node server and the WebAssembly bindings |
| [`web/`](../web) | The website: Svelte 5 pages, the three.js scene, Web Workers for the engine and the CLIP encoders, the service worker, and Playwright tests |
| [`cluster/`](../cluster) | The Go router, its HTTP API and CLI, and the three-node failover test |
| [`proto/`](../proto) | The gRPC service between the router and the nodes |
| [`pipeline/`](../pipeline) | Builds the demo dataset from Open Images |
| [`bench/`](../bench) | Local comparison harnesses |
| [`scripts/`](../scripts) | Dataset downloads, the WebAssembly builds, and the Slurm job scripts for each benchmark round |
| [`deploy/`](../deploy) | Terraform, systemd units and a rolling deploy script for the cluster |
| [`docs/`](../docs) | Deployment, file formats, performance and limitations |

### Tools and platforms

| Area | Tools |
|---|---|
| Engine | C++20 (GCC, Clang, MSVC), CMake, AVX2 / AVX-VNNI / AVX-512 / NEON / ARMv8.2 SDOT / WASM SIMD128 intrinsics, optional CUDA + cuBLAS, pybind11 + scikit-build-core |
| Integrations | Zero-dependency HTTP/REST server (`epzero-serve`, OpenAPI 3.0), LangChain, LlamaIndex, Haystack; BEIR, TREC run files, VIBE and ann-benchmarks adapters |
| Cluster | Go 1.27, gRPC, Protocol Buffers, Prometheus text metrics |
| Web | Svelte 5, TypeScript, Vite, three.js, Emscripten (pthreads, SIMD), transformers.js on ONNX Runtime Web (CLIP ViT-B/32), service worker |
| Data | PyTorch + CLIP, UMAP, Open Images V7 |
| Testing and CI | CTest, ThreadSanitizer, AddressSanitizer + UBSan, libFuzzer, pytest, Go race detector, govulncheck, Porcupine, Playwright (Chromium, Firefox, WebKit), axe-core, GitHub Actions on x86-64, ARM64 and Windows, cibuildwheel, a recall and work regression gate |
| Benchmarking | [Reproducible release pilot](../docs/fashion-cpu-20261212.md) and [paired CPU protocol](../scripts/slurm/paired/README.md) |
| Hosting | Cloudflare Workers (static assets at the edge, the CLIP models in R2 behind a Worker), deployed from CI; Terraform for Oracle Cloud (Ampere A1) |

## Engine design

HNSW traverses sparse upper layers and expands a candidate set on the bottom layer. The search width `ef` controls how many candidates can compete for the result. Quantized traversal can reduce bytes read per visit. Reranking needs retained vectors and cannot recover an item the traversal never found.

For a filtered search, the planner can choose an exact scan or a graph walk. Measure at the filter selectivity your application actually sees. Monitor quality after insertion bursts and after compaction. [RecallGuard](../docs/recall-guard.md) samples searches and can adapt the effort. See the [persistence contract](../docs/file-format.md) before upgrading.

## WebAssembly

The same C++ core compiles to WebAssembly with a SIMD128 kernel as one more
dispatch level. Two modules are shipped:
- a **threaded** build, which runs builds and exact search on every core via
  Web Workers sharing memory;
- a **single-threaded** fallback, for pages that aren't cross-origin isolated.

In production Cloudflare sends the isolation and security headers
([`web/public/_headers`](../web/public/_headers)); on a host that can't, a service
worker adds them (recovering by itself after a hard refresh, which bypasses it).
The same worker caches the site for offline use. The page also sets a Content Security Policy: only the
site's own code runs, with no `eval` (the bindings are built with
`-sDYNAMIC_EXECUTION=0`) and one inline script, the theme bootstrap, allowed by
a hash computed at build time. The whole C++ test suite also runs as
WebAssembly under Node in CI.

Start at the repository root with Emscripten installed and `EMSDK` pointing to its directory. For the complete build, including the Go simulator, follow the [site workflow](../.github/workflows/site.yml).

```bash
source "$EMSDK/emsdk_env.sh"
scripts/build_wasm.sh                 # -> web/public/wasm/{mt,st}
scripts/build_sim_wasm.sh             # requires Go
cd web
npm ci
npx playwright install
npm run build
npm run test:e2e
```

The site workflow checks every page in Chromium (desktop
and touch phone, both themes), the core journeys in Firefox and WebKit, an
automated WCAG 2.1 AA audit (axe-core), the webcam path and every camera error,
offline use, a browser without WebGL, one without WebAssembly SIMD, and a
server that sends no isolation headers (the service worker's fallback). Deploying
to Cloudflare is described in [`web/DEPLOY.md`](../web/DEPLOY.md).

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

[`pipeline/build_dataset.py`](../pipeline/build_dataset.py) builds the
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
  [What each guarantees, and how it is tested →](../docs/consistency.md)
- **Failover and recovery.** The router health-checks every node, promotes the
  backup when a primary stops answering, and catches a returning node up from
  its peer (log records, or a snapshot when it's too far behind).
- **Queries.** Fanned out to every shard with hedged requests (the other copy
  is asked if the first is slow), then the top-k is merged.
- **API.** `POST /v1/search` is open; `upsert`, `remove` and the chaos
  `crash` endpoint need a bearer token, compared in constant time. Request
  bodies are size-limited, vectors are validated, and the server has read,
  write and idle timeouts. `GET /metrics` serves Prometheus metrics.

For the integration test, install the Go version in [go.mod](../cluster/go.mod), CMake, Ninja and the C++ gRPC and Protobuf dependencies in the [cluster workflow](../.github/workflows/cluster.yml). Run from the repository root.

```bash
cmake -S engine -B build/cluster -G Ninja -DEPZERO_BUILD_TESTS=OFF -DEPZERO_BUILD_BENCH=OFF
cmake --build build/cluster --target epzero_node
export EPZERO_NODE_BIN="$PWD/build/cluster/epzero-node"
cd cluster
go test -race -tags integration -count=1 ./...
```

The cluster workflow runs that test with three real nodes, a primary killed mid-traffic,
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
