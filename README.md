# Epzero

[Try it in your browser](https://epzero.dev/try) · [Documentation](docs/README.md) · [Examples](examples/README.md) · [Benchmarks](BENCHMARKS.md) · [Contribute](CONTRIBUTING.md)

Epzero finds the closest matches to a vector inside your application. Use it to retrieve passages for a question, find similar photos or recommend products. The embedded Python library runs locally without a separate database server.

**OSS 1.4.1** · Embedded CPU library · Python 3.10–3.13 · MIT license

This branch targets [**1.5.0**](engine/CHANGELOG.md). The installation instructions use the latest released build.

## Install and search

Use a [fresh virtual environment](docs/quickstart.md#create-an-environment). OSS and Pro both import as `epzero`, so install only one edition per environment.

```sh
python -m pip install "epzero==1.4.1"
python -c "import epzero; print(epzero.__version__)"
```

You should see `1.4.1`. NumPy installs with the package.

Run this Python example with three help articles. The vectors are hand-written so you can see why a result wins. No model or dataset download is needed.

```python
import epzero
import numpy as np

# The columns represent account access, billing and delivery.
articles = ["Reset a password", "Find an invoice", "Track a parcel"]
vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
query = np.array([[0.9, 0.1, 0.0]], dtype=np.float32)

index = epzero.build(vectors, metric="cosine")
labels, distances = index.search(query, k=1)
label = int(labels[0, 0])
print(articles[label] if label >= 0 else "No match")
```

The result is `Reset a password`. The first number in the query gives account access the most weight. The returned label identifies the matching row in `articles`.

For real data, use the same embedding model for records and queries. Epzero builds the search index from those vectors. It chooses settings for your data and CPU, which you can inspect with `print(index.plan)`.

## Check an import before building

Run `epzero-collection --version` to confirm the installed edition and version. Use `epzero-collection validate documents.jsonl` to check [your input file](docs/python-recipes.md#local-collection-command) without writing an index. Add `--dimensions` with the expected vector width to catch mismatched embeddings.

[What changed in 1.4.1](engine/CHANGELOG.md)

## What to build next

| Your goal | Start here |
| --- | --- |
| Save records and retrieve them by ID | [Save a collection and reopen it](docs/quickstart.md#save-a-collection) |
| Build a retrieval pipeline | [LangChain, LlamaIndex and Haystack examples](examples/README.md) |
| Add filters, keywords or reranking | [Python recipes](docs/python-recipes.md) |
| Handle updates, retries and backups | [Collection deployment](docs/collection-deployment.md) |
| Check recall on live traffic | [Recall monitoring](docs/recall-guard.md) |
| Run a 3-node cluster locally | [Docker cluster quickstart](docs/cluster-quickstart.md) (`deploy/prometheus.yml`, `deploy/grafana-dashboard.json`) |
| Embed from C, C#, Go, Rust, or SQLite | [C11 ABI (`epzero_c.h`)](engine/include/epzero/epzero_c.h) · [C# (`Epzero.Native`)](bindings/csharp/Epzero.Native/README.md) · [Go (`bindings/go`)](bindings/go/epzero.go) · [Rust (`bindings/rust`)](bindings/rust/README.md) · [SQLite (`sqlite-epzero`)](extensions/sqlite/README.md) |
| Make a first contribution | [Pick a task and run its checks](CONTRIBUTING.md) |

## Release benchmarks

These figures are for OSS 1.3.0 and Pro 1.4.1. The current release has not been re-measured. On GIST at 100 neighbors, OSS auto reached **1,110 queries per second** and Pro's 4-bit setting with half-precision reranking reached **1,560**. On COCO at the same depth, Glass led at **1,282** against 1,073 for OSS auto, and on GooAQ Glass SQ4 led at **5,394** against 4,475. Dataset and search depth both matter.

These are maintainer measurements on Intel Xeon Gold 6226 with one search thread. Each figure is the median batch throughput across three builds that each reached at least 95% recall. Methods landed at different recall levels above that floor, and the fastest qualifying settings were selected on the measured queries. Check your own traffic before choosing a configuration.

[Compare all methods and recall targets](https://epzero.dev/benchmarks) · [Inspect the tables and raw data](docs/server-cpu-20261213.md) · [Verify the numbers](BENCHMARKS.md)

## Editions and support

The [MIT-licensed OSS edition](https://github.com/Lazeeez/Epzero) includes dense, sparse, multi-vector, binary and keyword search, metadata filters and persistent collections. [Pro](https://epzero.dev/download#editions) adds more compact 4-bit codes, disk-backed vector storage and a writable overlay.

The stable scope is the embedded CPU library. CUDA requires a separate build. Evaluate GPU, browser and cluster deployments on their intended platforms. See the [support contract](docs/python-1.0-contract.md) and [known limitations](docs/limitations.md).

## Architecture

Python calls the C++20 engine directly. It stores vectors in a graph and follows links between neighboring items during approximate search. An optional second pass reranks candidates using the retained vectors.

[Repository map and design](docs/architecture.md) · [Python](engine/python/README.md) · [WebAssembly](docs/architecture.md#webassembly) · [Cluster](docs/architecture.md#cluster)

## Build and test

See [CONTRIBUTING.md](CONTRIBUTING.md) for source builds, focused tests and the performance checklist. Documentation changes can be checked without compiling C++.

## License

The open-source engine is available under the [MIT license](LICENSE). Demo photos retain their creators' licenses. The demo links to the original images and credits their authors.
