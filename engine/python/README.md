# Epzero

**Vector search inside your Python application.** Find similar images, retrieve passages for a question or recommend products. Bring your own embeddings and run searches locally without a separate database server.

[Try the browser demo](https://epzero.dev/try) · [Documentation](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/README.md) · [Example notebooks](https://github.com/Lazeeez/Epzero/tree/v1.6.0/examples) · [Release notes](https://github.com/Lazeeez/Epzero/blob/v1.6.0/engine/CHANGELOG.md)

## Install

Use a [fresh virtual environment](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/quickstart.md#create-an-environment) with CPython 3.10–3.13. The OSS package includes the CPU engine and installs NumPy.

```sh
python -m pip install "epzero==1.6.0"
epzero-collection --version
```

Expected output is `epzero-collection oss 1.6.0`. Wheels cover Linux x86-64 and ARM64, macOS Intel and Apple silicon, and Windows x64. See the [platform requirements](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/python-1.0-contract.md#tested-distribution-matrix). Install OSS and Pro in separate environments.

## Run your first search

These three hand-written vectors represent help articles. You can run the example without downloading an embedding model or dataset.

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

You should see **Reset a password**. The query gives the most weight to account access. The first label points to the matching row in `articles`.

Try changing the query to `[[0.0, 0.1, 0.9]]` to find **Track a parcel**. With real data, encode records and queries with the same model. Pass one vector per row and use `index.plan` to inspect the settings Epzero chose.

## Choose a workflow

- **Search existing vectors** with an `Index` when your application already maps labels to records. [Filter results or combine keywords with vectors](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/python-recipes.md).
- **Keep document IDs, text and vectors together** with a `Collection`. [Save a collection and reopen it](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/quickstart.md#save-a-collection).
- **Connect a framework** with the optional `epzero[langchain]`, `epzero[llamaindex]` or `epzero[haystack]` extras. [Run a notebook](https://github.com/Lazeeez/Epzero/tree/v1.6.0/examples).
- **Prepare for production** with the [upgrade and backup guide](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/collection-deployment.md), [recall monitoring](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/recall-guard.md) and [known limitations](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/limitations.md).

## New in 1.6.0

Binary inserts with automatic labels skip live IDs after deletion, compaction and reload. Filtered batches now share one lookup across queries.

## New in 1.5.0

Durable batch recovery preserves acknowledged writes. Separate native bundles include the SQLite extension and its committed-document search helper.

## New in 1.4.0

Check how well vectors are linked, without running queries, via `index.in_degree_stats()` and repair weakly linked vectors without extra memory with `index.repair_tail()` (or `auto_maintain(index, repair_mode="degree_aware")` and `POST /collections/{name}/repair` in `epzero-serve`).

Check a [JSONL document file](https://github.com/Lazeeez/Epzero/blob/v1.6.0/docs/python-recipes.md#local-collection-command) before importing it:

```sh
epzero-collection validate documents.jsonl --dimensions 384
```

## Open source

Epzero OSS is MIT licensed. [Contribute a change](https://github.com/Lazeeez/Epzero/blob/v1.6.0/CONTRIBUTING.md), [report an issue](https://github.com/Lazeeez/Epzero/issues) or [compare the measured releases](https://epzero.dev/benchmarks).
