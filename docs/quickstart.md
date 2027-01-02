# Your first search with Epzero

[Documentation](README.md) · [Install](#install) · [Search](#search-three-articles) · [Save a collection](#save-a-collection) · [Troubleshooting](#troubleshooting)

You will run a search and reopen a collection from disk. The examples use three short vectors and run locally. You need a supported Python interpreter and access to the package during installation.

## Create an environment

Choose CPython 3.10–3.13. The tested wheels cover Linux x86-64 and ARM64 with glibc 2.28 or newer, macOS 13.3 or newer on Intel and Apple silicon, and Windows x64. See the [support matrix](python-1.0-contract.md#tested-distribution-matrix).

Run one of these in your project directory. Keep this terminal open for the rest of the guide.

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If you use another supported Python version, change `-3.12` accordingly. If activation is unavailable, replace `python` with `.\.venv\Scripts\python.exe` in PowerShell or `.venv/bin/python` on macOS and Linux.

## Install

Use one edition per environment. Both editions provide the same `epzero` module.

```sh
python -m pip install "epzero==1.6.0"
python -c "import epzero; print(epzero.__version__)"
```

You should see `1.6.0`. NumPy installs with the package.

### Confirm your installation

Run `epzero-collection --version`. Expect `epzero-collection oss 1.6.0`. You can also inspect `epzero.__edition__` and `epzero.__version__` in Python. If the versions differ, check which environment your terminal and notebook are using.

## Search three articles

Save this block as `search.py`. Run `python search.py` in the same environment.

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

| Value | Meaning |
| --- | --- |
| `vectors` | One row per record. These three rows have three features each. |
| `query` | A batch containing one query with the same number of features. |
| `k=1` | Request one neighbor per query. |
| `labels[0, 0]` | The first result for the first query. With default labels, `0` is the first input row. A negative label indicates a missing match. |
| `distances[0, 0]` | Distance for that result. With cosine distance, smaller is closer. |

Try changing the query to `[[0.0, 0.1, 0.9]]`. The result should be `Track a parcel`. The numbers in this example are illustrative. A real model supplies the features for documents and queries.

## Save a collection

Use `Index` when your application already maps numeric labels to records. Choose `Collection` to keep document IDs, text and vectors together. Run this independent example as `python save_collection.py`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import epzero
import numpy as np

with TemporaryDirectory() as folder:
    path = Path(folder) / "help"
    docs = epzero.Collection.build(
        ["account", "billing", "shipping"],
        np.eye(3, dtype=np.float32),
        texts=["Reset a password", "Find an invoice", "Track a parcel"],
        metric="cosine",
    )
    docs.save(path)
    restored = epzero.Collection.load(path)
    hits = restored.retrieve(
        ["q1"], vectors=np.array([[0.1, 0.9, 0]], dtype=np.float32), k=1
    )
    doc_id, score = hits["q1"][0]
    print(doc_id)
```

You should see `billing`. The collection returns a list of `(document ID, score)` pairs for each query ID. The temporary directory is removed on exit. For persistent data, use a dedicated folder outside a temporary directory. Read the [deployment guide](collection-deployment.md) before handling live writes or upgrades.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot import Epzero | Run `python -m pip --version` and `python -m pip show epzero epzero-pro` in the same terminal. Check that the interpreter is using your new environment. |
| Both editions appear | Create a new virtual environment and install only the intended distribution. |
| No matching wheel | Check Python version, CPU architecture and operating system against the matrix above. |
| Dimension or shape error | Pass a two-dimensional array with one vector per row. Use the same width for all records and queries. |
| Unexpected neighbors | Check model revision, normalization, metric and row-to-ID mapping. Measure recall on queries held out from tuning. |

[Python recipes](python-recipes.md) · [Deployment checklist](collection-deployment.md) · [Benchmarks](../BENCHMARKS.md)

## Upgrading existing data

Older builds could reuse an occupied label when an automatic append followed
custom labels, deletions or compaction. Compare affected rows with the source
and restore missing values. Upgrading cannot reconstruct overwritten vectors.
Use explicit, stable labels for updates. Concurrent automatic appends now
choose unused IDs while holding a write lock.

See [sharded snapshots](scaling.md#immutable-snapshots-larger-than-one-in-memory-graph)
for building from a memory-mapped matrix, verification, calibration and rollback.
