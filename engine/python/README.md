# Epzero for Python

Epzero 1.3.0 runs vector search inside your application. Find related documents, products or images from embeddings. The embedded CPU package supports CPython 3.10–3.13.

## Install and search

Use a [fresh virtual environment](https://github.com/Lazeeez/Epzero/blob/main/docs/quickstart.md#create-an-environment). OSS and Pro both import as `epzero`, so install only one edition per environment.

```sh
python -m pip install "epzero==1.3.0"
python -c "import epzero; print(epzero.__version__)"
```

You should see `1.3.0`. NumPy installs with the package.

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

## Next steps

- [Save and reopen a collection](https://github.com/Lazeeez/Epzero/blob/main/docs/quickstart.md#save-a-collection) to keep document IDs and text with vectors.
- [Try filters, hybrid search and the command line](https://github.com/Lazeeez/Epzero/blob/main/docs/python-recipes.md).
- [Use LangChain, LlamaIndex or Haystack](https://github.com/Lazeeez/Epzero/tree/main/examples).
- [Plan updates, recovery and backups](https://github.com/Lazeeez/Epzero/blob/main/docs/collection-deployment.md).
- [Check platform support](https://github.com/Lazeeez/Epzero/blob/main/docs/python-1.0-contract.md#tested-distribution-matrix) and [known limitations](https://github.com/Lazeeez/Epzero/blob/main/docs/limitations.md).

[Documentation](https://github.com/Lazeeez/Epzero/tree/main/docs) · [Benchmarks](https://epzero.dev/benchmarks) · [Project home](https://github.com/Lazeeez/Epzero)

Epzero OSS is MIT licensed. [Contributions are welcome](https://github.com/Lazeeez/Epzero/blob/main/CONTRIBUTING.md).
