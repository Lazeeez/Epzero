# Epzero notebooks

[Documentation](../docs/README.md) · [Quickstart without Jupyter](../docs/quickstart.md) · [Python recipes](../docs/python-recipes.md)

## Run your first notebook

1. [Create an environment and install OSS 1.3.1](../docs/quickstart.md). Keep OSS and Pro in separate environments.
2. From the repository root, run the commands below. For the first notebook alone, you can omit the second install command.
3. Open `01_quickstart.ipynb`, select the kernel for that environment, then restart the kernel and run all cells. Check `epzero.__version__` if you see unexpected results.

```sh
python -m pip install jupyterlab
python -m pip install "epzero[langchain,llamaindex,haystack]==1.3.1" sentence-transformers
python -m jupyter lab examples/
```

## Choose an example

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](01_quickstart.ipynb) | `epzero.build()` and the plan it chooses, search and recall, overrides, metadata filters, `health()` and `recalibrate()` after the index grows, saving and loading |
| [`02_rag_langchain.ipynb`](02_rag_langchain.ipynb) | Retrieval for RAG with the LangChain vector store and a local sentence-embedding model: similarity with scores, metadata filters, maximal marginal relevance, and a prompt built from the results |
| [`03_llamaindex_and_haystack.ipynb`](03_llamaindex_and_haystack.ipynb) | The same corpus through LlamaIndex (`VectorStoreIndex` with filters) and a Haystack pipeline |
| [`04_retrieval_evaluation.ipynb`](04_retrieval_evaluation.ipynb) | `epzero.ir` on BEIR SciFact: keyword, dense and hybrid runs scored with nDCG@10, MAP and recall as trec_eval does, per-query comparison, a TREC run file, and a collection that changes |

The first notebook uses synthetic vectors. The other three download `all-MiniLM-L6-v2` (about 90 MB) on first use. The evaluation also downloads SciFact (about 3 MB) and embeds the corpus. Allow extra time on CPU. For measured release performance, see the [benchmark tables](../BENCHMARKS.md).
