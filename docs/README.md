# Epzero documentation

[Project home](../README.md) · OSS 1.5.1 · [Release notes](../engine/CHANGELOG.md) · [Support matrix](python-1.0-contract.md#tested-distribution-matrix)

**New to vector search?** An embedding model turns each record and query into a list of numbers. Epzero finds nearby vectors. Your application uses the matches to retrieve records, recommend items or supply context to a language model.

## Start here

1. [Install and run your first search](quickstart.md). Three example vectors let you check the result without downloading a model.
2. [Save a collection](quickstart.md#save-a-collection). Reopen it and retrieve a document by its ID.
3. [Try a filter or combine text and vector search](python-recipes.md). For a framework integration, choose a [notebook](../examples/README.md).

## Find a guide

| I want to | Read |
| --- | --- |
| Choose how to run Epzero | [Explore the engine, browser and cluster](architecture.md) |
| See everything that is included | [Features by area](features.md) |
| Work from a terminal | [Build and query a local collection](python-recipes.md#local-collection-command) |
| Prepare for production | [Known limitations](limitations.md) and [deployment, backups and upgrades](collection-deployment.md) |
| Understand what survives a restart | [File formats and recovery](file-format.md) |
| Understand distributed reads | [Cluster consistency](consistency.md) and [Docker cluster quickstart](cluster-quickstart.md) |
| Track search quality as data changes | [Recall monitoring](recall-guard.md) |
| Compare throughput and accuracy | [Measurement guide](performance.md), [results](scoreboard.md) and [verification commands](../BENCHMARKS.md) |
| Check compatibility before upgrading | [Python support contract](python-1.0-contract.md) |
| Work on the project | [Contributor setup and tests](../CONTRIBUTING.md) |

## Terms you will see

- **Index** stores vectors and numeric labels. **Collection** also manages document IDs and can store text.
- **`k`** is how many matches you request. **`ef`** controls the search effort in the graph. Trying a larger value can improve accuracy and increase latency.
- **Recall@k** measures the fraction of the true nearest `k` neighbors recovered. Compare methods at the same `k` and target recall.
- **QPS** counts queries per second. **p99 latency** is the time within which 99% of queries finish. Measure both on your own workload.

For a deeper look at performance, read [how memory access affects search](blog/vector-search-is-a-memory-problem.md), then compare the [server measurements](server-cpu-20261213.md) and [private system pilot](fashion-cpu-20261212.md).
