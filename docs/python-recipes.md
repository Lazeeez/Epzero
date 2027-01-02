# Python recipes

[Documentation](README.md) · [First search](quickstart.md) · [Command line](#local-collection-command) · [Frameworks](#framework-integrations) · [Evaluation](#retrieval-evaluation)

## Filter results and combine keywords with vectors

Run this example after [installing the package](quickstart.md#install). The numeric labels are shared by the vector and keyword indexes. Keep both in the same order when loading data.

```python
import epzero
import numpy as np

articles = ["Reset a password", "Find an invoice", "Track a parcel"]
vectors = np.eye(3, dtype=np.float32)
query = np.array([[0.9, 0.1, 0.0]], dtype=np.float32)
index = epzero.build(vectors, metric="cosine")

# Search just the billing and delivery articles.
allowed = index.filter(np.array([1, 2], dtype=np.int64))
labels, distances = index.search(query, k=1, filter=allowed)
print(articles[int(labels[0, 0])])

# Search the full set using both the vector and the keyword.
text = epzero.TextIndex()
text.add(None, articles)
labels, scores = epzero.hybrid_search(index, text, query[0], "password", k=1)
print(articles[int(labels[0])])
```

In this example both searches have valid matches. In an application, check for a negative label before using it as a Python list index.

Cache the allowed **labels** when routing queries across shards. Compile a separate
`index.filter(labels)` for each index. A compiled filter refers to the original
slots. It excludes rows inserted or replaced later. Recompile it after an edit
to include new values and always after compaction or reload. The current source
raises `ValueError` if you pass the compiled filter to another index.

For binary indexes, a replacement consumes a new slot. Check `deleted_count`
and schedule compaction or split the catalog before the 100 million physical
slot limit. A binary search with a restrictive list scores the matching rows
directly. If an approximate search returns too few allowed rows, the engine
can scan the allowed set to fill the page. Budget extra time for large lists.

The filtered search prints `Find an invoice` because the account article is excluded. The unfiltered hybrid search prints `Reset a password`. The first result uses a batch of queries, while this hybrid call takes one vector and returns one list of labels.

## Tune and maintain an index

| Goal | Action |
| --- | --- |
| Choose graph settings manually | Construct `epzero.Index(dim=128, metric="l2", max_elements=10000, M=16, ef_construction=200)` and add 128-dimensional vectors with `index.add(vectors)`. |
| Save just the vector index | Call `index.save("vectors.epzero")` and `epzero.Index.load("vectors.epzero")`. Store your label mapping separately. |
| Diagnose unexpected matches | Inspect `index.plan`, `index.health()` and `index.check_queries(queries)` with a representative query batch. |
| Track recall | Use [RecallGuard](recall-guard.md) on sampled traffic. Inspect search effort and latency alongside recall. |
| Adapt to change | Try `index.recalibrate(queries)` on a copy. For clipped quantized vectors, evaluate `index.requantize()`. Compare recall and memory before rollout. |
| Refresh links after appending rows | Record `first = len(index)` before adding a batch to an index without deletions. Evaluate `index.refine_links(ef=100, first=first)` at a checkpoint. |
| Recover a document import | Reuse the same `batch_id` for an identical retry. Follow the [write and recovery guide](collection-deployment.md) for retention and concurrency limits. |

Other representations include `epzero.SparseIndex` for term IDs and weights, `epzero.MultiVectorIndex` for token-level matching and `epzero.BinaryIndex` for Hamming distance. Choose the representation produced by your model. CUDA support requires a separate build.

## Local collection command

Use an empty working directory. Save the following two lines in `documents.jsonl` as UTF-8. Each line is one JSON object.

```jsonl
{"id":"guide","vector":[1,0],"text":"Getting started with local search"}
{"id":"backup","vector":[0,1],"text":"Saving and restoring your documents"}
```

```sh
epzero-collection validate documents.jsonl --dimensions 2
epzero-collection build ./documents documents.jsonl --metric cosine
epzero-collection query ./documents --vector '[1,0]' --k 2
epzero-collection query ./documents --mode keyword --text 'saving documents' --k 2
epzero-collection inspect ./documents
```

Validation should report `documents: 2`, `dimensions: 2` and `keyword_search: true` in JSON. It reads the input without creating a collection. Omit `--dimensions` to infer the width from the first row. A malformed row exits with code 2 and reports the physical line number, counting blank lines. Duplicate IDs report both lines.

Validation checks file structure, unique IDs, consistent text fields and finite float32 vectors. It keeps a lookup of IDs in memory. It cannot verify the model, metric or compatibility with an existing collection. The build command still loads the vectors into memory.

The vector query should rank `guide` first. The keyword query should find `backup`. If the shell cannot find the command, replace `epzero-collection` with `python -m epzero.collection_cli`.

### Retry an update

In the same directory, create `updates.jsonl` with one replacement record.

```jsonl
{"id":"backup","vector":[0,1],"text":"Saving a copy of your documents"}
```

```sh
epzero-collection upsert ./documents updates.jsonl --batch-id backup-v2
epzero-collection inspect ./documents
```

Retry the same command with the same file if needed. Assign a fresh ID to a different batch. Use `epzero-collection prune ./documents --keep 2` to preview cleanup. Adding `--apply` deletes eligible old generations. Back up the folder first.

### Storage and input requirements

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

Install `python -m pip install "sentence-transformers>=3"`. Download your encoder into `./models/my-encoder` and prepare `texts.jsonl` with one object like `{"id":"guide","text":"Your text"}` per line. Start with a new output directory. Pipe the single JSON array from `encode-query` directly to `query --vector -`. Use a shell with pipe support.

```bash
epzero-collection embed texts.jsonl vectors.jsonl --model ./models/my-encoder --batch-size 32
epzero-collection build ./documents vectors.jsonl --metric cosine
epzero-collection encode-query 'How do I save my documents?' --model ./models/my-encoder | epzero-collection query ./documents --vector - --k 5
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

## Framework integrations

The following snippets assume the inputs described in each section. For runnable examples and installation commands, use the [notebooks](../examples/README.md).

## LangChain

Install `langchain-core` and `langchain-openai`. This snippet sends strings to an external embedding provider and requires its credentials. Use non-sensitive sample data, or choose the [local model notebook](../examples/02_rag_langchain.ipynb). Supply a list of strings in `texts` and one metadata dictionary per string in `metadatas`.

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

Provide LlamaIndex `Document` objects in `documents` and configure the embedding model and language model before running this snippet. Provider defaults can require credentials. For local retrieval, follow the [integration notebook](../examples/03_llamaindex_and_haystack.ipynb).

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

Provide a list of Haystack documents with embeddings in `documents`. Set `embedding` to a query vector from the same model. The example restricts results to documents with `lang` set to `en`.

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

Use a local BEIR dataset folder named `scifact`. Supply `doc_vectors` and `query_vectors` in the iteration order of the loaded corpus and queries. The [evaluation notebook](../examples/04_retrieval_evaluation.ipynb) covers data preparation and scoring.

```python
from epzero import ir

corpus, queries, qrels = ir.load_beir("scifact")              # a BEIR dataset folder
collection = ir.Collection.build(list(corpus), doc_vectors, texts=list(corpus.values()), metric="cosine")
run = collection.retrieve(list(queries), vectors=query_vectors, texts=list(queries.values()),
                          k=100, mode="hybrid")                # or "dense", "keyword"
ir.write_run(run, "run.txt", tag="my-system")                  # TREC format, for evaluation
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
so budget disk space for full snapshots. Collection retrievals may overlap. Writes wait for active readers, and queued writers take priority over new readers.
Loads, saves and cleanup coordinate through a folder lock; direct native index access still needs
caller coordination. Separate loaded objects default to last-writer-wins. Use `collection.save(folder, if_unmodified=True)` to detect a newer generation.
Windows folder locks also serialize readers and can time out under contention.
See [collection snapshot semantics](file-format.md#collection-snapshots) for recovery,
compatibility and platform limits.
