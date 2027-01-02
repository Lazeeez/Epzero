<script lang="ts">
  import { OSS_VERSION, PRO_VERSION } from "../lib/releases";
  import { highlight } from "../lib/highlight";
  import { reveal } from "../lib/reveal";
  import { router } from "../lib/router.svelte";
  import { spotlight } from "../lib/spotlight";

  import { install, program, steps } from "../lib/quickstart";

  const NEW = "1.6";
  const features = [
    {
      title: "Search one partition at a time",
      since: "1.6",
      text: "Build separate graphs from a memory-mapped matrix. Limit how many graphs a query opens, verify saved files and switch back to an earlier generation.",
      figure: "ShardedIndex · epzero-shards",
    },
    {
      title: "Read during busy periods",
      since: "1.6",
      text: "Run several searches on one Collection at once. Writes wait for active readers and take priority over new searches.",
      figure: "Python and REST",
    },
    {
      title: "Choose how to handle missing shards",
      since: "1.6",
      text: "The experimental cluster can reject incomplete searches. Limit concurrent shard requests to keep the load on data nodes predictable.",
      figure: "require_complete · -search-fanout",
    },
    {
      title: "Embed from C, Go, Rust, or C#",
      since: "1.4",
      text: "Link the stable C11 ABI (epzero_c) with 27 exported symbols for standalone HNSW or durable hybrid HNSW+BM25+metadata stores—zero Python runtime required.",
      figure: "epzero_c.h · libepzero_c.so · epzero_c.dll",
    },
    {
      title: "Append-only sidecar WAL & Docker cluster",
      since: "1.4",
      text: "Spin up a 3-node replicated cluster with etcd and epzero-router in one Docker Compose command, backed by crash-safe CRC32C sidecar WALs.",
      figure: "deploy/docker-compose.yml · sidecars.wal",
    },
    {
      title: "Repair arrival-starved tails",
      since: "1.4",
      text: "Inspect layer-0 in-degree health without queries using in_degree_stats(), and repair newly inserted tail nodes in place with bounded zero-memory repair_tail().",
      figure: "in_degree_stats · repair_tail · POST /repair",
    },
    {
      title: "Retry interrupted imports",
      since: "1.3",
      text: "Use a batch ID in Python, REST or the snapshot CLI. Repeat the same request after a lost response. A different payload with the same ID is rejected.",
      figure: "Up to 65,536 recent batch IDs per collection",
    },
    {
      title: "Schedule graph maintenance",
      since: "1.3",
      text: "Preview pending work with maintain(dry_run=True). Limit the number of new slots refined per call or defer compaction when a second graph would exceed your allowance.",
      figure: "Refinement progress survives a restart",
    },
    {
      title: "Check your embedding model",
      since: "1.3",
      text: "Store a model fingerprint with the collection. Supply it again on open to catch a changed model revision, normalization setting or query prefix before mixing vectors.",
      figure: "Optional fingerprint validation on open",
    },
    {
      title: "Combine keywords and meaning",
      since: "1.0",
      text: "Match a product code with BM25 and a description with vector search. Fuse both rankings and apply metadata filters to narrow the results.",
      figure: "TextIndex · hybrid_search · Metadata",
    },
    {
      title: "Store several kinds of embeddings",
      since: "1.2",
      text: "Use sparse weights for terms, token vectors for passage retrieval or binary fingerprints for similarity search.",
      figure: "SparseIndex · MultiVectorIndex · BinaryIndex",
    },
    {
      title: "Check search quality as you grow",
      since: "1.2",
      text: "Inspect index health after a batch. Use representative queries to recalibrate search effort and measure recall on a separate sample.",
      figure: "health · recalibrate · auto_maintain",
    },
  ];

  const examples = [
    {
      id: "build",
      name: "Build and search",
      note: "Run this as a Python script after installing Epzero. It prints ten row IDs for the first query. Replace the generated vectors and queries with your own embeddings when you’re ready.",
      code: program,
    },
    {
      id: "upkeep",
      name: "Keep it accurate",
      since: "1.2",
      note: "Inspect the index after adding a batch. In production, use representative queries to check how much accuracy changes.",
      code: program + "\n\n" + `new_vectors = rng.standard_normal((100, 128), dtype=np.float32)
index.add(new_vectors)
print(index.health())
report = epzero.auto_maintain(index, queries=queries)
print(report["actions"])`,
    },
    {
      id: "growing",
      name: "Keep growing",
      since: "0.6",
      note: "A new batch can be harder to find. Try adding backlinks at insertion and refining the new nodes afterwards. Check recall before and after on your own data.",
      code: steps[0].code + "\n\n" + `index = epzero.build(vectors, extra_backlinks=8)
first = len(index)
batch = rng.standard_normal((100, 128), dtype=np.float32)
index.add(batch)
index.refine_links(ef=100, first=first)
print(index.search(batch[:1], k=3)[0])`,
    },
    {
      id: "multimodal",
      name: "Multi-modal",
      since: "1.2",
      note: "Try three small examples. Sparse vectors match terms, multi-vector search compares tokens, and binary search compares bit patterns.",
      code: `import numpy as np
import epzero

sparse = epzero.SparseIndex()
terms = np.array([12, 88], dtype=np.uint32)
weights = np.array([1.4, 0.9], dtype=np.float32)
sparse.add(0, terms, weights)
print(sparse.search(terms[:1], weights[:1], k=1))

rng = np.random.default_rng(42)
doc_tokens = rng.standard_normal((12, 128), dtype=np.float32)
colbert = epzero.MultiVectorIndex(dim=128, metric="cosine", quantize_sq8=True)
colbert.add(0, doc_tokens)
print(colbert.search(doc_tokens[:2], k=1))

vectors = rng.standard_normal((100, 1024), dtype=np.float32)
binary = epzero.BinaryIndex(dim_bits=1024)
binary.add_float(vectors)
print(binary.search_float(vectors[:1], k=3))`,
    },
    {
      id: "gpu",
      name: "CUDA GPU",
      since: "1.2",
      note: "Requires a separate CUDA build and compatible hardware. The CPU wheel can run the availability check.",
      code: steps[0].code + "\n\n" + `if epzero.gpu_available():
    flat = epzero.GpuIndex(dim=128, metric="cosine", use_fp16=True)
    flat.add(vectors)
    print(flat.search(queries, k=10)[0])
else:
    print("CUDA unavailable. Check your build and device.")`,
    },
    {
      id: "filters",
      name: "Metadata v2",
      since: "1.2",
      note: "Restrict search to a set of document IDs. Here the first two rows have different languages and only one satisfies both conditions.",
      code: program + "\n\n" + `meta = epzero.Metadata()
meta.set_many([0, 1], [
    {"lang": "en", "year": 2024},
    {"lang": "de", "year": 2021},
])
allowed = meta.select({"lang": "en", "year": {"$gte": 2022}})
print(index.search(queries[:1], k=1, filter=index.filter(allowed))[0])`,
    },
    {
      id: "durable-rest",
      name: "WAL & REST",
      since: "1.2",
      note: "Close and reopen a temporary collection. Use a persistent folder in your app. For HTTP access, start epzero-serve with a separate data directory and create collections through its API.",
      code: `from tempfile import TemporaryDirectory
import epzero
import numpy as np

vector = np.array([[0.6, 0.8]], dtype=np.float32)
with TemporaryDirectory() as folder:
    with epzero.Collection.open(folder, dim=2, text=True) as col:
        col.add(["doc-1"], vector, texts=["hello world"], batch_id="import-1")
        col.checkpoint()
    with epzero.Collection.open(folder) as col:
        print(col.retrieve(["query"], vectors=vector, k=1, mode="dense"))

# Separate server example for your shell, with TOKEN set first
# epzero-serve --data-dir ./server-data --port 8080 --auth-token "$TOKEN"`,
    },
    {
      id: "hybrid",
      name: "Hybrid search",
      since: "1.0",
      note: "Combine keyword matches with nearby vectors using reciprocal rank fusion. Each row must have the same ID in both indexes.",
      code: program + "\n\n" + `text = epzero.TextIndex()
documents = ["checkout error E-1042"] + ["help"] * (len(vectors) - 1)
text.add(None, documents)
labels, scores = epzero.hybrid_search(index, text, vectors[0], "E-1042", k=3)
print(labels)`,
    },
    {
      id: "ir",
      name: "Evaluate retrieval",
      since: "0.5",
      note: "Requires a local SciFact folder in BEIR format and document and query embeddings in the same order as the loaded records.",
      code: `from epzero import ir

corpus, queries, qrels = ir.load_beir("scifact")              # a BEIR dataset folder
collection = ir.Collection.build(list(corpus), doc_vectors, texts=list(corpus.values()), metric="cosine")
run = collection.retrieve(list(queries), vectors=query_vectors, texts=list(queries.values()),
                          k=100, mode="hybrid")                # or "dense", "keyword"
print(ir.evaluate(run, qrels))                                 # nDCG@10, R@100, MAP, MRR@10
ir.write_run(run, "run.txt", tag="my-system")                  # TREC format`,
    },
    {
      id: "langchain",
      name: "LangChain",
      install: 'pip install "epzero[langchain]"',
      note: "Supply your texts, metadata and LangChain embeddings object to build a searchable store.",
      code: `from epzero.langchain import EpzeroVectorStore

store = EpzeroVectorStore.from_texts(texts, embeddings, metadatas=metadatas)
store.similarity_search("reset my password", k=4, filter={"source": "faq"})
store.hybrid_search("error E-1042 at checkout", k=4)
retriever = store.as_retriever(search_kwargs={"k": 8})`,
    },
    {
      id: "llamaindex",
      name: "LlamaIndex",
      since: "0.5",
      install: 'pip install "epzero[llamaindex]"',
      note: "Supply LlamaIndex documents and configure your embedding model and language model before querying.",
      code: `from llama_index.core import StorageContext, VectorStoreIndex
from epzero.llamaindex import EpzeroVectorStore

store = EpzeroVectorStore(metric="cosine")
index = VectorStoreIndex.from_documents(documents, storage_context=StorageContext.from_defaults(vector_store=store))
index.as_query_engine().query("How do I reset my password?")
store.persist("./epzero-store")`,
    },
    {
      id: "haystack",
      name: "Haystack",
      since: "0.5",
      install: 'pip install "epzero[haystack]"',
      note: "Supply Haystack documents with embeddings and a matching query embedding.",
      code: `from haystack import Pipeline
from epzero.haystack import EpzeroDocumentStore, EpzeroEmbeddingRetriever

store = EpzeroDocumentStore(metric="cosine")
store.write_documents(documents)       # Documents with embeddings
pipeline = Pipeline()
pipeline.add_component("retriever", EpzeroEmbeddingRetriever(document_store=store, top_k=5))
pipeline.run({"retriever": {"query_embedding": embedding,
                            "filters": {"field": "meta.lang", "operator": "==", "value": "en"}}})`,
    },
    {
      id: "c-api",
      name: "C11 / Polyglot",
      since: "1.4",
      note: "Embed Epzero directly from C, C++, C# P/Invoke, Go (cgo), or Rust via the versioned C11 ABI without Python.",
      code: `#include "epzero/epzero_c.h"

epzero_store_t* s = epzero_store_open(
    "./my-store", 384, EPZERO_METRIC_COSINE, 0, 16, 200, EPZERO_SYNC_BATCH, 1);
epzero_store_upsert(s, 1, vec, 384, "checkout error E-1042", "{\\"lang\\":\\"en\\"}");

uint64_t ids[5]; float scores[5]; size_t n = 0;
epzero_store_search_hybrid(s, q, 384, "E-1042", 5, 64, 1.0, 1.0, 60.0, ids, scores, &n);
epzero_store_close(s);`,
    },
    {
      id: "docker-cluster",
      name: "Docker cluster",
      since: "1.4",
      note: "Launch a local 3-node C++ cluster with etcd, epzero-router, shared Bearer auth, and append-only CRC32C sidecar WALs.",
      code: `docker compose -f deploy/docker-compose.yml up --build -d

# Wait for router health, then search across 3 replicated nodes
curl -sf http://localhost:8080/healthz
curl -sf -H "Authorization: Bearer epzero-dev-token" \\
  http://localhost:8080/collections`,
    },
    {
      id: "shards",
      name: "Sharded search",
      since: "1.6",
      note: "Try four graphs with two open at once. For a large input, replace the generated matrix with a memory-mapped NumPy file. Row numbers are the IDs.",
      code: `import tempfile
import numpy as np
import epzero

rows = np.random.default_rng(7).normal(size=(4096, 64)).astype("f")
with tempfile.TemporaryDirectory() as folder:
    db = epzero.ShardedIndex.build(folder, rows, rows_per_shard=1024)
    print(db.verify())
    ids, distances = db.search(rows[:2], k=3, workers=2)
    print(ids)`,
    },
    {
      id: "cli",
      name: "Local CLI",
      since: "1.3",
      note: "Run in Bash from an empty directory. Check two records before building, then send a query vector through standard input.",
      code: `epzero-collection --version
cat > documents.jsonl <<'JSONL'
{"id":"guide","vector":[1,0],"text":"Getting started"}
{"id":"backup","vector":[0,1],"text":"Saving your documents"}
JSONL

epzero-collection validate documents.jsonl --dimensions 2
epzero-collection build ./documents documents.jsonl --metric cosine
echo '[1,0]' | epzero-collection query ./documents --vector - --k 1
epzero-collection query ./documents --mode keyword --text 'saving documents' --k 1`,
    },
  ];

  let active = $state("build");
  const current = $derived(examples.find((e) => e.id === active)!);

  let copied = $state("");
  let copyError = $state("");
  async function copy(text: string, key: string) {
    copyError = "";
    try {
      await navigator.clipboard.writeText(text);
      copied = key;
      setTimeout(() => copied === key && (copied = ""), 1600);
    } catch {
      copied = "";
      copyError = key;
    }
  }

  // Arrow keys move between tabs, as in any tab list.
  function onTabKey(event: KeyboardEvent) {
    const i = examples.findIndex((e) => e.id === active);
    const next = event.key === "ArrowRight" ? i + 1 : event.key === "ArrowLeft" ? i - 1 : event.key === "Home" ? 0 : event.key === "End" ? examples.length - 1 : -2;
    if (next === -2) return;
    event.preventDefault();
    active = examples[(next + examples.length) % examples.length].id;
    (event.currentTarget as HTMLElement).querySelector<HTMLElement>(`#tab-${active}`)?.focus();
  }
</script>

<div class="download">
  <header class="head container">
    <p class="eyebrow">Download</p>
    <h1><span class="gradient-text">pip install epzero</span><br />and it configures itself.</h1>
    <p class="section-lede">
      Use Epzero from Python to tune an index on your CPU, inspect the settings and check recall as your data changes.
      Integrations include LangChain, LlamaIndex and Haystack.
    </p>
    <div class="install" use:spotlight>
      <code><span class="prompt" aria-hidden="true">$</span> {install}</code>
      <button class="copy" onclick={() => copy(install, "install")} aria-label="Copy the install command">
        {copied === "install" ? "Copied" : "Copy"}
      </button>
    </div>
    {#if copyError === "install"}<p role="status">Select the install command above to copy it manually.</p>{/if}
    <p class="release">
      <span class="tag next">{OSS_VERSION}</span> on
      <a href="https://pypi.org/project/epzero/" target="_blank" rel="noopener noreferrer">PyPI</a>
      and
      <a href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">GitHub</a>
      for Linux, macOS and Windows. Check your installation with <code>epzero-collection --version</code>.
      <a href={`https://github.com/Lazeeez/Epzero/blob/v${OSS_VERSION}/docs/quickstart.md`} target="_blank" rel="noopener noreferrer">Installation guide ↗</a>
    </p>
  </header>

  <section class="container block" aria-labelledby="code-title">
    <h2 id="code-title" class="block-title" use:reveal>Try it in Python</h2>
    <div class="card panel code-panel" use:reveal>
      <!-- svelte-ignore a11y_interactive_supports_focus -->
      <div class="tabs" role="tablist" aria-label="Examples" tabindex="-1" onkeydown={onTabKey}>
        {#each examples as e (e.id)}
          <button
            id="tab-{e.id}"
            role="tab"
            aria-selected={active === e.id}
            aria-controls="panel-code"
            tabindex={active === e.id ? 0 : -1}
            class:on={active === e.id}
            onclick={() => (active = e.id)}
          >
            {e.name}{#if e.since}<span class="tag next small">{e.since}</span>{/if}
          </button>
        {/each}
      </div>
      <div id="panel-code" role="tabpanel" aria-labelledby="tab-{current.id}">
        <p class="note">{current.note}</p>
        {#if current.install}
          <p class="extra"><code>{current.install}</code></p>
        {/if}
        {#if copyError === current.id}<p role="status">Select the code below to copy it manually.</p>{/if}
        <div class="snippet">
          <button class="copy" onclick={() => copy(current.code, current.id)} aria-label="Copy this example">
            {copied === current.id ? "Copied" : "Copy"}
          </button>
          <pre><code>{@html highlight(current.code)}</code></pre>
        </div>
      </div>
    </div>
  </section>

  <section class="container block" aria-labelledby="features-title">
    <h2 id="features-title" class="block-title" use:reveal>What it does</h2>
    <ul class="features">
      {#each features as f, i (f.title)}
        <li class="card feature" use:reveal style:--reveal-delay="{(i % 3) * 0.06}s" use:spotlight>
          <span class="tag" class:next={f.since === NEW} class:now={f.since !== NEW}>{f.since}</span>
          <h3>{f.title}</h3>
          <p>{f.text}</p>
          <p class="figure num">{f.figure}</p>
        </li>
      {/each}
    </ul>
  </section>

  <section id="editions" class="container block" aria-labelledby="editions-title">
    <h2 id="editions-title" class="block-title" use:reveal>Editions</h2>
    <p class="caption lead" use:reveal>
      Both editions run inside your Python application. The stable release covers the embedded CPU library.
      CUDA requires a separate build. Test browser, GPU and cluster deployments on your target hardware.
    </p>
    <div class="editions">
      <article class="card edition" use:reveal use:spotlight>
        <span class="tag now">Open Source · MIT · {OSS_VERSION}</span>
        <h3>Epzero</h3>
        <p>
          Start here for local search, filters and persistent collections. Combine text and vector search,
          compress the index, and check recall as data arrives. Use Python directly or connect LangChain,
          LlamaIndex or Haystack. The source also includes an HTTP server and a Go cluster router.
        </p>
        <div class="edition-cta">
          <a class="btn btn-primary" href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>
          <a class="btn btn-ghost" href="https://pypi.org/project/epzero/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
        </div>
        <p class="edition-meta"><code>pip install epzero</code> · MIT licensed</p>
      </article>
      <article class="card edition pro" use:reveal={0.08} use:spotlight>
        <span class="tag next">{PRO_VERSION} · Stable CPU library</span>
        <h3>Epzero Pro</h3>
        <p>
          Choose Pro if you need more compact 4-bit search codes,
          or keep full vectors on disk for reranking. Use <code>MmapOverlay</code> to accept updates
          while the base index stays memory-mapped. Pro uses the same Python import as OSS.
        </p>
        <p class="edition-stats num">
          Compare the automatic and 4-bit settings on your own queries. Our CPU tests cover COCO, GIST, GooAQ and Fashion-MNIST.
        </p>
        <div class="edition-cta">
          <a class="btn btn-primary" href="mailto:licensing@epzero.dev?subject=Epzero%20Pro%20License">Request a license</a>
          <a class="btn btn-ghost" href={router.href("benchmarks", "#pro-benchmarks")}>Compare benchmark results</a>
        </div>
        <p class="edition-meta"><a href="mailto:licensing@epzero.dev?subject=Epzero%20Pro%20License">licensing@epzero.dev</a> · Licensed private wheels</p>
      </article>
    </div>
  </section>

  <section class="container block next-steps" aria-label="Where to go next">
    <div class="card panel ctas" use:reveal use:spotlight>
      <div>
        <h2>See it before you install it</h2>
        <p>Search 29,825 photos with the same engine in your browser, or benchmark it on your own embeddings, configured automatically.</p>
      </div>
      <div class="actions">
        <a class="btn btn-primary" href={router.href("try")}>Open the playground <span aria-hidden="true">→</span></a>
        <a class="btn btn-ghost" href={router.href("benchmarks", "#lab")}>Benchmark your vectors</a>
        <a class="btn btn-ghost" href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
        <a class="btn btn-ghost" href="https://pypi.org/project/epzero/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
      </div>
    </div>
  </section>
</div>

<style>
  .download {
    padding: calc(var(--nav-h) + 72px) 0 40px;
  }
  .head h1 {
    font-size: clamp(38px, 6vw, 72px);
    letter-spacing: -0.045em;
    line-height: 1.02;
    text-wrap: balance;
  }
  .install {
    display: inline-flex;
    max-width: 100%;
    align-items: center;
    gap: 16px;
    margin-top: 32px;
    padding: 10px 10px 10px 18px;
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    background: var(--surface);
  }
  .install code {
    min-width: 0;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    padding: 0;
    border: 0;
    background: none;
    font: 500 16px var(--mono);
    color: var(--text);
  }
  .install .prompt {
    margin-right: 8px;
    color: var(--muted);
  }
  .copy {
    padding: 6px 12px;
    border: 1px solid var(--border);
    border-radius: 9px;
    background: var(--glass-fill);
    color: var(--text-2);
    font: 600 12.5px var(--font);
    cursor: pointer;
    transition:
      color 0.2s,
      border-color 0.2s;
  }
  .copy:hover {
    color: var(--text);
    border-color: var(--text-2);
  }
  .release {
    margin: 16px 0 0;
    color: var(--text-2);
    font-size: 14px;
  }
  .tag {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font: 600 11.5px var(--mono);
    vertical-align: 1px;
  }
  .tag.now {
    color: var(--text-2);
    background: color-mix(in srgb, var(--text-2) 12%, transparent);
  }
  .tag.next {
    color: var(--accent-strong);
    background: color-mix(in srgb, var(--accent) 16%, transparent);
  }
  .tag.small {
    margin-left: 7px;
    padding: 0 6px;
    font-size: 10.5px;
  }
  .block {
    margin-top: clamp(56px, 8vw, 96px);
  }
  .block-title {
    font-size: clamp(26px, 3.4vw, 38px);
  }
  .features {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 22px;
    margin: 34px 0 0;
    padding: 0;
    list-style: none;
  }
  .feature {
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
    padding: 28px;
  }
  .feature h3 {
    margin: 4px 0 0;
    font-size: 18.5px;
    line-height: 1.3;
    letter-spacing: -0.02em;
  }
  .feature p {
    margin: 0;
    color: var(--text-2);
    font-size: 15px;
    line-height: 1.68;
  }
  .feature .figure {
    margin-top: auto;
    padding-top: 14px;
    border-top: 1px solid var(--border);
    color: var(--text);
    font: 500 13px/1.55 var(--mono);
    overflow-wrap: anywhere;
  }
  .feature .tag {
    align-self: flex-start;
  }
  .panel {
    padding: clamp(22px, 3.2vw, 34px);
    background: color-mix(in srgb, var(--surface-solid) 72%, transparent);
  }
  .code-panel {
    margin-top: 32px;
  }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 24px;
  }
  .tabs button {
    display: inline-flex;
    align-items: center;
    min-height: 40px;
    padding: 9px 16px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: transparent;
    color: var(--text-2);
    font: 550 14px var(--font);
    cursor: pointer;
    transition:
      color 0.2s,
      border-color 0.2s,
      background 0.2s;
  }
  .tabs button:hover {
    color: var(--text);
  }
  .tabs button.on {
    border-color: var(--border-strong);
    background: var(--surface);
    color: var(--text);
  }
  .note {
    max-width: 760px;
    margin: 0 0 12px;
    color: var(--text-2);
    font-size: 15px;
    line-height: 1.6;
  }
  .extra {
    margin: 0 0 12px;
  }
  .extra code {
    font: 13px var(--mono);
    color: var(--text);
  }
  .snippet {
    position: relative;
  }
  .snippet .copy {
    position: absolute;
    top: 10px;
    right: 10px;
    z-index: 1;
  }
  pre {
    margin: 0;
    padding: 18px 80px 18px 20px;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface-solid);
    font: 13.5px/1.7 var(--mono);
    color: var(--text);
    tab-size: 4;
  }
  /* The site's inline-code chip, undone inside a block. */
  pre code {
    padding: 0;
    border: 0;
    border-radius: 0;
    background: none;
    font: inherit;
    color: inherit;
  }
  pre :global(.c) {
    color: var(--muted);
  }
  pre :global(.s) {
    color: var(--good);
  }
  pre :global(.k) {
    color: var(--accent-strong);
  }
  .caption {
    max-width: 760px;
    margin: 18px 0 0;
    color: var(--text-2);
    font-size: 15px;
    line-height: 1.65;
  }
  .caption.lead {
    margin: 10px 0 24px;
  }
  .editions {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 22px;
  }
  .edition {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding: 32px;
  }
  .edition .tag {
    align-self: flex-start;
  }
  .edition.pro {
    border-color: color-mix(in srgb, var(--accent) 42%, var(--border));
  }
  .edition h3 {
    margin: 2px 0 0;
    font-size: 22px;
    line-height: 1.2;
  }
  .edition p {
    margin: 0;
    color: var(--text-2);
    font-size: 14.5px;
    line-height: 1.65;
  }
  .edition-stats {
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    color: var(--text);
    font: 500 12.5px/1.55 var(--mono);
  }
  .edition-meta {
    margin: 0;
    color: var(--muted);
    font: 500 12.5px var(--mono);
  }
  .edition-cta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 12px;
    margin-top: auto;
    padding-top: 8px;
  }
  .ctas {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 20px 32px;
  }
  .ctas h2 {
    margin: 0;
    font-size: 22px;
  }
  .ctas p {
    max-width: 520px;
    margin: 6px 0 0;
    color: var(--text-2);
    font-size: 15px;
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    justify-content: flex-end;
  }
  @media (max-width: 980px) {
    .features {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .ctas {
      grid-template-columns: 1fr;
    }
    .actions {
      justify-content: flex-start;
    }
  }
  @media (max-width: 820px) {
    .editions {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 640px) {
    .download {
      padding: calc(var(--nav-h) + 32px) 0 36px;
    }
    .head h1 {
      font-size: clamp(32px, 8.2vw, 44px);
    }
    .features {
      grid-template-columns: 1fr;
    }
    .feature,
    .edition {
      padding: 20px;
    }
    .install {
      display: flex;
      justify-content: space-between;
      width: 100%;
      padding: 10px 10px 10px 14px;
      gap: 10px;
    }
    .install code {
      font-size: 14px;
      overflow-x: auto;
    }
    .tabs {
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }
    .tabs button {
      padding: 8px 13px;
      font-size: 13px;
      min-height: 40px;
    }
    pre {
      padding: 46px 14px 16px;
      font-size: 12.5px;
    }
    .edition-cta,
    .actions {
      flex-direction: column;
      align-items: stretch;
      width: 100%;
    }
    .edition-cta .btn,
    .actions .btn {
      width: 100%;
    }
  }
</style>
