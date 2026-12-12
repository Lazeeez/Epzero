<script lang="ts">
  import { highlight } from "../lib/highlight";
  import { reveal } from "../lib/reveal";
  import { router } from "../lib/router.svelte";
  import { spotlight } from "../lib/spotlight";

  const NEW = "1.3";
  const features = [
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
      title: "Native CUDA GPU & Multi-GPU",
      since: "1.2",
      text: "Optional C++ CUDA backend (EPZERO_BUILD_CUDA=AUTO|ON): GpuIndex FP32/FP16 Tensor-Core GEMM exact search, GpuHnswIndex with 4× SQ8 + on-GPU FP16/FP32 exact rerank, MultiGpuHnswIndex sharding, zero-rebuild Index.to_gpu(), and cuBLAS PCA/exact-kNN offload.",
      figure: "Single-GPU & Multi-GPU HNSW with on-GPU exact top-K rerank",
    },
    {
      title: "Self-healing upkeep & presets",
      since: "1.2",
      text: "BuildPreset (fast, streaming, high_recall), online auto_shift_fallback with search_stats() telemetry for out-of-distribution queries, and zero-knob epzero.auto_maintain() / Collection.maintain() closing the health() → repair loop in place.",
      figure: "Presets + online shift rescue + one-call self-healing",
    },
    {
      title: "Sparse, ColBERT, Binary & Text v2",
      since: "1.2",
      text: "Native SparseIndex (Block-Max WAND for SPLADE/BGE-M3/BM42), MultiVectorIndex (ColBERT/ColPali MaxSim in FP32 or 4× SQ8), BinaryIndex (32× POPCNT HNSW), TextIndex v2 (Unicode folding, CJK bigrams, phrases, prefix, fuzzy), and Index.add_int8().",
      figure: "Dense + BM25 v2 + Sparse + ColBERT + Binary in one engine",
    },
    {
      title: "Metadata v2 & payload links",
      since: "1.2",
      text: "Array fields ($contains_any/$contains_all), GeoPoint ($geo_radius Haversine with latitude bands), opt-in 3-gram $contains index, compound $and/$or/$not, in-place patch(), facets()/stats(), and Qdrant-style build_payload_links().",
      figure: "Sublinear prefix, geo, trigram & selective-filter search",
    },
    {
      title: "4-bit RaBitQ & auto-4bit",
      since: "1.2",
      text: "Extended 4-bit RaBitQ (keep_vectors=False) with 4-way SIMD integer scoring, rotated 4-bit principal directions (1.1), and smart auto-4bit on flat high-dimensional spaces (nav_dim=0, dim>=256, recall<=0.96).",
      figure: "~7.5× RAM reduction in 4-bit RaBitQ compressed-only mode",
    },
    {
      title: "Multi-modal WAL & REST server",
      since: "1.2",
      text: "Crash-safe multi-modal Collection.open() (Database CRC32C WAL with batched group commit + docs.wal + Sparse/ColBERT/Binary persistence) plus the zero-dependency epzero-serve / EpzeroServer HTTP/REST server with OpenAPI 3.0 and Bearer auth.",
      figure: "epzero-serve --data-dir ./col --port 8080 --auth-token …",
    },
    {
      title: "ARMv8.2 SDOT & hardened cluster",
      since: "1.2",
      text: "Runtime-dispatched ARMv8.2 SDOT (vdotq_s32) SQ8/SQ4 kernels plus end-to-end TLS & Bearer auth between epzero-router and epzero-node, quorum writes (-min-isr, -strict-failover), and replicated Dense, Sparse, MultiVector & Binary sidecars.",
      figure: "AVX-512 · AVX2/VNNI · NEON/SDOT · CUDA · WASM SIMD128",
    },
    {
      title: "Atomic collections & CLI",
      since: "1.0",
      text: "epzero.ir.Collection saves vectors, text and IDs as atomic generation snapshots with live-only v2 metadata, compaction (--shrink-capacity) and the epzero-collection CLI.",
      figure: "epzero-collection build · upsert · query · compact · prune",
    },
    {
      title: "Faster search & 4-way SIMD",
      since: "1.0",
      text: "4-way unrolled AVX2/VNNI/AVX-512/F16C kernels, zero-branch search dispatch, an 8-byte branchless Beam, transposed outlier projection and sliding-window rerank prefetch.",
      figure: "+7–19% QPS on local interleaved A/B runs, identical results",
    },
    {
      title: "Filtered hybrid & live guard",
      since: "1.0",
      text: "Native C++ filters on TextIndex.search and hybrid_search, live add()/reserve() while RecallGuard is attached, striped writer locks and contiguous TombstoneBeam.",
      figure: "Zero post-filter over-fetching in BM25 and hybrid",
    },
    {
      title: "Lean framework adapters",
      since: "1.0",
      text: "LangChain, LlamaIndex and Haystack stores read vectors straight from the engine (no duplicate Python vector arrays) and load native index.epzero directly.",
      figure: "Direct native persistence, no load-time graph rebuild",
    },
    {
      title: "Fair to new data",
      since: "0.6",
      text: "A graph grown by appending serves its newest vectors worst. extra_backlinks and refine_links(first=…) give each new batch the incoming links a rebuild would.",
      figure: "The newest vectors' extra misses removed, for 9% more insertion work",
    },
    {
      title: "Searches deeper at k = 100",
      since: "0.6",
      text: "With a walk on principal directions, the re-rank with full vectors now scores as many candidates as the beam holds, so wide searches find their last neighbours.",
      figure: "Highest recall@100 on GIST1M: 0.910 → 0.995",
    },
    {
      title: "4-bit codes",
      since: "0.6",
      text: "code_bits=4 walks the same graph on half the bytes per node, with kernels for AVX2, AVX-512, VNNI and NEON. Opt-in: it pays on some embeddings and not others.",
      figure: "25–43% faster on GooAQ and Yahoo",
    },
    {
      title: "The right walk for unlike queries",
      since: "0.6",
      text: "check_walk=True, with your queries: when they don't look like the data, the build times walking on the data's directions against not, and keeps the faster. Opt-in.",
      figure: "COCO, text searching images: recall 0.82 → 0.996",
    },
    {
      title: "Clear errors",
      since: "0.6",
      text: "NaN and infinite vectors are refused with their row; other libraries' metric names and pathlib paths are accepted; a negative k says so.",
      figure: "ValueError: row 42 contains NaN (column 5)",
    },
    {
      title: "Configures itself",
      since: "0.4",
      text: "epzero.build chooses 8-bit codes, principal directions, build passes, the re-rank and the beam width for your recall target, and times prefetching on your CPU.",
      figure: "Within 1–5% of hand-tuned settings on three CPUs",
    },
    {
      title: "Keeps itself accurate",
      since: "0.5",
      text: "health() says when an index needs recalibrating, requantizing, compacting or rebuilding, and each fix runs in place.",
      figure: "After a 4 sd drift: beam width 200 → 12, in half a rebuild's time",
    },
    {
      title: "Spots unlike queries",
      since: "0.5",
      text: "check_queries() measures whether queries look like the data. Text searching images doesn't, and recall calibrated on the data then overstates theirs.",
      figure: "Recall 0.74–0.80 → 0.945–0.960 once recalibrated on the queries",
    },
    {
      title: "Grows in place",
      since: "0.5",
      text: "add() past capacity copies the nodes into larger blocks and keeps the graph, so stores no longer rebuild themselves as they fill.",
      figure: "40,000 documents into LangChain: 6.0 s → 3.4 s",
    },
    {
      title: "Metadata in the engine",
      since: "0.5",
      text: "Typed fields per label with an inverted index; equality, set and range filters compile into the search's own filter.",
      figure: "{\"year\": {\"$gte\": 2022}, \"lang\": [\"en\", \"de\"]}",
    },
    {
      title: "LangChain, LlamaIndex, Haystack",
      since: "0.5",
      text: "A vector store for each, with filters run in the engine.",
      figure: "Each passes its framework's own test suite",
    },
    {
      title: "Retrieval evaluation",
      since: "0.5",
      text: "epzero.ir: documents under string ids, dense, keyword and hybrid runs, TREC run files, and nDCG, MAP, recall and MRR scored exactly as trec_eval does.",
      figure: "Hybrid nDCG@10 0.713 on BEIR SciFact",
    },
    {
      title: "Stemmed keyword search",
      since: "0.5",
      text: "BM25 reduces English words to their Porter stems, so “connections” finds “connected”; the same algorithm Lucene uses.",
      figure: "BM25 nDCG@10 0.660 → 0.688 on SciFact",
    },
    {
      title: "Linux, macOS and Windows",
      since: "0.5",
      text: "Wheels for x86-64 and ARM64 Linux, Apple silicon and Intel Macs, and Windows, for Python 3.10–3.13. 16-bit full vectors halve memory, opt-in.",
      figure: "One C++ engine, built with GCC, Clang and MSVC",
    },
  ];

  const examples = [
    {
      id: "build",
      name: "Build and search",
      note: "No settings needed. The plan lists every choice and the reason for it, and is saved inside the index.",
      code: `import numpy as np
import epzero

vectors = np.load("embeddings.npy")                  # (n, dim) float32
index = epzero.build(vectors, metric="cosine")       # configured for this data and this machine
labels, distances = index.search(queries, k=10)      # at the effort calibrated for recall 0.95
print(index.plan)                                    # every choice, and why

index = epzero.build(vectors, metric="cosine", recall=0.99)          # another target
index = epzero.build(vectors, metric="cosine", preset="streaming")   # fast | streaming | high_recall
index = epzero.build(vectors, metric="cosine", queries=my_queries)   # calibrate on real queries
index.save("my.epz")                                 # the settings travel with the index
index = epzero.Index.load("my.epz")`,
    },
    {
      id: "upkeep",
      name: "Keep it accurate",
      since: "1.2",
      note: "An index keeps changing after the build. health() reports drift or churn, search_stats() tracks online shift fallbacks, and auto_maintain() runs only the repairs needed in place.",
      code: `print(index.health())                                # growth, deletes, code drift, fit of the directions, advice
labels, dists, stats = index.search_stats(queries, k=10)
print(stats["shift_fallback_rate"])                  # online OOD shift rescue rate (auto_shift_fallback=True)
report = epzero.auto_maintain(index, queries=queries)  # zero-knob closed-loop upkeep (compact / retrain / recalibrate)
print(report.actions_taken)
index.add(new_vectors)                               # grows in place past its capacity`,
    },
    {
      id: "growing",
      name: "Keep growing",
      since: "0.6",
      note: "A graph grown by appending finds its newest vectors less often than a rebuild would. Two options make batches behave like a rebuild.",
      code: `index = epzero.build(vectors, extra_backlinks=8)    # each insertion is also linked from 8 nearby nodes
first = len(index)                                  # before a batch (nothing removed since)
index.add(batch, labels=batch_labels)
index.refine_links(ef=100, first=first)             # at a checkpoint: reconnect the batch`,
    },
    {
      id: "multimodal",
      name: "Multi-modal",
      since: "1.2",
      note: "Native C++ indexes for SPLADE/BGE-M3 sparse vectors (exact Block-Max WAND), ColBERT/ColPali late-interaction MaxSim (FP32 or 4× SQ8), and 32× bit-packed binary Hamming HNSW.",
      code: `import numpy as np, epzero

# Sparse vectors (SPLADE / BGE-M3 / BM42) with Block-Max WAND
sparse = epzero.SparseIndex()
sparse.add(0, np.array([12, 88], dtype=np.uint32), np.array([1.4, 0.9], dtype=np.float32))
s_labels, s_scores = sparse.search(np.array([12], dtype=np.uint32), np.array([1.0], dtype=np.float32), k=10)

# ColBERT / ColPali MaxSim (FP32 or 4x compressed SQ8)
colbert = epzero.MultiVectorIndex(dim=128, metric="cosine", quantize_sq8=True)
colbert.add(0, doc_tokens)                  # shape (n_tokens, 128)
c_labels, c_scores = colbert.search(query_tokens, k=10)

# 32x bit-packed Binary Hamming HNSW (hardware POPCNT)
binary = epzero.BinaryIndex(dim_bits=1024)
binary.add_float(vectors)
b_labels, b_dists = binary.search_float(queries, k=10)`,
    },
    {
      id: "gpu",
      name: "CUDA GPU",
      since: "1.2",
      note: "Optional native CUDA C++ backend (build with -DEPZERO_BUILD_CUDA=ON): FP32/FP16 Tensor-Core exact search, SQ8 + on-GPU FP16/FP32 exact-rerank GPU HNSW, MultiGpuHnswIndex, zero-rebuild CPU-to-GPU transfer, and cuBLAS PCA/exact-kNN offload.",
      code: `import epzero

if epzero.gpu_available():
    # Exact batched search on Tensor Cores (FP16 or FP32)
    flat_gpu = epzero.GpuIndex(dim=768, metric="cosine", use_fp16=True)
    flat_gpu.add(vectors)
    labels, dists = flat_gpu.search(queries, k=10)

    # Or move an existing CPU HNSW graph straight to the GPU (4x SQ8 + on-GPU FP16 exact rerank)
    gpu_hnsw = index.to_gpu(use_sq8=True, rerank_on_gpu=True)
    labels, dists = gpu_hnsw.search(queries, k=10, ef=64)`,
    },
    {
      id: "filters",
      name: "Metadata v2",
      since: "1.2",
      note: "Typed scalar, array and geo fields per label with inverted, latitude-band geo, and opt-in 3-gram substring indexes, plus Qdrant-style payload-aware HNSW shortcut edges.",
      code: `meta = epzero.Metadata()
meta.enable_trigram_index("title")
meta.set_many(labels, [
    {"lang": "en", "year": 2024, "tags": ["rag", "cpp"], "loc": {"lat": 37.77, "lon": -122.42}, "title": "Epzero Guide"},
    ...,
])
allowed = meta.select({"$and": [
    {"lang": ["en", "de"], "year": {"$gte": 2022}},
    {"tags": {"$contains_any": ["rag"]}},
    {"loc": {"$geo_radius": {"lat": 37.78, "lon": -122.41, "radius_m": 5000}}},
    {"title": {"$contains": "epzero", "$icase": True}},
]})
labels, distances = index.search(queries, k=10, filter=index.filter(allowed))
index.build_payload_links([en_labels, de_labels])              # shortcut edges for selective filters`,
    },
    {
      id: "durable-rest",
      name: "WAL & REST",
      since: "1.2",
      note: "Crash-safe multi-modal WAL-backed collections (Database CRC32C WAL with group commit + docs.wal + Sparse/ColBERT/Binary persistence) and a zero-dependency HTTP/REST server with OpenAPI 3.0 and Bearer token authentication.",
      code: `import epzero

# Crash-safe multi-modal WAL-backed collection (dense + BM25 + sparse + multivector + binary)
col = epzero.Collection.open("./my_collection", dim=768, text=True, sparse=True)
col.add(["doc-1"], vectors[:1], texts=["hello world"], metadatas=[{"lang": "en"}])
col.maintain()                                 # zero-knob health check + in-place upkeep
col.checkpoint()

# Start the zero-dependency REST server from Python or CLI:
# $ epzero-serve --data-dir ./my_collection --port 8080 --auth-token "$TOKEN"
server = epzero.EpzeroServer("./my_collection", host="127.0.0.1", port=8080, auth_token="secret")`,
    },
    {
      id: "hybrid",
      name: "Hybrid search",
      since: "1.0",
      note: "Keyword search beside the vectors, merged by reciprocal rank fusion, with optional native C++ metadata filters on both sides.",
      code: `text = epzero.TextIndex()              # BM25, English words stemmed
text.add(None, documents)              # labels 0..n-1, matching the index
labels, scores = epzero.hybrid_search(index, text, query_vector, "error E-1042 at checkout", k=10)
labels, scores = epzero.hybrid_search(index, text, query_vector, "error E-1042", k=10, filter=allowed)`,
    },
    {
      id: "ir",
      name: "Evaluate retrieval",
      since: "0.5",
      note: "Retrieval experiments end to end, scored exactly as trec_eval scores them, with run files ready for TREC or CLEF.",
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
      note: "Similarity with scores, maximal marginal relevance, metadata filters in the engine, hybrid search, and saving to a folder.",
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
      note: "Nodes with their text and metadata, LlamaIndex's filters run in the engine, delete by document, and persistence.",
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
      note: "A document store and an embedding retriever for pipelines, with Haystack's filter syntax run in the engine.",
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
      id: "cli",
      name: "Local CLI",
      since: "1.0",
      note: "Manage durable local collections from the shell with atomic generation snapshots, tombstone compaction and optional local Sentence Transformers embedding.",
      code: `epzero-collection build ./documents documents.jsonl --metric cosine
epzero-collection query ./documents --vector '[1,0]' --k 5
epzero-collection query ./documents --mode keyword --text 'saving documents' --k 5
epzero-collection upsert ./documents updates.jsonl
epzero-collection compact ./documents --shrink-capacity --threads 1
epzero-collection prune ./documents --keep 2 --apply`,
    },
  ];

  // BEIR, all-MiniLM-L6-v2 embeddings, scored with epzero.ir (examples/04_retrieval_evaluation.ipynb).
  const beir = [
    { name: "SciFact", docs: "5,183", queries: 300, keyword: [0.688, 0.931], dense: [0.645, 0.925], hybrid: [0.713, 0.964] },
    { name: "NFCorpus", docs: "3,633", queries: 323, keyword: [0.321, 0.248], dense: [0.313, 0.299], hybrid: [0.354, 0.325] },
  ];

  let active = $state("build");
  const current = $derived(examples.find((e) => e.id === active)!);

  let copied = $state("");
  async function copy(text: string, key: string) {
    try {
      await navigator.clipboard.writeText(text);
      copied = key;
      setTimeout(() => copied === key && (copied = ""), 1600);
    } catch {
      copied = "";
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
      The engine behind this site, from Python: it chooses its own settings for your data and your machine, says why, offers maintenance as
      the data changes, and plugs into LangChain, LlamaIndex and Haystack. Open source, MIT licensed.
    </p>
    <div class="install" use:spotlight>
      <code><span class="prompt" aria-hidden="true">$</span> pip install epzero</code>
      <button class="copy" onclick={() => copy("pip install epzero", "install")} aria-label="Copy the install command">
        {copied === "install" ? "Copied" : "Copy"}
      </button>
    </div>
    <p class="release">
      <span class="tag next">1.3.0</span> on
      <a href="https://pypi.org/project/epzero/" target="_blank" rel="noopener noreferrer">PyPI</a>
      and
      <a href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">GitHub</a>
      now, for Linux, macOS and Windows. The <span class="tag next">1.3</span> tags mark new features. Back up your closed collection before upgrading.
    </p>
  </header>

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

  <section class="container block" aria-labelledby="code-title">
    <h2 id="code-title" class="block-title" use:reveal>In code</h2>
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
        <div class="snippet">
          <button class="copy" onclick={() => copy(current.code, current.id)} aria-label="Copy this example">
            {copied === current.id ? "Copied" : "Copy"}
          </button>
          <pre><code>{@html highlight(current.code)}</code></pre>
        </div>
      </div>
    </div>
  </section>

  <section class="container block" aria-labelledby="beir-title">
    <h2 id="beir-title" class="block-title" use:reveal>Retrieval quality, scored as TREC scores it</h2>
    <p class="caption lead" use:reveal>
      Two BEIR datasets, embedded with the small all-MiniLM-L6-v2 model and searched with <code>epzero.ir</code>. The dense scores match the model's
      published ones exactly; hybrid search beats both of its halves.
    </p>
    <div class="card panel" use:reveal use:spotlight>
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div class="table-wrap" tabindex="0" role="region" aria-label="BEIR results">
        <table>
          <thead>
            <tr><th>Dataset</th><th>Keyword (BM25)</th><th>Dense</th><th>Hybrid</th></tr>
          </thead>
          <tbody>
            {#each beir as b (b.name)}
              <tr>
                <td><b>{b.name}</b><span class="meta">{b.docs} documents · {b.queries} queries</span></td>
                {#each [b.keyword, b.dense, b.hybrid] as [ndcg, recall], i (i)}
                  <td class="num" class:best={i === 2}>
                    <span class="score">{ndcg.toFixed(3)}</span><span class="meta">recall@100 {recall.toFixed(3)}</span>
                  </td>
                {/each}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </div>
    <p class="caption" use:reveal>
      nDCG@10, the measure BEIR and TREC rank by. With English words stemmed, keyword search is above BEIR's Anserini baseline on SciFact (0.665) and
      close to it on NFCorpus (0.325); on hybrid, the claims share exact terms with their abstracts (gene names, drugs) that the small
      model blurs, while the embeddings find paraphrases that share no word. The same toolkit carries Epzero's research on how retrieval holds up as
      a collection changes over time.
    </p>
  </section>

  <section id="editions" class="container block" aria-labelledby="editions-title">
    <h2 id="editions-title" class="block-title" use:reveal>Editions</h2>
    <p class="caption lead" use:reveal>
      Epzero is open-core: the full 1.3.0 engine is MIT-licensed on PyPI, while <strong>Epzero Pro 1.4</strong> adds our proprietary
      <code>SAH-SQ4</code> engine, disk-tiered <code>v7 mmap</code> + writable <code>MmapOverlay</code>, and GPU SAH-SQ4 offload for
      demanding high-dimensional, out-of-core, and cross-modal workloads.
    </p>
    <div class="editions">
      <article class="card edition" use:reveal use:spotlight>
        <span class="tag now">Open Source · MIT · 1.3.0</span>
        <h3>Epzero</h3>
        <p>
          Full C++20 HNSW engine with 8-bit &amp; 4-bit SQ8/RaBitQ quantization, principal-direction walk, <code>epzero.build</code>
          presets &amp; <code>auto_maintain()</code>, online <code>auto_shift_fallback</code>, Recall Guard, multi-modal Sparse / ColBERT /
          Binary / Text v2 / Int8, Metadata v2 + payload links, CUDA GPU (SQ8 + on-GPU rerank &amp; Multi-GPU), WAL group-commit
          <code>Collection.open()</code>, TLS/quorum cluster, <code>epzero-serve</code> REST API, <code>epzero.ir</code>, and
          LangChain / LlamaIndex / Haystack stores.
        </p>
        <div class="edition-cta">
          <a class="btn btn-primary" href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>
          <a class="btn btn-ghost" href="https://pypi.org/project/epzero/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
        </div>
        <p class="edition-meta"><code>pip install epzero</code> · MIT licensed</p>
      </article>
      <article class="card edition pro" use:reveal={0.08} use:spotlight>
        <span class="tag next">1.4.0 · Stable CPU library</span>
        <h3>Epzero Pro</h3>
        <p>
          Everything in Epzero 1.3.0 plus our proprietary <strong>SAH-SQ4</strong> coupled subspace-rotated 4-bit traversal engine,
          single-file disk-tiered <code>v7 mmap</code> with batched async OS prefetch, crash-safe writable RAM delta <code>MmapOverlay</code>
          (<code>overlay.wal</code> + atomic <code>flush_to_v7</code> + <code>epzero-node --mmap-overlay</code>), CUDA GPU SAH-SQ4
          training/bridging, C++ automatic 4-bit/8-bit fallback (<code>measure_quantization</code>), and
          <code>epzero-node --quantization sah4</code>—drop-in compatible with the <code>epzero</code> Python API.
        </p>
        <p class="edition-stats num">
          In a Pro 1.3.1 benchmark at k=100 on GIST, SAH4-half reduced p99 from 0.998 ms with Pro auto to 0.749 ms. On COCO at the same depth it raised p99 from 1.565 to 2.116 ms. Start with auto and check the explicit preset on representative queries at your required recall.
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
    align-items: center;
    gap: 16px;
    margin-top: 32px;
    padding: 10px 10px 10px 18px;
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    background: var(--surface);
  }
  .install code {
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
    gap: 16px;
    margin: 28px 0 0;
    padding: 0;
    list-style: none;
  }
  .feature {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
    padding: 22px;
  }
  .feature h3 {
    margin: 4px 0 0;
    font-size: 18px;
    letter-spacing: -0.02em;
  }
  .feature p {
    margin: 0;
    color: var(--text-2);
    font-size: 14.5px;
    line-height: 1.6;
  }
  .feature .figure {
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    color: var(--text);
    font: 500 12.5px/1.5 var(--mono);
    overflow-wrap: anywhere;
  }
  .feature .tag {
    align-self: flex-start;
  }
  .panel {
    padding: clamp(18px, 3vw, 28px);
    background: color-mix(in srgb, var(--surface-solid) 72%, transparent);
  }
  .code-panel {
    margin-top: 28px;
  }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 18px;
  }
  .tabs button {
    display: inline-flex;
    align-items: center;
    padding: 8px 13px;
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
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
  }
  th,
  td {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    white-space: nowrap;
  }
  th {
    color: var(--muted);
    font: 500 12.5px var(--mono);
  }
  th:first-child,
  td:first-child {
    text-align: left;
  }
  tbody tr:last-child td {
    border-bottom: 0;
  }
  td .meta {
    display: block;
    margin-top: 3px;
    color: var(--text-2);
    font-size: 12px;
  }
  td .score {
    font-size: 18px;
    font-weight: 650;
  }
  td.best .score {
    color: var(--accent-strong);
  }
  .editions {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  .edition {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 26px;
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
      flex-wrap: nowrap;
      overflow-x: auto;
      padding-bottom: 6px;
      margin-bottom: 14px;
      scrollbar-width: none;
      -webkit-overflow-scrolling: touch;
    }
    .tabs::-webkit-scrollbar {
      display: none;
    }
    .tabs button {
      flex: 0 0 auto;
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
