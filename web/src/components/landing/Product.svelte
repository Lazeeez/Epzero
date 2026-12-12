<script lang="ts">
  import { router } from "../../lib/router.svelte";
  import { reveal } from "../../lib/reveal";
  import { spotlight } from "../../lib/spotlight";

  const tiles = [
    {
      kicker: "Configures & heals itself",
      since: "1.3.0",
      title: "Presets, auto-tuning & auto_maintain()",
      text: "epzero.build picks SQ8, rotated/auto 4-bit or compressed 4-bit RaBitQ with fast / streaming / high_recall presets, rescues shifted queries online (auto_shift_fallback), and repairs drift or churn via epzero.auto_maintain().",
      figure: "Inspect the saved plan and validate on held-out queries",
    },
    {
      kicker: "Multi-modal & GPU",
      since: "1.3.0",
      title: "Dense, sparse, ColBERT, binary & CUDA",
      text: "Native SparseIndex (Block-Max WAND), MultiVectorIndex (ColBERT MaxSim), 32× BinaryIndex, TextIndex v2 (Unicode/CJK/phrases/fuzzy), Metadata v2 + payload links, plus CUDA GpuIndex, SQ8 + on-GPU rerank GpuHnswIndex & MultiGpuHnswIndex.",
      figure: "One C++20 engine for dense, hybrid, late-interaction & GPU",
    },
    {
      kicker: "Plugs in & serves",
      since: "1.3.0",
      title: "WAL collections, cluster & frameworks",
      text: "Crash-safe multi-modal Collection.open() with WAL group commit, epzero-serve HTTP/REST (OpenAPI 3.0), TLS/quorum-replicated cluster (dense + sidecars), epzero.ir TREC evaluation, and LangChain, LlamaIndex and Haystack stores.",
      figure: "Evaluate ranked results with your own relevance judgments",
    },
  ];
</script>

<section class="product section" aria-labelledby="product-title">
  <div class="container">
    <header use:reveal>
      <p class="eyebrow">Built to be used</p>
      <h2 id="product-title" class="section-title">Fast is the start. It also runs itself.</h2>
      <p class="section-lede">
        The same engine is a Python package: it configures itself for your data and machine, keeps itself accurate as the data changes, and
        drops into the frameworks you already use.
      </p>
    </header>

    <div class="grid">
      {#each tiles as tile, i (tile.kicker)}
        <article class="card tile" use:reveal={i * 0.08} use:spotlight>
          <span class="kicker">{tile.kicker} <em class:next={tile.since.startsWith("1.3")}>{tile.since}</em></span>
          <h3>{tile.title}</h3>
          <p>{tile.text}</p>
          <p class="figure num">{tile.figure}</p>
        </article>
      {/each}
      <article class="card tile install" use:reveal={0.24} use:spotlight>
        <div>
          <span class="kicker">Open Source (MIT) · Linux · macOS · Windows · Python 3.10–3.13</span>
          <code><span aria-hidden="true">$ </span>pip install epzero</code>
          <p class="pro-note">Need <strong>SAH-SQ4</strong>, disk-tiered <code>v7 mmap</code> + crash-safe <code>MmapOverlay</code> (embedded &amp; cluster), or GPU SAH-SQ4? <a href="#pro">Explore Epzero Pro 1.4.0 →</a></p>
        </div>
        <a class="btn btn-primary" href={router.href("download")}>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11M7 10l5 5 5-5M5 19h14" /></svg>
          Download and examples
        </a>
      </article>
    </div>
  </div>
</section>

<style>
  .grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-top: 56px;
  }
  .tile {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 26px;
    background: color-mix(in srgb, var(--surface-solid) 72%, transparent);
    transition: border-color 0.3s;
  }
  .tile:hover {
    border-color: var(--border-strong);
  }
  .kicker {
    color: var(--accent-strong);
    font: 600 12px var(--mono);
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  .kicker em {
    margin-left: 6px;
    padding: 1px 6px;
    border-radius: 999px;
    font-style: normal;
    color: var(--text-2);
    background: color-mix(in srgb, var(--text-2) 12%, transparent);
  }
  .kicker em.next {
    color: var(--accent-strong);
    background: color-mix(in srgb, var(--accent) 16%, transparent);
  }
  h3 {
    font-size: 22px;
    line-height: 1.2;
  }
  .tile p {
    margin: 0;
    color: var(--text-2);
    font-size: 14.5px;
    line-height: 1.65;
  }
  .tile .figure {
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    color: var(--text);
    font: 500 12.5px/1.5 var(--mono);
  }
  .install {
    grid-column: 1 / -1;
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 18px 28px;
  }
  .install div {
    display: grid;
    gap: 8px;
    flex: 1 1 360px;
    min-width: 0;
  }
  .install code {
    padding: 0;
    border: 0;
    background: none;
    color: var(--text);
    font: 500 clamp(20px, 2.4vw, 26px) var(--mono);
  }
  .install code span {
    margin-right: 0.4ch;
    color: var(--muted);
  }
  .pro-note {
    margin: 2px 0 0;
    color: var(--text-2);
    font-size: 13.5px;
    line-height: 1.5;
  }
  .pro-note a {
    color: var(--accent-strong);
    font-weight: 500;
  }
  .pro-note a:hover {
    text-decoration: underline;
  }
  .install .btn {
    flex: 0 0 auto;
  }
  .install .btn svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 2.2;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  @media (max-width: 1020px) {
    .grid {
      gap: 14px;
      margin-top: 36px;
    }
    .tile {
      padding: 20px;
    }
  }
  @media (max-width: 860px) {
    .grid {
      grid-template-columns: 1fr;
    }
    .install {
      flex-direction: column;
      align-items: stretch;
    }
    .install div {
      flex: none;
    }
    .install .btn {
      width: 100%;
    }
  }
</style>
