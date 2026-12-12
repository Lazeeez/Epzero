<script lang="ts">
  import { reveal } from "../../lib/reveal";
  import { router } from "../../lib/router.svelte";
  import { spotlight } from "../../lib/spotlight";

  const pillars = [
    {
      tag: "Cross-modal & GPU",
      title: "Aligned to both corpus and queries",
      text: "Corpus-only PCA degrades when queries follow a different distribution (such as text searching image embeddings). SAH-SQ4 aligns its 4-bit subspace jointly to corpus and query signal geometry with automatic small-sample shrinkage—now with native CUDA cuBLAS offload for Gram training and cross-modal graph bridging.",
    },
    {
      tag: "Disk-tiered mmap + overlay",
      title: "Out-of-core v7 mmap & crash-safe MmapOverlay",
      text: "Keep compact 4-bit codes and the HNSW graph in RAM while streaming page-aligned rerank vectors from NVMe via batched async OS prefetch (MADV_WILLNEED / PrefetchVirtualMemory). MmapOverlay layers live RAM inserts, updates and deletes over immutable v7 files with crash-safe overlay.wal recovery, atomic flush_to_v7, and direct epzero-node --mmap-overlay serving.",
    },
    {
      tag: "Zero-trial C++ planner",
      title: "Cost-model width & auto 4-bit/8-bit fallback",
      text: "An ef-inflation distance-cost model selects the traversal subspace width analytically, while native C++ measure_quantization automatically falls back to 8-bit codes whenever 4-bit compression cannot hold target recall—all behind epzero.build(..., quantization='sah4').",
    },
    {
      tag: "Drop-in & cluster-ready",
      title: "Everything in 1.3.0, plus Pro cluster nodes",
      text: "Includes all Epzero Open Source 1.3.0 capabilities (auto_maintain, GPU SQ8 + on-GPU rerank, MultiGpuHnswIndex, Sparse/ColBERT/Binary, TLS/quorum cluster) plus epzero-node --quantization sah4, --mmap-overlay, and online RetrainSah / BridgeQueries RPCs—drop-in compatible with the epzero Python API.",
    },
  ];

</script>

<section class="pro section" id="pro" aria-labelledby="pro-title">
  <div class="container">
    <header use:reveal>
      <p class="eyebrow"><span class="status-dot" aria-hidden="true"></span> Epzero Pro 1.4.0 · Stable CPU library</p>
      <h2 id="pro-title" class="section-title">SAH-SQ4, disk-tiered mmap &amp; GPU acceleration.</h2>
      <p class="section-lede">
        Epzero Open Source (<code>pip install epzero</code>, MIT) remains free and self-contained. Alongside it,
        <strong>Epzero Pro 1.4</strong> adds our proprietary <strong>SAH-SQ4</strong> (Signal-Aligned Hadamard 4-bit) engine,
        disk-tiered <code>v7 mmap</code> with async prefetch and writable <code>MmapOverlay</code>, GPU-accelerated SAH-SQ4 training
        and bridging, and C++ automatic 4-bit/8-bit fallback for high-dimensional and cross-modal workloads.
      </p>
    </header>

    <div class="pillars">
      {#each pillars as item, i (item.title)}
        <article class="card pillar" use:reveal={i * 0.06} use:spotlight>
          <span class="kicker">{item.tag}</span>
          <h3>{item.title}</h3>
          <p>{item.text}</p>
        </article>
      {/each}
    </div>

    <div class="card roadmap" use:reveal={0.12} use:spotlight>
      <div class="roadmap-copy">
        <h3>Choosing a CPU search configuration</h3>
        <p>Start with auto. Compare the explicit SAH4-half setting at the depth and recall your application needs. The current pilot covers one CPU and one Euclidean dataset.</p>
      </div>
      <div class="roadmap-actions">
        <a class="btn btn-primary" href="mailto:licensing@epzero.dev?subject=Epzero%20Pro%20License">
          Request a license
        </a>
        <a class="btn btn-ghost" href={router.href("download", "#editions")}>Compare editions</a>
        <a class="btn btn-ghost" href={router.href("benchmarks", "#pro-benchmarks")}>Full benchmark status</a>
      </div>
    </div>
  </div>
</section>

<style>
  .pro {
    background: linear-gradient(
      180deg,
      transparent,
      color-mix(in srgb, var(--accent-2) 6%, var(--surface-2) 35%) 50%,
      transparent
    );
  }
  .status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent-2);
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--accent-2) 60%, transparent);
    animation: pro-ping 2.2s infinite;
  }
  @keyframes pro-ping {
    70% {
      box-shadow: 0 0 0 8px transparent;
    }
    100% {
      box-shadow: 0 0 0 0 transparent;
    }
  }
  .pillars {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-top: 48px;
  }
  .pillar {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 24px;
    background: color-mix(in srgb, var(--surface-solid) 76%, transparent);
    transition: border-color 0.25s;
  }
  .pillar:hover {
    border-color: color-mix(in srgb, var(--accent-2) 42%, var(--border));
  }
  .kicker {
    color: var(--accent-strong);
    font: 600 12px var(--mono);
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  h3 {
    font-size: 20px;
    line-height: 1.24;
    letter-spacing: -0.02em;
  }
  .pillar p,
  .roadmap-copy p {
    margin: 0;
    color: var(--text-2);
    font-size: 14.5px;
    line-height: 1.62;
  }
  .roadmap {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 24px;
    margin-top: 16px;
    padding: 26px;
    border-color: color-mix(in srgb, var(--accent-2) 38%, var(--border));
    background: color-mix(in srgb, var(--surface-solid) 82%, transparent);
  }
  .roadmap-copy {
    display: grid;
    gap: 10px;
    justify-items: start;
  }
  .roadmap-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    justify-content: flex-end;
    align-items: center;
  }

  @media (max-width: 1080px) {
    .roadmap {
      grid-template-columns: 1fr;
    }
    .roadmap-actions {
      justify-content: flex-start;
    }
  }
  @media (max-width: 720px) {
    .pillars {
      grid-template-columns: 1fr;
      margin-top: 32px;
    }
    .pillar,
    .roadmap {
      padding: 20px;
    }
  }
  @media (max-width: 520px) {
    .roadmap-actions {
      flex-direction: column;
      width: 100%;
    }
    .roadmap-actions .btn {
      width: 100%;
    }
  }
</style>
