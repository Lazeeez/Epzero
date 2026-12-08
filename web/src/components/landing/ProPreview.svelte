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
      title: "Everything in 1.2.1, plus Pro cluster nodes",
      text: "Includes all Epzero Open Source 1.2.1 capabilities (auto_maintain, GPU SQ8 + on-GPU rerank, MultiGpuHnswIndex, Sparse/ColBERT/Binary, TLS/quorum cluster) plus epzero-node --quantization sah4, --mmap-overlay, and online RetrainSah / BridgeQueries RPCs—drop-in compatible with the epzero Python API.",
    },
  ];

  // Local micro-evaluation on a SYNTHETIC 8,000-vector benchmark (Epzero-Pro bench/sah4_micro_eval.py,
  // make_ood_benchmark), Intel Core i5-13420H (AVX2/AVX-VNNI), 512-d -> 128-d 4-bit. Real-data server
  // results (Xeon Gold 6226, 11 datasets) are on the benchmarks page.
  const oodRows = [
    { m: "50", ratio: "0.10×D", sah4: 99.45, leanvec: 90.25, pca: 88.55 },
    { m: "100", ratio: "0.20×D", sah4: 99.45, leanvec: 97.20, pca: 88.55 },
    { m: "250", ratio: "0.49×D", sah4: 99.60, leanvec: 97.80, pca: 88.55 },
    { m: "500", ratio: "0.98×D", sah4: 99.85, leanvec: 97.40, pca: 88.55 },
    { m: "1,000", ratio: "1.95×D", sah4: 99.85, leanvec: 95.05, pca: 88.55 },
    { m: "5,000", ratio: "9.77×D", sah4: 99.95, leanvec: 88.70, pca: 88.55 },
  ];

  const highlights = [
    {
      label: "50× heavy-tail outlier spike",
      value: "100.0%",
      detail: "Recall@10 vs. 97.1% global SQ4",
    },
    {
      label: "Unnormalized Cosine (k = 100)",
      value: "99.35%",
      detail: "99.20% Recall@10 post-compaction",
    },
    {
      label: "Compact 4-bit code (d = 256)",
      value: "140 B",
      detail: "98.45% R@10 (rerank 20) · 99.90% (rerank 96)",
    },
    {
      label: "FP16 rerank latency (ef = 80)",
      value: "29.5 µs",
      detail: "p50 · 45.2 µs p99 (101 / 143 µs at ef = 320)",
    },
  ];
</script>

<section class="pro section" id="pro" aria-labelledby="pro-title">
  <div class="container">
    <header use:reveal>
      <p class="eyebrow"><span class="status-dot" aria-hidden="true"></span> Epzero Pro 1.3 · Commercial Early Access</p>
      <h2 id="pro-title" class="section-title">SAH-SQ4, disk-tiered mmap &amp; GPU acceleration.</h2>
      <p class="section-lede">
        Epzero Open Source (<code>pip install epzero</code>, MIT) remains free and self-contained. Alongside it,
        <strong>Epzero Pro 1.3</strong> adds our proprietary <strong>SAH-SQ4</strong> (Signal-Aligned Hadamard 4-bit) engine,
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

    <div class="bench-grid">
      <article class="card panel" use:reveal use:spotlight>
        <div class="panel-head">
          <div>
            <span class="badge">Synthetic micro-benchmark · AVX2 / AVX-VNNI</span>
            <h3>OOD Recall@10 across learning query budgets</h3>
            <p class="sub">
              A synthetic 8,000-vector set: 512-d vectors compressed to 128-d 4-bit codes under a simulated modality shift, varying
              disjoint learning queries <code>m</code> (Intel Core i5-13420H, single thread). Real-data results are on the benchmarks page.
            </p>
          </div>
        </div>
        <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
        <div class="table-wrap" tabindex="0" role="region" aria-label="SAH-SQ4 preliminary OOD recall benchmarks">
          <table>
            <thead>
              <tr>
                <th>Queries (m)</th>
                <th>SAH-SQ4</th>
                <th>Query-only OOD</th>
                <th>Corpus PCA-LVQ4</th>
              </tr>
            </thead>
            <tbody>
              {#each oodRows as row (row.m)}
                <tr>
                  <td class="num"><b>{row.m}</b> <span class="muted">({row.ratio})</span></td>
                  <td class="num win">{row.sah4.toFixed(2)}%</td>
                  <td class="num">{row.leanvec.toFixed(2)}%</td>
                  <td class="num muted">{row.pca.toFixed(2)}%</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </article>

      <article class="card panel" use:reveal={0.1} use:spotlight>
        <div class="panel-head">
          <div>
            <span class="badge">Synthetic stress &amp; latency checks</span>
            <h3>Adversarial edge cases &amp; FP16 latency</h3>
            <p class="sub">
              Synthetic stress cases on a <code>epzero-pro 1.1.0</code> development build (laptop, single thread). These check robustness,
              not speed against other libraries.
            </p>
          </div>
        </div>
        <dl class="metrics">
          {#each highlights as h (h.label)}
            <div class="metric">
              <dt>{h.label}</dt>
              <dd class="val num">{h.value}</dd>
              <dd class="detail">{h.detail}</dd>
            </div>
          {/each}
        </dl>
      </article>
    </div>

    <div class="card roadmap" use:reveal={0.12} use:spotlight>
      <div class="roadmap-copy">
        <span class="badge live">Pro 1.3.0 built · Server reruns next</span>
        <h3>Faster on 6 of 11 real datasets on the first server pass</h3>
        <p>
          On an <strong>Intel Xeon Gold 6226</strong> (0.3M–1.5M vectors, recall 0.95, 10 neighbours), the initial SAH-SQ4 build beat
          Epzero 1.0 by 1.06–1.20× on text embeddings and 1.61–1.89× on two text-to-image sets, and was slower on DBpedia, GIST,
          ImageNet-CLIP, GloVe and ImageNet-ALIGN. <strong>Epzero Pro 1.3.0</strong> now ships C++ automatic 8-bit fallback,
          crash-safe <code>v7 mmap</code> + <code>MmapOverlay</code> (embedded and <code>epzero-node --mmap-overlay</code>), and CUDA GPU offload;
          frozen PACE reruns on <strong>Xeon Gold</strong>, <strong>AMD EPYC 7513</strong>, <strong>Intel Xeon 6</strong>, and CUDA GPUs are next.
        </p>
      </div>
      <div class="roadmap-actions">
        <a class="btn btn-primary" href="mailto:licensing@epzero.dev?subject=Epzero%20Pro%20Early%20Access">
          Request early access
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
  .sub,
  .roadmap-copy p {
    margin: 0;
    color: var(--text-2);
    font-size: 14.5px;
    line-height: 1.62;
  }
  .bench-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.08fr) minmax(0, 1fr);
    gap: 16px;
    margin-top: 16px;
  }
  .panel {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding: 24px;
    min-width: 0;
    background: color-mix(in srgb, var(--surface-solid) 80%, transparent);
  }
  .panel-head h3 {
    margin: 10px 0 6px;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid color-mix(in srgb, var(--accent) 32%, var(--border));
    background: color-mix(in srgb, var(--accent) 12%, transparent);
    color: var(--accent-strong);
    font: 600 11.5px var(--mono);
    letter-spacing: 0.03em;
  }
  .badge.live {
    border-color: color-mix(in srgb, var(--accent-2) 45%, var(--border));
    background: color-mix(in srgb, var(--accent-2) 14%, transparent);
    color: var(--text);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
  }
  th,
  td {
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    white-space: nowrap;
  }
  th {
    color: var(--muted);
    font: 500 12px var(--mono);
  }
  th:first-child,
  td:first-child {
    text-align: left;
  }
  tbody tr:last-child td {
    border-bottom: 0;
  }
  td.win {
    color: var(--good);
    font-weight: 700;
  }
  .muted {
    color: var(--muted);
  }
  .metrics {
    flex: 1;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    align-content: stretch;
    gap: 12px;
    margin: 0;
  }
  .metric {
    display: grid;
    grid-template-rows: auto auto 1fr;
    gap: 6px;
    padding: 16px;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
  }
  dt {
    color: var(--text-2);
    font-size: 12.5px;
    line-height: 1.35;
  }
  dd {
    margin: 0;
  }
  dd.val {
    font: 700 clamp(22px, 2.5vw, 28px)/1.15 var(--font);
    letter-spacing: -0.03em;
    color: var(--accent-strong);
  }
  dd.detail {
    color: var(--muted);
    font: 12px/1.45 var(--mono);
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
  .roadmap-copy strong {
    color: var(--text);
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
  @media (max-width: 960px) {
    .bench-grid {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 720px) {
    .pillars {
      grid-template-columns: 1fr;
      margin-top: 32px;
    }
    .pillar,
    .panel,
    .roadmap {
      padding: 20px;
    }
  }
  @media (max-width: 520px) {
    .metrics {
      grid-template-columns: 1fr;
    }
    .roadmap-actions {
      flex-direction: column;
      width: 100%;
    }
    .roadmap-actions .btn {
      width: 100%;
    }
  }
</style>
