<script lang="ts">
  import { PRO_VERSION } from "../../lib/releases";
  import { reveal } from "../../lib/reveal";
  import { router } from "../../lib/router.svelte";
  import PayloadCalculator from "../PayloadCalculator.svelte";

  const pillars = [
    {
      title: "Train with examples of real queries",
      text: "When people use text to find images, the query vectors can differ from the image vectors. Pass sample queries when you build so the index is tuned for both.",
    },
    {
      title: "Keep reranking vectors on disk",
      text: "Keep compact codes and graph links in RAM. Memory-map the full vectors and fetch candidates from disk for reranking. MmapOverlay records changes in a write-ahead log.",
    },
    {
      title: "Check the cost of compression",
      text: "The planner chooses a search width and checks recall. If the 4-bit codes lose too many neighbours during calibration, the planner can fall back to 8-bit codes.",
    },
    {
      title: "Use the same plan across nodes",
      text: "Run 4-bit search in the Python library or serve it through epzero-node. For larger training jobs, CUDA can accelerate training and cross-modal graph bridging.",
    },
  ];
</script>

<section class="pro section" id="pro" aria-labelledby="pro-title">
  <div class="container">
    <div use:reveal>
      <p class="eyebrow">05 &nbsp; / &nbsp; Epzero Pro {PRO_VERSION}</p>
      <h2 id="pro-title" class="section-title">When your vectors outgrow memory.</h2>
      <p class="section-lede">Start with OSS for local search, filters and persistent collections. Consider the separately licensed Pro edition if you need more compact 4-bit compression or want to keep full vectors on disk for reranking.</p>
      {#each pillars as item}
        <details>
          <summary>{item.title}</summary>
          <p>{item.text}</p>
        </details>
      {/each}
    </div>
    <div class="estimate">
      <PayloadCalculator />
      <p>These are calculated storage sizes for both editions. To understand why search speed can change, read <a href={router.href("blog")}>Vector search is a memory problem →</a></p>
      <div class="links">
        <a class="btn btn-ghost" href={router.href("benchmarks","#advisor")}>Plan a workload →</a>
        <a class="btn btn-primary" href={router.href("download","#editions")}>Compare editions</a>
        <a class="btn btn-ghost" href="mailto:licensing@epzero.dev?subject=Epzero%20Pro%20License">Request a license</a>
      </div>
    </div>
  </div>
</section>

<style>
  section { background: linear-gradient(130deg, transparent, var(--accent-wash)); border-block: 1px solid var(--border); }
  .container { display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr); gap: clamp(30px,7vw,90px); align-items: center; }
  details { border-bottom: 1px solid var(--border-strong); }
  details:first-of-type { margin-top: 24px; border-top: 1px solid var(--border-strong); }
  summary { padding: 16px 0; cursor: pointer; font-weight: 540; }
  summary:hover, summary::marker { color: var(--accent-strong); }
  details p,.estimate p { color: var(--text-2); margin: 0 0 18px; font-size: 15px; }
  .links { display: flex; flex-wrap: wrap; gap: 12px; }
  @media (max-width: 900px) { .container { grid-template-columns: minmax(0,1fr); gap: 0; } }
</style>
