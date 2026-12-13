<script lang="ts">
  import { engine } from "../../lib/engine/engine.svelte";
  import { agreement } from "../../lib/engine/trace-analysis";
  import { reveal } from "../../lib/reveal";

  // Measured on this device by the hero's live queries: HNSW and an exact scan, same query.
  const trace = $derived(engine.source === "demo" && engine.last?.query.kind === "id" ? engine.last.trace : null);
  const speedup = $derived(trace ? trace.exactMicros / Math.max(trace.micros, 1) : 0);
  const share = $derived(trace && engine.count ? trace.distanceComputations / engine.count : 0);
  let shown = $state(false);
  let busy = $state(false);
  let error = $state(false);
  async function compare() {
    busy = true;
    error = false;
    try {
      if (engine.status === "error" && engine.source === "demo") await engine.retry();
      else await engine.useDemo();
      if (engine.status === "ready" && engine.source === "demo") {
        await engine.search({kind: "id", id: engine.randomId()}, 64, 12);
      }
    } catch {
      error = true;
    } finally {
      busy = false;
    }
  }

  const time = (us: number) => (us >= 1000 ? `${(us / 1000).toFixed(1)} ms` : `${Math.round(us)} µs`);
</script>

<section class="problem section" id="problem" aria-labelledby="problem-title">
  <div class="container grid">
    <div use:reveal>
      <p class="eyebrow">02 &nbsp; / &nbsp; How it works</p>
      <h2 id="problem-title" class="section-title">Find the closest matches with fewer comparisons.</h2>
      <p class="section-lede">
        An exact scan checks every vector. Epzero’s HNSW graph connects nearby vectors in layers. The top layers make long jumps. The bottom layer searches the local neighbourhood.
      </p>
      <p class="section-lede">Compare a photo search with an exact scan on this device. Then build a smaller graph in six steps and change how widely it searches.</p>
    </div>

    <div class="race card" use:reveal={0.12} {@attach (node: HTMLElement) => {
      const observer = new IntersectionObserver(([e]) => e.isIntersecting && ((shown = true), observer.disconnect()), { threshold: 0.4 });
      observer.observe(node);
      return () => observer.disconnect();
    }}>
      <header>
        <span>{trace ? "One query on this device" : "On-device comparison"}</span>
        <span class="muted num">{engine.count ? engine.count.toLocaleString() : "29,825"} × 512-D</span>
      </header>
      {#if trace}
        <div class="row">
          <div class="label"><strong>Exact scan</strong><span class="num">{engine.count.toLocaleString()} comparisons</span></div>
          <div class="bar"><i class="exact" style:width={shown ? 100 * trace.exactMicros / Math.max(1, trace.micros, trace.exactMicros) + "%" : "0%"}></i></div>
          <span class="value num">{time(trace.exactMicros)}</span>
        </div>
        <div class="row">
          <div class="label">
            <strong class="accent">Epzero HNSW</strong><span class="num">{trace.distanceComputations.toLocaleString()} comparisons</span>
          </div>
          <div class="bar"><i class="hnsw" style:width={shown ? `${100 * trace.micros / Math.max(1, trace.micros, trace.exactMicros)}%` : "0%"}></i></div>
          <span class="value num">{time(trace.micros)}</span>
        </div>
        <dl class="facts num">
          <div><dt>Speed ratio</dt><dd>{speedup.toFixed(1)}×</dd></div>
          <div><dt>Work vs scan</dt><dd>{(share * 100).toFixed(1)}%</dd></div>
          <div><dt>Same top {trace.results.length}</dt><dd>{agreement(trace)}/{trace.results.length}</dd></div>
        </dl>
      {:else}
        <p class="waiting">
          {engine.status === "error" ? engine.error : busy ? engine.stage || "Preparing a photo search…" : "Search the same 29,825 photos twice and compare the time and the neighbours each method returns."}
        </p>
      {/if}
      {#if !engine.unsupported}
        <button class="btn btn-ghost" disabled={busy} onclick={compare}>
          {busy ? "Running…" : trace ? "Compare another query →" : engine.status === "ready" ? "Run comparison →" : "Run comparison (~20 MB) →"}
        </button>
      {/if}
      {#if error}<p role="alert">Couldn’t finish this query. Check the connection and try again.</p>{/if}
      {#if trace}
        <footer>The ratio divides exact time by graph time. Work compares the number of distances calculated. A single query can vary by device.</footer>
      {/if}
    </div>
  </div>
</section>

<style>
  .problem {
    padding-bottom: clamp(30px, 4vw, 60px);
    background: linear-gradient(180deg, transparent, color-mix(in srgb, var(--surface-2) 40%, transparent) 50%, transparent);
  }
  .grid {
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    align-items: center;
    gap: clamp(32px, 6vw, 88px);
  }
  .race {
    display: grid;
    gap: 18px;
    padding: 24px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 4px 12px;
    color: var(--text-2);
    font: 12.5px var(--mono);
  }
  .muted {
    color: var(--muted);
  }
  .row {
    display: grid;
    grid-template-columns: 150px 1fr 70px;
    align-items: center;
    gap: 14px;
  }
  .label {
    display: grid;
    font-size: 14px;
  }
  .label span {
    color: var(--muted);
    font-size: 12px;
  }
  .accent {
    color: var(--accent-strong);
  }
  .bar {
    height: 12px;
    border-radius: 99px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .bar i {
    display: block;
    height: 100%;
    border-radius: 99px;
    transition: width 1.6s var(--ease);
  }
  .bar .exact {
    background: linear-gradient(90deg, var(--muted), var(--text-2));
  }
  .bar .hnsw {
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    transition-delay: 0.3s;
  }
  .value {
    text-align: right;
    font: 600 14px var(--mono);
  }
  .facts {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    margin: 4px 0 0;
    border-top: 1px solid var(--border);
    padding-top: 16px;
  }
  .facts div {
    display: grid;
    gap: 2px;
  }
  dt {
    color: var(--muted);
    font-size: 12px;
  }
  dd {
    margin: 0;
    font: 650 28px var(--font);
    letter-spacing: -0.03em;
  }
  .waiting {
    margin: 0;
    padding: 28px 0;
    color: var(--muted);
    font: 13px var(--mono);
  }
  footer {
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.55;
  }
  @media (max-width: 960px) {
    .grid {
      grid-template-columns: 1fr;
      gap: 28px;
    }
    dd {
      font-size: 24px;
    }
  }
  @media (max-width: 560px) {
    .race {
      padding: 18px;
      gap: 16px;
    }
    .row {
      grid-template-columns: 1fr auto;
      gap: 6px 12px;
    }
    .bar {
      grid-column: 1 / -1;
      grid-row: 2;
    }
    .facts {
      gap: 10px;
    }
    dt {
      font-size: 11.5px;
    }
    dd {
      font-size: 20px;
    }
  }
</style>
