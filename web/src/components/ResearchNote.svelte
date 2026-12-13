<script lang="ts">
  import { onMount } from "svelte";
  import { datasets, load, type Row } from "../lib/measurements";
  import { router } from "../lib/router.svelte";

  let section: HTMLElement;
  let data = $state.raw<Row[]>([]);
  let failed = $state(false);
  let dataset = $state(datasets[0].id);
  let k = $state(10);
  const rows = $derived(data.filter(r => r.dataset === dataset && r.k === k && r.floor === .95 && r.builds === 3)
    .sort((a,b) => b.qps - a.qps));
  const max = $derived(Math.max(1, ...rows.flatMap(r => r.range)));
  const fmt = (x: number) => Math.round(x).toLocaleString("en-US");
  const comparison = $derived(router.href("benchmarks") + "?dataset=" + dataset + "&k=" + k + "&recall=0.95#pro-benchmarks");
  onMount(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      load("pace").then(r => data = r).catch(() => failed = true);
    }, {rootMargin: "500px"});
    observer.observe(section);
    return () => observer.disconnect();
  });
</script>

<section id="build-variation" bind:this={section} aria-labelledby="variation-title">
  <p class="eyebrow">Research note · 13 December 2026</p>
  <h2 id="variation-title">How much does a rebuild change the result?</h2>
  <p>On COCO at top 10, Pro auto and OSS auto differed by about 14 queries per second in median throughput. The three OSS builds ranged from 1,055 to 1,543 queries per second. A single run would hide that variation.</p>
  <div class="card plot">
    <div class="fields">
      <label>Server dataset
        <select bind:value={dataset}>
          {#each datasets.filter(d => d.id !== "fashion") as d}<option value={d.id}>{d.name}</option>{/each}
        </select>
      </label>
      <label>Search depth
        <select bind:value={k}><option value={10}>Top 10</option><option value={100}>Top 100</option></select>
      </label>
    </div>
    <p class="key">Each line spans the slowest to fastest build. The dot marks the median. All values are queries per second.</p>
    {#if failed}
      <p role="alert">The data could not load. Use the CSV files below to inspect the measurements.</p>
    {:else if !data.length}
      <p role="status">Loading measurements…</p>
    {:else}
      <ul aria-label="Build variation">
        {#each rows as row (row.name)}
          {@const low = Math.min(...row.range)}
          {@const high = Math.max(...row.range)}
          <li>
            <b>{row.name}</b>
            <span class="rail" aria-hidden="true">
              <i style:left={100 * low/max + "%"} style:width={100 * (high-low)/max + "%"}></i>
              <em style:left={100 * row.qps/max + "%"}></em>
            </span>
            <span class="median">{fmt(row.qps)}</span>
            <span class="range">{fmt(low)}–{fmt(high)}</span>
          </li>
        {/each}
      </ul>
      <p class="key" aria-live="polite">{rows.length} of seven configurations reached at least 95% recall in all three builds. The horizontal scale runs from zero to {fmt(max)} QPS.</p>
    {/if}
    <a href={comparison}>Compare achieved recall and latency →</a>
  </div>
  <p>Each range describes just three builds. It cannot establish a statistically significant lead. Differences in achieved recall, graph construction and machine load can all affect throughput. Use held-out queries and repeat the runs on your target hardware before making a deployment decision.</p>
</section>

<section id="reproduce" aria-labelledby="reproduce-title">
  <p class="eyebrow">Reproduction guide</p>
  <h2 id="reproduce-title">Check the numbers yourself.</h2>
  <p>We ran the CPU comparison on Georgia Tech PACE with one search thread on Intel Xeon Gold 6226 processors. In each build we selected the highest-throughput setting that cleared the recall floor on the timed queries.</p>
  <ol>
    <li>Download the <a href="/benchmarks/pace-130-140-sweeps.csv" download>raw CPU sweeps</a>. For one dataset, depth and configuration, group settings by rebuild.</li>
    <li>Discard settings below the recall floor. For each remaining setting, take the median of its five timed batch rates. Keep the best median for each build.</li>
    <li>If all three builds qualify, take the median of those three rates and compare it with the <a href="/benchmarks/pace-130-140-summary.csv" download>published summaries</a>.</li>
  </ol>
  <p>From the OSS checkout, run the aggregation check with Python 3.11 or later.</p>
  <pre><code>python scripts/pace/tests/test_release_server.py</code></pre>
  <p>The check verifies aggregation from recorded recall and timings. The run did not save raw neighbour IDs. Repeating the full comparison requires the datasets, compatible hardware and a Pro license.</p>
  <a href="https://github.com/Lazeeez/Epzero/blob/main/docs/pace-cpu-20261213.md">Read the protocol and input hashes ↗</a>
</section>

<style>
  section { margin-top: 54px; padding-top: 42px; border-top: 1px solid var(--border-strong); }
  h2 { font-size: clamp(27px,4vw,36px); line-height: 1.13; text-wrap: balance; }
  p:not(.eyebrow),ol { font-size: 17px; line-height: 1.7; color: var(--text-2); }
  .plot { margin-block: 24px; padding: clamp(14px,3vw,26px); background: var(--surface-solid); }
  .fields { display: flex; gap: 16px; flex-wrap: wrap; }
  label { display: grid; gap: 6px; font-size: 14px; }
  select { font: inherit; color: var(--text); font-size: 16px; border: 1px solid var(--border-strong); background: var(--surface-2); padding: 9px; border-radius: 8px; cursor: pointer; }
  .plot p.key { font-size: 14px; }
  ul { list-style: none; padding: 0; }
  ul li { display: grid; grid-template-columns: 112px 1fr 65px 110px; align-items: center; gap: 12px; padding-block: 12px; border-bottom: 1px solid var(--border); font-size: 14px; font-variant-numeric: tabular-nums; }
  b { font-weight: 550; }
  .median,.range { text-align: right; }
  .range { color: var(--text-2); }
  .rail { height: 4px; background: var(--surface-3); position: relative; }
  i,em { position: absolute; background: var(--accent); height: 100%; transition: left .35s, width .35s; }
  em { background: var(--result); width: 10px; height: 10px; border-radius: 50%; top: -3px; margin-left: -5px; }
  a { color: var(--accent-strong); text-decoration: underline; text-underline-offset: 3px; }
  ol { padding-left: 22px; }
  ol li { margin-block: 10px; }
  pre { padding: 16px; background: var(--surface-solid); border-radius: 10px; font-size: 14px; white-space: pre-wrap; overflow-wrap: anywhere; }
  code { padding: 0; border: 0; background: none; }
  @media(max-width: 640px) {
    ul li { grid-template-columns: 1fr auto; gap: 4px 10px; font-size: 13px; }
    .median { grid-column: 2; grid-row: 1; }
    .range { font-size: 12px; }
    p:not(.eyebrow),ol { font-size: 16px; }
  }
</style>
