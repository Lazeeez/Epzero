<script lang="ts">
  import { onMount } from "svelte";
  import { datasets, load, type Row } from "../../lib/measurements";
  import { router } from "../../lib/router.svelte";
  import { reveal } from "../../lib/reveal";

  const studies = datasets.filter(d => d.id !== "fashion");
  let selected = $state(0);
  let k = $state(10);
  let container: HTMLElement;
  let data = $state.raw<Row[]>([]);
  let failed = $state(false);
  const dataset = $derived(studies[selected]);
  const rows = $derived(data.filter(row => row.dataset === dataset.id && row.floor === .95 && row.k === k)
    .sort((a,b) => b.qps - a.qps));
  const baseline = $derived(rows.find(row => row.name === "OSS auto"));
  const best = $derived(rows[0]);
  const url = $derived(router.href("benchmarks") + "?dataset=" + dataset.id + "&k=" + k + "&recall=0.95#pro-benchmarks");
  const format = (n: number) => Math.round(n).toLocaleString("en-US");
  onMount(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      load("server").then(values => data = values).catch(() => failed = true);
    }, {rootMargin: "500px"});
    observer.observe(container);
    return () => observer.disconnect();
  });
</script>

<section id="evidence" class="section" aria-labelledby="engineering-title" bind:this={container}>
  <div class="container">
    <div use:reveal>
      <p class="eyebrow">03 &nbsp; / &nbsp; CPU performance</p>
      <h2 id="engineering-title" class="section-title">How fast is accurate enough?</h2>
      <p class="section-lede">Recall measures the share of true neighbours a search finds. Here every ranked configuration found at least 95% on average in each of three builds. Change the data or the number of neighbours to see when the lead changes.</p>
      <div class="controls">
        <label>Dataset
          <select bind:value={selected}>
            {#each studies as study,i}<option value={i}>{study.name}</option>{/each}
          </select>
        </label>
        <label>Neighbours
          <select bind:value={k}><option value={10}>Top 10</option><option value={100}>Top 100</option></select>
        </label>
      </div>
      <p class="insight" aria-live="polite">
        {#if baseline && best}
          <strong>{best.name}</strong> had the highest median at {format(best.qps)} queries per second. OSS auto reached {format(baseline.qps)} at {(100*baseline.recall).toFixed(2)}% recall.
        {/if}
      </p>
      <a href={url} class="btn btn-ghost">Explore these results →</a>
    </div>
    <div>
      <div class="chart card">
        <header><b>{dataset.name}</b> Recall@{k} ≥ 95%</header>
        {#if failed}
          <p role="alert">Unable to load results. <a href={router.href("benchmarks")}>View the benchmark downloads</a></p>
        {:else if !rows.length}
          <p role="status">Loading measurements…</p>
        {:else}
          <table aria-label={dataset.name + " top " + k + " CPU performance"}>
            <thead><tr><th scope="col">Index</th><th scope="col">Median QPS</th><th scope="col">Recall</th></tr></thead>
            <tbody>
              {#each rows as row (row.name)}
                <tr class:oss={row.name.startsWith("OSS")} class:pro={row.name.startsWith("Pro")}>
                  <th scope="row">{row.name}</th>
                  {#if row.builds === 3}
                    <td><div class="value"><i aria-hidden="true" style:transform={"scaleX("+row.qps/best.qps+")"}></i>{format(row.qps)}</div></td>
                    <td>{(100 * row.recall).toFixed(2)}%</td>
                  {:else}
                    <td colspan="2">Qualified in {row.builds}/3 builds</td>
                  {/if}
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
        <footer>{dataset.size} · 1,000 queries · One search thread · Intel Xeon Gold 6226</footer>
      </div>
      <p class="note">OSS 1.3.0 and Pro 1.4.0. We measured these runs on Intel Xeon Gold 6226 and selected settings on the timed queries. Small differences can vary across builds. Test your own workload before choosing.</p>
    </div>
  </div>
</section>

<style>
  section { border-block: 1px solid var(--border); background: radial-gradient(ellipse at 90% 20%,var(--accent-wash),transparent 55%); }
  .container { display: grid; grid-template-columns: 1fr 1.32fr; gap: clamp(36px,6vw,80px); align-items: center; }
  .controls { display: flex; gap: 15px; margin-top: 26px; }
  label { display: grid; gap: 7px; color: var(--text-2); font: 12px var(--mono); }
  select { background: var(--surface-solid); border: 1px solid var(--border-strong); color: var(--text); font: 500 16px var(--font); padding: 10px; border-radius: 9px; min-width: 110px; cursor: pointer; }
  .insight { margin: 22px 0; color: var(--text-2); min-height: 4.8em; }
  strong { color: var(--text); }
  .chart { padding: clamp(16px,2.5vw,30px); background: var(--surface-solid); }
  header,.value { display: flex; align-items: center; gap: 14px; justify-content: space-between; }
  header,footer,.note,thead th { color: var(--text-2); font-size: 13px; }
  header { font: 12px var(--mono); }
  b { font: 600 22px var(--font); color: var(--text); }
  table { width: 100%; margin: 17px 0; font-variant-numeric: tabular-nums; font-size: 14px; border-collapse: collapse; }
  th,td { text-align: right; padding-block: 11px; border-bottom: 1px solid var(--border); }
  th { font-weight: 500; }
  th:first-child { text-align: left; }
  td:nth-child(2) { width: 51%; }
  td:last-child { color: var(--text-2); }
  .oss th,.oss .value { color: var(--accent-strong); }
  .pro th,.pro .value { color: var(--result); }
  i { height: 9px; flex: 1; background: var(--muted); border-radius: 3px; transform-origin: left; transition: transform .45s var(--ease); }
  .oss i { background: var(--accent); }
  .pro i { background: var(--result); }
  .note { margin: 16px 0 0; }
  @media(max-width: 920px) { .container { grid-template-columns: minmax(0,1fr); } .insight { min-height: 0; } }
  @media(max-width: 540px) {
    .chart { padding: 14px; }
    table,thead th { font-size: 12px; }
    .value { gap: 6px; }
    td:nth-child(2) { width: 39%; }
    td[colspan] { white-space: nowrap; }
    .controls { flex-wrap: wrap; }
  }
</style>
