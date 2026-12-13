<script lang="ts">
  import Advisor from "../components/bench/Advisor.svelte";
  import RecallTradeoff from "../components/bench/RecallTradeoff.svelte";
  import { onMount, tick } from "svelte";

  import { datasets, load, type Row } from "../lib/measurements";

  let labOpen = $state(false);
  const params = new URLSearchParams(location.search);
  const floors = [0.90, 0.95, 0.98, 0.99];
  const metrics = {
    qps: { title: "Throughput", direction: -1, unit: "QPS" },
    p99: { title: "Tail latency", direction: 1, unit: "ms" },
    seconds: { title: "Build time", direction: 1, unit: "s" },
    recall: { title: "Achieved recall", direction: -1, unit: "%" },
  };
  type Metric = keyof typeof metrics;
  const sort = params.get("sort") ?? "";
  let metric = $state<Metric>(Object.hasOwn(metrics, sort) ? sort as Metric : "qps");
  let dataset = $state(datasets.find(d => d.id === params.get("dataset"))?.id ?? datasets[0].id);
  const current = $derived(datasets.find(d => d.id === dataset)!);
  const isFashion = $derived(dataset === "fashion");
  const base = $derived("/benchmarks/" + (isFashion ? "fashion" : "server") + "-130-140-");
  let data = $state<Row[]>([]);
  let failure = $state(false);
  let k = $state(params.get("k") === "100" ? 100 : 10);
  let floor = $state(floors.find(target => target === Number(params.get("recall"))) ?? 0.95);
  const rows = $derived(data.filter(r => r.dataset === dataset && r.k === k && r.floor === floor)
    .sort((a,b) => b.builds - a.builds || metrics[metric].direction * (a[metric] - b[metric])));
  const qualified = $derived(rows.filter(r => r.builds === 3));
  const maximum = $derived(Math.max(0, ...qualified.map(r => r[metric])));
  const fmt = (value: number) => Math.round(value).toLocaleString("en-US");
  function value(r: Row) {
    if (metric === "qps") return fmt(r.qps);
    if (metric === "recall") return (100 * r.recall).toFixed(2);
    return metric === "p99" ? r.p99.toFixed(3) : r.seconds.toFixed(2);
  }
  const permalink = $derived(location.origin + location.pathname + "?" + new URLSearchParams({
    dataset, k: String(k), recall: String(floor), sort: metric,
  }) + "#pro-benchmarks");
  let copied = $state("");
  let fallback = $state(false);
  async function copyView() {
    const link = permalink;
    try {
      await navigator.clipboard.writeText(link);
      copied = link;
    } catch {
      fallback = true;
    }
  }

  let pilot: HTMLElement;
  function compareFloor(target: number) {
    floor = target;
    pilot.scrollIntoView({block: "start"});
    pilot.querySelector<HTMLSelectElement>(".controls select")?.focus({preventScroll:true});
  }
  let lab: HTMLElement;
  let advisor: HTMLElement;
  onMount(async () => {
    try {
      data = (await Promise.all([load("server"), load("fashion")])).flat();
    } catch {
      failure = true;
    }
    // The responsive table above the lab expands after CSV verification. Keep a
    // deep link in view unless the visitor already scrolled away.
    const hash = location.hash;
    const target = hash === "#advisor" ? advisor : hash === "#lab" ? lab : null;
    if (target?.isConnected && Math.abs(target.getBoundingClientRect().top) < 200) {
      await tick();
      if (target.isConnected && location.hash === hash) target.scrollIntoView({behavior: "instant"});
    }
  });
</script>

<div class="bench">
  <header class="container">
    <p class="eyebrow">OSS 1.3.0 · Pro 1.4.0</p>
    <h1 class="gradient-text">Epzero performance measurements</h1>
    <p>Compare seven configurations at the same minimum recall, <a href="#advisor">plan your workload</a> or <a href="#lab">test your own vectors</a>.</p>
  </header>
  <section class="container block" id="pro-benchmarks" bind:this={pilot} aria-labelledby="pilot-title">
    <div class="settings">
    <div>
    <p class="eyebrow">{isFashion ? "Private system pilot · 12 December 2026" : "Server CPU results · 13 December 2026"} · Maintainer measurements</p>
    <h2 id="pilot-title">{current.name} on {isFashion ? "a private system" : "Xeon Gold 6226"}</h2>
    <p>{current.size} · 1,000 queries · {isFashion ? "Core i5-13420H under WSL2" : "Linux"}</p>
    </div>
    <div class="controls">
      <label>Dataset
        <select bind:value={dataset}>{#each datasets as d}<option value={d.id}>{d.name}</option>{/each}</select>
      </label>
      <label>Neighbours
        <select bind:value={k}>{#each [10,100] as depth}<option value={depth}>{depth}</option>{/each}</select>
      </label>
      <label>Recall floor
        <select bind:value={floor}>{#each floors as target}<option value={target}>{target.toFixed(2)}</option>{/each}</select>
      </label>
      <label>Rank by
        <select bind:value={metric}>{#each Object.entries(metrics) as [key, option]}<option value={key}>{option.title}</option>{/each}</select>
      </label>
      <button class="copy" onclick={copyView}>{copied === permalink ? "Link copied ✓" : "Copy link ↗"}</button>
    </div>
    {#if fallback}<input aria-label="Comparison link" readonly value={permalink} onfocus={e => e.currentTarget.select()} />{/if}
    </div>
    {#if failure}
      <p role="alert">The benchmark table could not be verified. Use the CSV downloads below.</p>
    {:else if !rows.length}
      <p role="status">Loading measurements…</p>
    {:else}
      <p class="summary" aria-live="polite">{current.name} · Recall@{k} ≥ {floor.toFixed(2)} · {qualified.length} of 7 qualified in all three builds · {metrics[metric].title}, {metrics[metric].direction === 1 ? "lowest" : "highest"} first</p>
      <div class="scroll">
        <table aria-label={current.name + " results ranked by " + metrics[metric].title}>
          <thead><tr>
            <th scope="col">Configuration</th>
            <th scope="col" aria-sort={metrics[metric].direction === 1 ? "ascending" : "descending"}>{metric === "qps" ? "Median QPS" : metrics[metric].title + " (" + metrics[metric].unit + ")"}</th>
            {#if metric !== "qps"}<th scope="col">QPS</th>{/if}
            <th scope="col">QPS range</th>
            {#if metric !== "recall"}<th scope="col">Recall</th>{/if}
            {#if metric !== "p99"}<th scope="col">p99 (ms)</th>{/if}
            {#if metric !== "seconds"}<th scope="col">Build (s)</th>{/if}
          </tr></thead>
          <tbody>
            {#each rows as row (row.name)}
              <tr class:pro={row.name.startsWith("Pro")} class:oss={row.name.startsWith("OSS")}>
                <th scope="row">{row.name}</th>
                {#if row.builds === 3}
                  <td class="rate">
                    <div><span class="track"><i style:width={100 * row[metric] / maximum + "%"}></i></span>{value(row)}<span class="unit">&nbsp;{metrics[metric].unit}</span></div>
                  </td>
                  {#if metric !== "qps"}<td data-label="QPS">{fmt(row.qps)}</td>{/if}
                  <td data-label="QPS range">{fmt(Math.min(...row.range))}–{fmt(Math.max(...row.range))}</td>
                  {#if metric !== "recall"}<td data-label="Recall">{row.recall.toFixed(4)}</td>{/if}
                  {#if metric !== "p99"}<td data-label="p99 (ms)">{row.p99.toFixed(3)}</td>{/if}
                  {#if metric !== "seconds"}<td data-label="Build (s)">{row.seconds.toFixed(2)}</td>{/if}
                {:else}
                  <td class="miss" colspan="5">Qualified in {row.builds} of 3 builds</td>
                {/if}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      {#if !qualified.length}
        <p>No configuration reached this recall in all three builds. Try a lower floor or a different search depth.</p>
      {/if}
    {/if}
    <p class="note">Recall@{k} measures how many of the exact top {k} neighbours a search finds on average. QPS is queries per second on one thread. The p99 latency is the time within which 99% of individual searches finished.</p>
    {#if rows.length}<RecallTradeoff {data} {dataset} {k} {floor} onSelect={compareFloor} />{/if}
    <h3>How we measured</h3>
    <p>We chose the highest-throughput setting that reached the floor in each build. Changing the ranking reorders those same settings. This is a maintainer study. QPS shows batch throughput on one search thread. The range spans three builds. We measured p99 separately using individual queries. Construction used {isFashion ? 4 : 24} threads and each setting used {isFashion ? 3 : 5} timed batches.</p>
    {#if isFashion}
      <p>At k = 100 and a 0.95 floor the other libraries reached about 0.99 recall and the Epzero configurations about 0.95.</p>
    {:else}
      <p>Epzero could also use a calibrated search width. The methods page shows how a shared grid changes the results. A missing score means at least one build missed the floor. The downloads cover all three server datasets.</p>
    {/if}
    <p>Compare achieved recall, especially when speeds are close. We selected the settings on the same queries used for timing. Validate your choice on separate application traffic.</p>
    <p><a href="/blog">Read the engineering notes on memory and recall →</a></p>
    <p><a href={base + "summary.csv"} download>All recall floors (CSV)</a> · <a href={base + "sweeps.csv"} download>All timed samples (CSV)</a> · <a href={"https://github.com/Lazeeez/Epzero/blob/main/docs/" + (isFashion ? "fashion-cpu-20261212" : "server-cpu-20261213") + ".md"}>Method and hashes</a></p>
  </section>
  <section class="container block" id="advisor" bind:this={advisor} aria-labelledby="advisor-title">
    <p class="eyebrow">Workload advisor</p>
    <h2 id="advisor-title">What should you test first?</h2>
    <p>Estimate the space your vectors need. Then check which Epzero settings met your targets in a published CPU test. The reference runs used their own data and hardware.</p>
    <Advisor {data} {failure} bind:dataset bind:k bind:floor />
  </section>
  <section class="container block" id="lab" bind:this={lab} aria-labelledby="lab-title">
    <p class="eyebrow">Run it yourself</p>
    <h2 id="lab-title">Benchmark Epzero on your device.</h2>
    <p>This separate WebAssembly test generates a dataset or reads your own embeddings locally. It computes exact neighbours, builds a graph and sweeps search effort. Browser timings depend on your device.</p>
    {#if labOpen}
      {#await import("../components/bench/Lab.svelte")}
        <p role="status">Loading the benchmark lab…</p>
      {:then { default: Lab }}
        <Lab />
      {:catch}
        <p role="alert">The benchmark lab couldn't load. Check your connection and reload.</p>
      {/await}
    {:else}
      <button class="btn btn-primary" onclick={() => labOpen = true}>Open benchmark lab →</button>
    {/if}
  </section>
</div>

<style>
  .bench .block { content-visibility: visible; }
  .bench { padding: calc(var(--nav-h) + clamp(42px,5vw,76px)) 0 5rem; }
  header, .block { scroll-margin-top: 6rem; }
  h1 { font-size: clamp(2.25rem,5.2vw,4.65rem); line-height: 1.06; letter-spacing: -.045em; max-width: 16ch; }
  h2 { font-size: clamp(1.7rem,3vw,2.55rem); letter-spacing: -.035em; line-height: 1.14; }
  h3 { margin-top: 2.4rem; }
  .eyebrow { font-size: 11.5px; line-height: 1.5; margin-bottom: .7rem; }
  .block { margin-top: 3rem; padding-top: 2rem; border-top: 1px solid var(--border-strong); }
  p:not(.eyebrow) { max-width: 80ch; line-height: 1.65; color: var(--text-2); margin: 1rem 0; }
  .bench header p:not(.eyebrow) { font-size: 1.16rem; max-width: 70ch; }
  .bench .settings p:not(.eyebrow), .bench .summary { font-size: .9rem; max-width: none; }
  a { color: var(--accent-strong); text-decoration: underline; text-underline-offset: .2em; }
  .controls { display: flex; flex-wrap: wrap; gap: 1rem; }
  label { display: grid; gap: .55rem; color: var(--text-2); font: 500 11px var(--mono); text-transform: uppercase; letter-spacing: .07em; }
  select { background: var(--surface-solid); color: var(--text); padding: .65rem; font: 500 .94rem var(--font); border: 1px solid var(--border-strong); border-radius: .5rem; cursor: pointer; }
  .copy { align-self: flex-end; font: inherit; color: var(--accent-strong); border: 1px solid var(--border-strong); border-radius: 8px; background: var(--surface); padding: .65rem 1rem; cursor: pointer; margin-left: auto; }
  .copy:hover { background: var(--surface-2); }
  input { width: 100%; padding: .55rem; color: var(--text); background: var(--surface-solid); }
  .scroll { border-radius: var(--radius); border: 1px solid var(--border); background: var(--surface-solid); overflow: hidden; }
  .unit { display: none; }
  .bench .note { font-size: .9rem; max-width: 95ch; }
  @media(min-width: 851px) {
    .bench tr > :first-child { padding-left: 1rem; }
    .bench tr > :last-child { padding-right: 1rem; }
  }
  tr:last-child :is(td,th) { border-bottom: 0; }
  thead { background: var(--surface-2); }
  tbody tr:hover { background: var(--surface); }
  .miss { color: var(--muted); }
  table { width: 100%; font-variant-numeric: tabular-nums; border-collapse: collapse; white-space: nowrap; }
  th, td { text-align: right; padding: .92rem .7rem; border-bottom: 1px solid var(--border-strong); }
  th:first-child { text-align: left; padding-left: 0; }
  thead th { color: var(--text-2); font: 500 11px var(--mono); text-transform: uppercase; letter-spacing: .07em; border-top: 1px solid var(--border-strong); }
  tbody th { font-weight: 540; }
  tbody tr { --bar-color: var(--muted); }
  tbody tr.oss { --bar-color: var(--accent); }
  tbody tr.pro { --bar-color: var(--result); }
  .rate { width: 38%; font-weight: 600; }
  .rate div { display: flex; align-items: center; justify-content: end; }
  .track { height: 7px; flex: 1; margin-right: 16px; min-width: 94px; background: var(--grid); }
  .track i { display: block; background: var(--bar-color); height: 100%; border-radius: 4px; transition: width .3s var(--ease); }
  @media(max-width: 850px) {

    select { padding: .55rem .3rem; }
    .controls { gap: .6rem; }
    .controls label { flex: 1 1 auto; font-size: 10px; }
    th, td { font-size: 14px; padding: .8rem .5rem; }
    .track { min-width: 65px; }
    .bench { padding-top: calc(var(--nav-h) + 26px); }

    .bench header p:not(.eyebrow) { font-size: 1rem; line-height: 1.5; margin: .85rem 0; }
    .block { margin-top: 1.6rem; padding-top: 1.35rem; }
    .bench .settings p:not(.eyebrow), .bench .summary { margin-block: .75rem; font-size: .82rem; }
    .eyebrow { font-size: 10px; }
    .controls { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: .9rem; }
    .controls select { width: 100%; min-width: 0; }
    .copy { grid-column: 1/-1; margin: 0; }
    table,tbody { display: block; }
    thead { position: absolute; clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden; }
    tbody tr { display: grid; grid-template-columns: repeat(4,1fr); padding: 16px; gap: 12px 6px; }
    tbody tr + tr { border-top: 1px solid var(--border-strong); }
    .bench tbody tr > :is(th,td) { border: 0; padding: 0; text-align: left; font-size: 13px; }
    .bench tbody tr > th { font-size: 16px; }
    tbody th,.miss,.rate { grid-column: 1/-1; width: 100%; }
    .unit { display: inline; }
    td[data-label]::before { content: attr(data-label); display: block; font: 11px var(--mono); color: var(--muted); margin-bottom: 5px; }
  }
  @media(max-width: 470px) { tbody tr { grid-template-columns: repeat(2,1fr); } }
</style>
