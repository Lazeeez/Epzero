<script lang="ts">
  import PayloadCalculator from "../PayloadCalculator.svelte";
  import { datasets, type Row } from "../../lib/measurements";

  let { data, failure, dataset = $bindable(), k = $bindable(), floor = $bindable() }: {
    data: Row[]; failure: boolean; dataset: string; k: number; floor: number;
  } = $props();
  let limit = $state<number | undefined>(2);
  const study = $derived(datasets.find(d => d.id === dataset)!);
  const valid = $derived(limit !== undefined && limit > 0 && Number.isFinite(limit));
  const candidates = $derived(data.filter(r => r.dataset === dataset && r.k === k && r.floor === floor &&
    (r.name.startsWith("OSS ") || r.name.startsWith("Pro "))));
  const matches = $derived(candidates.filter(row => row.builds === 3 && row.p99 <= (limit ?? 0))
    .sort((a,b) => b.qps - a.qps));
</script>

<div class="columns">
  <div><PayloadCalculator planning /></div>
  <div class="reference card">
    <h3>Check a measured workload</h3>
    <div class="fields">
      <label>Reference data
        <select bind:value={dataset}>{#each datasets as d}<option value={d.id}>{d.name}</option>{/each}</select>
      </label>
      <label>Results per query
        <select bind:value={k}>{#each [10,100] as n}<option value={n}>{n}</option>{/each}</select>
      </label>
      <label>Minimum recall
        <select bind:value={floor}>{#each [.90,.95,.98,.99] as n}<option value={n}>{Math.round(n*100)}%</option>{/each}</select>
      </label>
      <label>p99 budget (ms)<input type="number" step="any" min="0" bind:value={limit} /></label>
    </div>
    <p>{study.size} · {dataset === "fashion" ? "Private system · Core i5-13420H" : "Xeon Gold 6226"}</p>
    <div class="answer" aria-live="polite">
      {#if failure}
        Measurements unavailable. Check the linked CSV files.
      {:else if !data.length}
        Loading CPU measurements…
      {:else if !valid}
        Enter a positive p99 latency budget.
      {:else if matches.length}
        <strong>{matches[0].name}</strong> had the highest median throughput among the Epzero configurations that met these targets on {study.name}.
        <dl>
          <div><dt>Median QPS</dt><dd>{Math.round(matches[0].qps).toLocaleString("en-US")}</dd></div>
          <div><dt>Recall</dt><dd>{(matches[0].recall*100).toFixed(2)}%</dd></div>
          <div><dt>p99</dt><dd>{matches[0].p99.toFixed(3)} ms</dd></div>
        </dl>
      {:else}
        No reported Epzero setting met both targets on {study.name}. Try another budget or test a wider range of settings on your data.
      {/if}
    </div>
    <p>Recall must qualify in all three builds. The latency check uses the median of the three p99 values. This comparison shares the table’s filters and does not predict RAM use or response times on your machine.</p>
    <a href="#pro-benchmarks">Compare all configurations ↑</a>
  </div>
</div>

<style>
  .columns { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 24px; }
  .reference { margin: 30px 0; padding: clamp(16px,4vw,28px); font-size: 15px; }
  h3 { font-size: 19px; }
  .fields { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 16px; margin: 24px 0; }
  label,p { font-size: 14px; color: var(--text-2); }
  select,input { display: block; width: 100%; padding: 10px; background: var(--surface-solid); border-radius: 8px; color: var(--text); border: 1px solid var(--border-strong); font-size: 16px; margin-top: 5px; }
  select { cursor: pointer; }
  .answer { background: var(--accent-wash); padding: 16px; border-radius: 10px; }
  strong,a { color: var(--accent-strong); }
  dl { display: flex; gap: 10px; flex-wrap: wrap; justify-content: space-between; margin: 16px 0 0; }
  dt { font-size: 13px; }
  dd { margin: 0; font: 600 16px var(--mono); }
  @media(max-width: 940px) { .columns { grid-template-columns: minmax(0,1fr); gap: 0; } .reference { margin-top: 0; } }
  @media(max-width: 460px) { .fields { grid-template-columns: minmax(0,1fr); } }
</style>
