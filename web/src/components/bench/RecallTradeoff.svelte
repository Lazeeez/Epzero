<script lang="ts">
  import type { Row } from "../../lib/measurements";
  let { data, dataset, k, floor, onSelect }: {
    data: Row[]; dataset: string; k: number; floor: number; onSelect: (floor: number) => void;
  } = $props();
  let name = $state("OSS auto");
  const source = $derived(data.filter(row => row.dataset === dataset && row.k === k));
  const names = $derived(Array.from(new Set(source.map(row => row.name))).sort());
  const levels = $derived(source.filter(row => row.name === name).sort((a,b) => a.floor - b.floor));
  const peak = $derived(Math.max(1, ...levels.map(row => row.qps)));
  const qualified = $derived(levels.filter(row => row.builds === 3));
  const first = $derived(qualified[0]);
  const last = $derived(qualified.at(-1));
  const rate = (qps:number) => Math.round(qps).toLocaleString("en-US");
</script>

<section aria-labelledby="trade-title">
  <div>
    <h3 id="trade-title">What does higher recall cost?</h3>
    <p>Keep the data and search depth fixed. Each bar shows the fastest qualifying setting in each build, summarized as median queries per second.</p>
    <label>Follow one configuration
      <select bind:value={name}>
        {#each names as config}<option>{config}</option>{/each}
      </select>
    </label>
    <p aria-live="polite">
      {#if first && last && first !== last}
        For {name}, raising the floor from {Math.round(first.floor*100)}% to {Math.round(last.floor*100)}% changed throughput from {rate(first.qps)} to {rate(last.qps)} QPS.
      {:else}
        {name} qualified in all three builds at {qualified.length} of the four recall floors.
      {/if}
    </p>
  </div>
  <div class="bars" role="group" aria-label="Compare all configurations at a selected recall target">
    <div class="labels"><span>Floor</span><span>Median QPS</span><span>Recall@{k}</span></div>
    {#each levels as row (row.floor)}
      <button aria-pressed={floor === row.floor} onclick={() => onSelect(row.floor)}>
        <b>{Math.round(row.floor * 100)}%</b>
        {#if row.builds === 3}
          <span class="bar"><i style:transform={"scaleX("+row.qps/peak+")"}></i>{rate(row.qps)}</span>
          <span>{(100*row.recall).toFixed(2)}%</span>
        {:else}
          <span class="missing">Qualified in {row.builds}/3 builds</span>
        {/if}
      </button>
    {/each}
    <small>Select a floor to compare all seven configurations above.</small>
  </div>
</section>

<style>
  section { display: grid; grid-template-columns: 1fr 1.35fr; align-items: center; gap: clamp(24px,5vw,66px); margin: 42px 0; padding: clamp(20px,3vw,40px); border: 1px solid var(--border-strong); border-radius: var(--radius); background: var(--surface-solid); }
  h3 { font-size: clamp(22px,2vw,29px); line-height: 1.2; }
  p,small { color: var(--text-2); }
  p { font-size: 15px; margin: 14px 0 0; }
  label { display: grid; gap: 6px; font-size: 14px; margin-top: 18px; }
  select { padding: 9px; border: 1px solid var(--border-strong); border-radius: 8px; background: var(--surface-2); color: var(--text); font: inherit; font-size: 16px; }
  .bars { display: grid; gap: 8px; }
  button,.labels { display: grid; grid-template-columns: 44px 1fr 80px; align-items: center; gap: 12px; padding: 14px 12px; font-size: 14px; text-align: right; font-variant-numeric: tabular-nums; }
  .labels { color: var(--text-2); padding-block: 0; font-size: 12px; }
  button { cursor: pointer; border: 1px solid transparent; border-radius: 8px; background: var(--surface); }
  button:hover,button[aria-pressed="true"] { border-color: var(--accent); background: var(--accent-wash); }
  .labels span:first-child,b { text-align: left; }
  .bar { display: flex; align-items: center; gap: 10px; }
  i { flex: 1; height: 9px; transform-origin: left; background: linear-gradient(90deg,var(--accent),var(--accent-2)); border-radius: 3px; transition: transform .4s var(--ease); }
  .missing { grid-column: 2/-1; color: var(--text-2); }
  @media(max-width: 850px) { section { grid-template-columns: minmax(0,1fr); } }
  @media(max-width: 520px) {
    section { padding: 14px; }
    button,.labels { grid-template-columns: 34px 1fr 66px; gap: 6px; padding-inline: 6px; font-size: 12px; }
    .labels { font-size: 11px; }
  }
</style>
