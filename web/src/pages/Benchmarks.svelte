<script lang="ts">
  import Lab from "../components/bench/Lab.svelte";
  import { onMount } from "svelte";

  const base = "/benchmarks/fashion-130-140-";
  const names: Record<string, string> = {
    "oss/epzero-at-k": "OSS auto",
    "pro/epzero-at-k": "Pro auto",
    "pro/epzero-auto-sah4-half": "Pro SAH4-half",
    "common/glass": "Glass",
    "common/glass-sq4": "Glass SQ4",
    "common/hnswlib": "hnswlib",
    "common/faiss-hnsw": "FAISS HNSW",
  };
  type Row = { k: number; name: string; floor: number; builds: number; qps: number; recall: number; seconds: number; range: number[] };
  let data = $state<Row[]>([]);
  let failure = $state(false);
  let k = $state(10);
  let floor = $state(0.95);
  const rows = $derived(data.filter(r => r.k === k && r.floor === floor).sort((a,b) => b.qps - a.qps));
  const fmt = (value: number) => Math.round(value).toLocaleString("en-US");

  // This export contains only unquoted identifiers and numeric fields.
  onMount(async () => {
    try {
      const response = await fetch(base + "summary.csv");
      if (!response.ok) throw new Error();
      const [header, ...lines] = (await response.text()).trim().split(/\r?\n/);
      if (header !== "k,edition,method,recall_floor,builds,qps0,qps1,qps2,median_qps,median_recall,median_p99_ms,median_build_s" || lines.length !== 56) throw new Error();
      const keys = new Set<string>();
      data = lines.map(line => {
        const fields = line.split(",");
        const [depth,edition,method,target,n,q0,q1,q2,median,recall,,seconds] = fields;
        const name = names[edition + "/" + method];
        const key = [depth,name,target].join("/");
        const range = [q0,q1,q2].map(Number);
        if (fields.length !== 12 || !name || keys.has(key) || ![10,100].includes(+depth) ||
            ![0.9,0.95,0.98,0.99].includes(+target) || ![0,1,2,3].includes(+n) ||
            (+n === 3 && (![...range,+median,+seconds].every(v => v > 0 && Number.isFinite(v)) ||
            !(+recall >= +target && +recall <= 1)))) throw new Error();
        keys.add(key);
        return { k: +depth, name, floor: +target, builds: +n, qps: +n === 3 ? +median : 0,
          recall: +recall, seconds: +seconds, range };
      });
    } catch {
      failure = true;
    }
  });
</script>

<div class="bench">
  <header class="container">
    <p class="eyebrow">OSS 1.3.0 · Pro 1.4.0</p>
    <h1 class="gradient-text">Epzero performance measurements</h1>
    <p>Compare batch throughput at a minimum recall, then <a href="#lab">test your own vectors</a>.</p>
  </header>
  <section class="container block" id="pro-benchmarks" aria-labelledby="pilot-title">
    <p class="eyebrow">Maintainer pilot · 12 December 2026</p>
    <h2 id="pilot-title">Fashion-MNIST on one laptop</h2>
    <p>60,000 vectors of 784 dimensions · Euclidean distance · first 1,000 test queries · Core i5-13420H · Linux under WSL2</p>
    <div class="controls">
      <label>Neighbours
        <select bind:value={k}>{#each [10,100] as depth}<option value={depth}>{depth}</option>{/each}</select>
      </label>
      <label>Recall floor
        <select bind:value={floor}>{#each [0.90,0.95,0.98,0.99] as target}<option value={target}>{target.toFixed(2)}</option>{/each}</select>
      </label>
    </div>
    {#if failure}
      <p role="alert">The benchmark table could not be verified. Use the CSV downloads below.</p>
    {:else if !rows.length}
      <p role="status">Loading measurements…</p>
    {:else}
      <p aria-live="polite">Recall@{k} ≥ {floor.toFixed(2)} · {rows.filter(r => r.builds === 3).length} configurations qualified in all three builds</p>
      <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users need to scroll the table on narrow screens.) -->
      <div class="scroll card" role="region" aria-label="Benchmark results" tabindex="0">
        <table>
          <thead><tr><th>Configuration</th><th>Median QPS</th><th>QPS range</th><th>Recall</th><th>Build (s)</th></tr></thead>
          <tbody>
            {#each rows as row (row.name)}
              <tr>
                <th scope="row">{row.name}</th>
                {#if row.builds === 3}
                  <td class="rate">{fmt(row.qps)}<span style:width={100 * row.qps / rows[0].qps + "%"}></span></td>
                  <td>{fmt(Math.min(...row.range))}–{fmt(Math.max(...row.range))}</td>
                  <td>{row.recall.toFixed(4)}</td><td>{row.seconds.toFixed(2)}</td>
                {:else}
                  <td colspan="4">Qualified in {row.builds} of 3 builds</td>
                {/if}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
    <h3>How to read the table</h3>
    <p>For each fresh build we chose the fastest measured setting that cleared the floor. The table shows medians across builds and the lowest and highest qualifying throughputs. Each setting used three timed batches on one search thread. Construction used four threads.</p>
    <p>Check achieved recall before comparing speed. At k = 100 and a 0.95 floor, the external libraries reached about 0.99 while the Epzero configurations reached about 0.95. The settings were selected on these same queries. Validate your choice on separate application traffic.</p>
    <p><a href={base + "summary.csv"} download>All recall floors (CSV)</a> · <a href={base + "sweeps.csv"} download>All timed samples (CSV)</a> · <a href="https://github.com/Lazeeez/Epzero/blob/main/docs/fashion-cpu-20261212.md">Method and wheel hashes</a></p>
  </section>
  <section class="container block" id="lab" aria-labelledby="lab-title">
    <p class="eyebrow">Run it yourself</p>
    <h2 id="lab-title">Benchmark Epzero on your device.</h2>
    <p>This separate WebAssembly test generates a dataset or reads your own embeddings locally. It computes exact neighbours, builds a graph and sweeps search effort. Browser timings depend on your device.</p>
    <Lab />
  </section>
</div>

<style>
  .bench { padding: 8rem 0 5rem; }
  header, .block { scroll-margin-top: 6rem; }
  h1 { font-size: clamp(2.3rem,5.6vw,5rem); line-height: 1.06; letter-spacing: -.045em; max-width: 16ch; }
  h2 { font-size: clamp(1.7rem,3.7vw,3rem); letter-spacing: -.035em; line-height: 1.14; }
  h3 { margin-top: 2rem; }
  .block { margin-top: 4rem; }
  p:not(.eyebrow) { max-width: 75ch; line-height: 1.65; color: var(--text-2); margin: 1rem 0; }
  a { color: var(--accent); text-decoration: underline; text-underline-offset: .2em; }
  .controls, label { display: flex; flex-wrap: wrap; align-items: center; gap: .8rem; }
  .controls { margin: 1.8rem 0 1rem; gap: 1.5rem; }
  select { background: var(--surface-solid); color: inherit; padding: .6rem; font: inherit; border: 1px solid var(--border); border-radius: .55rem; }
  .scroll { overflow-x: auto; max-width: 100%; }
  table { width: 100%; font-variant-numeric: tabular-nums; border-collapse: collapse; white-space: nowrap; }
  th, td { text-align: right; padding: 1rem; border-bottom: 1px solid var(--border); }
  th:first-child { text-align: left; }
  .rate { color: var(--accent); font-weight: 650; }
  .rate span { display: block; height: 3px; margin-top: .25rem; background: currentColor; border-radius: 1rem; }
</style>
