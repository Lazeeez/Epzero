<script lang="ts">
  let { planning = false }: { planning?: boolean } = $props();
  let ram = $state<number | undefined>(4);
  let dimensions = $state<number | undefined>(784);
  let count = $state<number | undefined>(1_000_000);
  let links = $state<number | undefined>(16);
  const valid = $derived(dimensions && count && Number.isInteger(dimensions) && Number.isInteger(count)
    && dimensions > 0 && dimensions <= 65536 && count > 0 && count <= 10_000_000_000);
  function bytes(n: number) {
    const units = ["B", "KB", "MB", "GB", "TB", "PB"];
    let unit = 0;
    while (n >= 1000 && unit < units.length - 1) { n /= 1000; unit++; }
    return n.toLocaleString("en-US", { maximumFractionDigits: 3 }) + " " + units[unit];
  }
</script>

<section class="card" aria-labelledby="payload">
  <header>
    <h3 id="payload">Estimate your vector payload</h3>
    <button onclick={() => { dimensions = 784; count = 1_000_000; ram = 4; links = 16; }}>Reset</button>
  </header>
  <div class="inputs">
    <label>Vectors<input type="number" min="1" max="10000000000" step="1" bind:value={count} /></label>
    <label>Dimensions<input type="number" min="1" max="65536" step="1" bind:value={dimensions} /></label>
  </div>
  {#if planning}
    <div class="inputs">
      <label>Available RAM (GB)<input type="number" min="0.001" step="any" bind:value={ram} /></label>
      <label>Graph links (M)<input type="number" min="2" max="256" step="1" bind:value={links} /></label>
    </div>
  {/if}
  <div aria-live="polite" aria-atomic="true">
    {#if valid && count && dimensions}
      {#each [32, 8, 4] as bits}
        {@const size = Math.ceil(dimensions * bits / 8)}
        <div class="row">
          <span>{bits}-bit</span>
          <span class="track" aria-hidden="true"><i style:width={100 * size / (dimensions * 4) + "%"}></i></span>
          <strong>{bytes(size * count)}</strong>
        </div>
      {/each}
      <div class="combined">4-bit codes plus 32-bit originals <strong>{bytes((Math.ceil(dimensions / 2) + dimensions * 4) * count)}</strong></div>
      {#if planning}
        {#if links && Number.isInteger(links) && links >= 2 && links <= 256 && ram && ram >= 0.001 && Number.isFinite(ram)}
          {@const layer = 2 * links * 4}
          {@const resident = count * (dimensions * 4 + layer)}
          {@const build = resident + count * dimensions * 4}
          {@const shards = Math.ceil(build / (ram * 1e9 * 0.75))}
          <div class="capacity">
            <div>Base-layer links <strong>{bytes(count * layer)}</strong></div>
            <div>FP32 with links <strong>{bytes(resident)}</strong></div>
            <div>With FP32 build input <strong>{bytes(build)}</strong></div>
            <div>Build partitions <strong>{shards.toLocaleString("en-US")}</strong></div>
            <small>Planning estimate for one partition at a time with 25% RAM reserved.
              Links use 2 × M four-byte slots per row. Upper levels, labels, metadata,
              training and temporary buffers increase actual memory use.</small>
          </div>
        {:else}
          <small>Enter a RAM budget of at least 0.001 GB and a whole link count from 2 to 256.</small>
        {/if}
        <p class="advice">
          {#if !ram || ram <= 0 || !Number.isFinite(ram)}
            Enter a positive RAM budget.
          {:else if Math.ceil(dimensions / 2) * count >= ram * 1e9}
            Even packed 4-bit codes would use the entire budget or more. Test a smaller collection per node or increase RAM.
          {:else if dimensions * count >= ram * 1e9}
            Only the 4-bit payload leaves any space among these options. Check graph overhead before testing compressed search. Consider disk-backed originals if you rerank.
          {:else if dimensions * 4 * count >= ram * 1e9}
            Full vectors leave no space for the graph. Test compressed codes and check whether your index retains full vectors for reranking.
          {:else}
            Start with OSS auto. Raw float vectors alone use {bytes(dimensions * 4 * count)}. Measure peak memory during the build and while serving queries.
          {/if}
        </p>
      {/if}
    {:else}
      <div>Enter whole numbers from 1 to 10 billion vectors and 1 to 65,536 dimensions.</div>
    {/if}
  </div>
  <small>Decimal units. Each vector rounds up to a whole byte. Graph links, metadata and allocation overhead are excluded.</small>
</section>

<style>
  .advice { margin: 16px 0 0; padding: 14px; color: var(--text); background: var(--accent-wash); border-radius: 10px; line-height: 1.55; }
  section { padding: clamp(16px, 4vw, 28px); margin: 30px 0; font-size: 15px; }
  header,.combined { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; justify-content: space-between; }
  h3 { font-size: 19px; color: var(--text); margin: 0; }
  button { cursor: pointer; background: none; border: none; font: inherit; padding: 4px; color: var(--accent-strong); }
  button:hover { text-decoration: underline; }
  .inputs { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 18px 0; }
  label { font-size: 14px; min-width: 0; }
  input { display: block; margin-top: 5px; width: 100%; min-width: 0; padding: 10px; background: var(--surface-solid); border-radius: 8px; color: var(--text); border: 1px solid var(--border-strong); font: 16px var(--mono); }
  .row { display: grid; grid-template-columns: 6ch 1fr 10ch; align-items: center; gap: 10px; margin: 12px 0; font: 14px var(--mono); }
  strong { color: var(--text); font: 600 14px var(--mono); text-align: right; }
  .track { background: var(--surface-3); height: 8px; border-radius: 5px; }
  i { display: block; background: linear-gradient(90deg, var(--accent), var(--accent-2)); height: 100%; transition: width .25s; border-radius: inherit; }
  .combined { margin-top: 20px; padding-top: 14px; border-top: 1px solid var(--border); }
  .capacity { margin: 16px 0; }
  .capacity div { display: flex; flex-wrap: wrap; gap: 6px; justify-content: space-between; margin: 6px 0; }
  small { display: block; color: var(--muted); line-height: 1.55; margin-top: 14px; }
  @media (max-width: 480px) { .inputs { grid-template-columns: 1fr; gap: 6px; } }
</style>
