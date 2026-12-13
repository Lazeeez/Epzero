<script lang="ts">
  import { OSS_VERSION } from "../../lib/releases";
  import { reveal } from "../../lib/reveal";
  import { router } from "../../lib/router.svelte";
  import { install, steps, program } from "../../lib/quickstart";
  let active = $state(0);
  let copied = $state("");
  let manual = $state("");
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      copied = text;
      manual = "";
    } catch {
      manual = text;
      copied = "";
    }
  }
</script>

<section class="section container" id="start" aria-labelledby="product-title">
  <div use:reveal>
    <p class="eyebrow">04 &nbsp; / &nbsp; Epzero OSS {OSS_VERSION} · MIT</p>
    <h2 class="section-title" id="product-title">Your first search in Python.</h2>
    <p class="section-lede">Start in a clean Python environment. The embedded CPU library runs in the same process as your application. No account or server setup required.</p>
    <div class="install">
      <code>{install}</code>
      <button onclick={() => copy(install)}>{copied === install ? "Copied ✓" : "Copy install"}</button>
    </div>
    <div class="steps" role="group" aria-label="Python example">
      {#each steps as step,i}
        <button aria-pressed={active === i} onclick={() => active = i}>
          <span>0{i+1}</span>{step.title}
        </button>
        {#if active === i}<p>{step.text}</p>{/if}
      {/each}
    </div>
    <a href={router.href("download", "#code-title")}>See more examples and installation options →</a>
  </div>
  <div class="editor card">
    <header>search.py <button onclick={() => copy(program)}>{copied === program ? "Copied ✓" : "Copy Python"}</button></header>
    <pre aria-label="Python sample"><code>{#each steps as step,i}<span class:active={active === i}>{step.code}</span>{/each}</code></pre>
    <footer>Output &nbsp; / &nbsp; Ten neighbour IDs for the first query</footer>
  </div>
  {#if manual}
    <label>Copy the selected text<textarea readonly value={manual} onfocus={e => e.currentTarget.select()}></textarea></label>
  {/if}
</section>

<style>
  pre code { padding: 0; border: 0; background: transparent; }
  section { display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1.05fr); gap: clamp(28px,5vw,72px); align-items: center; }
  .section-title { max-width: 14ch; }
  .install,header { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .install { margin: 25px 0; background: var(--surface-solid); padding: 12px 16px; border: 1px solid var(--border-strong); border-radius: 12px; }
  .install code { overflow-wrap: anywhere; font-size: 13px; }
  button,a { color: var(--accent-strong); font: 520 14px var(--font); }
  button { border: none; background: transparent; cursor: pointer; padding: 6px 0; }
  header button:hover,.install button:hover,a:hover { text-decoration: underline; text-underline-offset: 4px; }
  .steps { margin-bottom: 22px; }
  .steps button { border-top: 1px solid var(--border-strong); width: 100%; display: flex; gap: 14px; align-items: center; padding: 14px 0; font-size: 19px; text-align: left; color: var(--text-2); }
  .steps button[aria-pressed="true"],.steps button:hover { color: var(--text); }
  .steps span { color: var(--accent-strong); font: 13px var(--mono); }
  .steps p { margin: 0 0 18px 30px; font-size: 15px; color: var(--text-2); }
  .editor { background: var(--surface-solid); overflow: hidden; box-shadow: var(--shadow); }
  header,footer { background: var(--surface-2); padding: 12px 20px; font: 13px/1.5 var(--mono); color: var(--text-2); }
  pre { margin: 0; padding: 15px 0; white-space: pre-wrap; overflow-wrap: anywhere; }
  pre code { font: 14px/1.7 var(--mono); }
  pre span { display: block; padding: 10px 20px; color: var(--text-2); border-left: 2px solid transparent; transition: background .25s, color .25s; }
  pre span.active { color: var(--accent-strong); background: var(--accent-wash); border-color: var(--accent); }
  label { grid-column: 1/-1; }
  textarea { width: 100%; min-height: 100px; }
  @media(max-width: 960px) { section { grid-template-columns: minmax(0,1fr); } .section-title { max-width: 100%; } }
  @media(max-width: 530px) { pre code { font-size: 12px; } pre span { padding-inline: 10px; } }
</style>
