<script lang="ts">
  import examples from "../../lib/engine/example-queries.json";
  import type { rank } from "../../lib/engine/sample";
  import { router } from "../../lib/router.svelte";
  import { UNSUPPORTED_BROWSER, wasmSimdSupported } from "../../lib/support";
  let { launch }: { launch: () => void } = $props();
  const params = new URLSearchParams(location.search);
  const shared = params.has("q") || params.has("plus") || params.has("photo");
  let choice = $state("");
  let matches = $state.raw<ReturnType<typeof rank>>([]);
  let failed = $state(false);
  async function preview(query: string) {
    failed = false;
    choice = query;
    try {
      const sample = await import("../../lib/engine/sample");
      if (choice === query) matches = sample.rank(query);
    } catch {
      failed = true;
    }
  }
  function openIndex() {
    if (choice && !shared) {
      const url = new URL(location.href);
      url.searchParams.set("q", choice);
      history.replaceState(history.state, "", url);
    }
    launch();
  }
</script>

<div class="container preview">
  <div>
    <p class="eyebrow">Search playground</p>
    <h1>Search 29,825 photos, <span>locally.</span></h1>
    <p>Search by meaning, follow every hop through the graph and race Epzero against an exact scan.</p>
    {#if wasmSimdSupported()}
      <button class="btn btn-primary" onclick={openIndex}>Load photo index <span aria-hidden="true">→</span></button>
      <p class="note">Index ~20 MB. Thumbnails load from Flickr. {shared ? "This shared search may also load the text model (~65 MB)." : "Examples work without a model. Custom text (~65 MB) and image search (~89 MB) load separately."}</p>
    {:else}
      <p role="status">{UNSUPPORTED_BROWSER}</p>
    {/if}
    <a href={router.href("home", "#how")}>How graph search works →</a>
  </div>
  <section class="sample" aria-labelledby="sample-title">
    <p class="eyebrow">Quick preview &nbsp; / &nbsp; 24 photos</p>
    <h2 id="sample-title">Pick an example to search.</h2>
    <p class="note">An exact cosine search over a curated sample uses precomputed CLIP vectors. Only the thumbnails come from Flickr.</p>
    <div class="choices">
      {#each examples as query (query)}
        <button aria-pressed={choice === query} onclick={() => preview(query)}>{query}</button>
      {/each}
    </div>
    <div class="matches" aria-live="polite" aria-atomic="true">
      {#if failed}
        <p role="alert">Sample unavailable. Check your connection and try again.</p>
      {:else if matches.length}
        {#each matches as photo (photo.path)}
          <a href={photo.original} target="_blank" rel="noopener noreferrer" title={photo.title} aria-label={photo.title + " by " + photo.author + ", cosine " + photo.score.toFixed(3) + ", on Flickr"}>
            <div class="thumb">
              <span aria-hidden="true">{photo.title}</span>
              <img src={"https://live.staticflickr.com/" + photo.path + "_q.jpg"} crossorigin="anonymous" referrerpolicy="no-referrer"
                alt={photo.title} onerror={event => event.currentTarget.setAttribute("hidden", "")} />
            </div>
            <strong>{photo.score.toFixed(3)} cosine</strong>
            <small>© {photo.author || "Unknown"} ↗</small>
          </a>
        {/each}
      {:else}
        <button class="landscape" onclick={() => preview("snowy mountains")} disabled={!!choice}>
          <svg viewBox="0 0 540 206" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            <defs>
              <linearGradient id="dusk" x2="0" y2="1">
                <stop stop-color="#091634" /><stop offset=".54" stop-color="#3d5ea3" /><stop offset="1" stop-color="#f09673" />
              </linearGradient>
              <linearGradient id="sun" x2="0" y2="1">
                <stop stop-color="#fff5bd"/><stop offset="1" stop-color="#ff7c50"/>
              </linearGradient>
              <linearGradient id="peak" x2=".4" y2="1">
                <stop stop-color="#497dd1"/><stop offset="1" stop-color="#102551"/>
              </linearGradient>
              <radialGradient id="sky"><stop stop-color="#ff985e" stop-opacity=".78"/><stop offset="1" stop-color="#ff985e" stop-opacity="0"/></radialGradient>
            </defs>
            <rect width="540" height="206" fill="url(#dusk)"/>
            {#each Array(76) as _,n}
              <circle cx={(n*221)%539} cy={((n+8)*n*17)%94} r={n%7 === 0 ? 1.1 : .58} fill="#c9e4ff" />
            {/each}
            <circle cx="386" cy="87" r="110" fill="url(#sky)"/>
            <circle cx="386" cy="87" r="44" fill="url(#sun)"/>
            <path fill="#405c9c" d="M0 95l54-38 72 55 77-33 43 55 81-57 54 46 78-49 81 54v90H0Z"/>
            <path fill="url(#peak)" d="M0 108L100 43 132 77 193 21 244 69 257 64 337 134 380 114 406 120 473 62 540 101V206H0Z"/>
            <path fill="#1d3965" d="M0 108L100 43 62 107 193 21 181 54 195 69 139 128 168 110 157 147 257 64 289 166 473 62 460 112 540 101V206H0Z"/>
            <path fill="#c6e5ff" d="M193 21L134 76 163 59 171 67 186 39 199 51 203 44 232 66ZM100 43L67 65 94 56 99 68 104 56 127 72ZM473 62L427 102 461 79 458 90 473 75 505 83Z"/>
            <path fill="#0e224b" d="M0 81L55 113 108 92 179 140 258 103 300 125 329 117 383 150 498 92 540 115V206H0Z"/>
            <path fill="#081731" d="M0 100L124 150 183 138 339 173 540 111V206H0Z"/>
            <g stroke="#7bbaff" fill="#d4f1ff" stroke-width=".8">
              <path fill="none" d="M0 133L100 43 141 112 193 21 259 103 329 117 473 62 540 123" stroke-dasharray="3 5"/>
              {#each [[100,43],[141,112],[193,21],[259,103],[329,117],[473,62]] as p}
                <circle cx={p[0]} cy={p[1]} r="3" />
              {/each}
            </g>
          </svg>
          <span>{choice ? "Searching…" : "Try “snowy mountains” →"}</span>
        </button>
      {/if}
    </div>
    <a class="license" href="https://creativecommons.org/licenses/by/2.0/">Open Images · CC BY 2.0 ↗</a>
  </section>
</div>

<style>
  .preview { display: grid; grid-template-columns: 1fr 1.1fr; align-items: center; gap: 7%; min-height: 100svh; padding: calc(var(--nav-h) + 48px) 0 60px; }
  h1 { font-size: clamp(2.6rem, 4.9vw, 4.5rem); letter-spacing: -.055em; }
  p:not(.eyebrow) { color: var(--text-2); max-width: 46ch; font-size: 1.13rem; margin: 1.4rem 0; }
  .preview p.note, a { font-size: .9rem; }
  h1 span { color: var(--accent-strong); }
  .sample { min-width: 0; border: 1px solid var(--border-strong); border-radius: 22px; padding: clamp(18px,2.3vw,34px); background: linear-gradient(135deg, var(--surface-2),var(--surface-solid)); }
  .landscape { position: relative; display: flex; justify-content: center; align-items: end; grid-column: 1/-1; isolation: isolate; overflow: hidden; border: 0; border-radius: 14px; background: #081731; cursor: pointer; padding: 18px; }
  .landscape svg { position: absolute; z-index: -1; inset: 0; width: 100%; height: 100%; transition: transform .7s var(--ease); }
  .landscape:hover svg { transform: scale(1.05); }
  .landscape span { font-weight: 580; font-size: 14px; color: white; padding: 9px 16px; border-radius: 9px; border: 1px solid #ffffff55; background: #0a1e40de; }
  .matches a { animation: appear .5s var(--ease); }
  @keyframes appear { from { opacity: .35; transform: translateY(10px); } }
  h2 { font-size: clamp(1.6rem, 3vw, 2.2rem); }
  .choices { display: flex; flex-wrap: wrap; gap: 8px; }
  .choices button { background: var(--surface); border: 1px solid var(--border-strong); border-radius: 8px; padding: 8px 12px; font-size: .88rem; cursor: pointer; }
  .choices button:hover, .choices button[aria-pressed=true] { background: var(--accent-wash); border-color: var(--accent); color: var(--accent-strong); }
  .matches { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 10px; margin: 22px 0 14px; min-height: 190px; }
  .matches a { min-width: 0; }
  .matches strong, .matches small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .matches strong { font: 500 clamp(10px, 1.1vw, 13px) var(--mono); margin-top: 8px; }
  .matches small, .license { color: var(--text-2); font-size: 12px; }
  .matches p { grid-column: 1 / -1; place-self: center; color: var(--text-2); font-size: 14px; }
  .thumb { position: relative; aspect-ratio: 1; background: var(--surface-2); border-radius: 10px; overflow: hidden; }
  .thumb span { position: absolute; inset: 14px; color: var(--text-2); font-size: 13px; overflow-wrap: anywhere; }
  img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
  @media(max-width: 850px) { .preview { grid-template-columns: 100%; gap: 24px; max-width: 590px; padding-top: calc(var(--nav-h) + 24px); }
    .preview p:not(.eyebrow) { margin: .8rem 0; }
    .preview p.note { font-size: .85rem; }
    .sample { padding: 18px; }
    .matches { min-height: 148px; } }
</style>