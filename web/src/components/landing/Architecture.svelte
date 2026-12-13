<script lang="ts">
  import { onMount } from "svelte";
  import { reveal } from "../../lib/reveal";

  import { router } from "../../lib/router.svelte";
  let paused = $state(false);
  let foreground = $state(!document.hidden);
  onMount(() => {
    const update = () => foreground = !document.hidden;
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  });
  function observeLane(lane: HTMLElement) {
    const observer = new IntersectionObserver(([entry]) => {
      lane.toggleAttribute("data-visible", entry.isIntersecting);
    });
    observer.observe(lane);
    return { destroy: () => observer.disconnect() };
  }

  const embedded = [
    { title: "Your records", detail: "Documents, photos or products" },
    { title: "Embedding model", detail: "Convert records and queries to vectors" },
    { title: "Epzero in Python", detail: "Build a local index and search it" },
    { title: "Your app", detail: "Use the returned IDs to fetch records" },
  ];
  const browser = [
    { title: "Your query", detail: "Text, an image or a camera frame" },
    { title: "CLIP encoder", detail: "Create a vector on this device" },
    { title: "Epzero in WebAssembly", detail: "Walk the local photo index" },
    { title: "Results and trace", detail: "See matches and the route through the graph" },
  ];
  const server = [
    { title: "Application", detail: "Send a vector and filters" },
    { title: "Go router", detail: "Choose the nodes to search" },
    { title: "Replicated nodes", detail: "Search indexes on multiple machines" },
    { title: "Merged results", detail: "Return the closest matches to the app" },
  ];
</script>

<section class:playing={foreground && !paused} id="architecture" class="architecture section" aria-labelledby="architecture-title">
  <div class="container">
    <header use:reveal>
      <p class="eyebrow">06 &nbsp; / &nbsp; Deployment</p>
      <h2 id="architecture-title" class="section-title">Where does the search run?</h2>
      <p class="section-lede">
        Start with the stable embedded CPU library. Run locally in the browser for interactive demos, or evaluate a cluster when several machines need to serve the same collection. Test browser, cluster and custom CUDA builds on your target platform.
      </p>
      <button class="flow-control" onclick={() => paused = !paused}>
        <span aria-hidden="true">{paused ? "▶" : "Ⅱ"}</span>
        {paused ? "Resume flow" : "Pause flow"}
      </button>
    </header>

    {#each [{ name: "Embedded", items: embedded, tone: "accent" }, { name: "In this tab", items: browser, tone: "accent" }, { name: "As a cluster", items: server, tone: "violet" }] as lane, l (lane.name)}
      <div class="lane {lane.tone}" use:observeLane use:reveal={l * 0.1}>
        <span class="lane-name">{lane.name}</span>
        <ol>
          {#each lane.items as item, i (item.title)}
            <li style:--i={i}>
              <strong>{item.title}</strong>
              <span>{item.detail}</span>
            </li>
          {/each}
        </ol>
      </div>
    {/each}
    <div class="questions">
      <details>
        <summary>Do I need to run a model?</summary>
        <p>If your application already has embeddings, use them directly. Use compatible embeddings with the same dimension for stored items and queries. The photo playground includes a CLIP model for convenience.</p>
      </details>
      <details>
        <summary>Can I combine keywords and similarity?</summary>
        <p>Yes. Use keyword search for precise terms like product codes and vector search for meaning. OSS supports both, plus metadata filters for constraints such as category or language. <a href={router.href("download","#code-title")}>Explore the Python examples →</a></p>
      </details>
      <details>
        <summary>How do I keep data after a restart?</summary>
        <p>Save and load an index for a static dataset. For changing records, open a persistent collection with a write-ahead log. Keep backups and test recovery before deployment.</p>
      </details>
      <details>
        <summary>When would I choose something else?</summary>
        <p>For small datasets or when every nearest neighbour must be exact, benchmark a full scan first. A graph trades some accuracy for fewer comparisons. If you need someone else to operate the infrastructure, evaluate a managed service.</p>
      </details>
    </div>
    <div class="links"><a class="btn btn-ghost" href={router.href("try")}>Search in this browser →</a><a class="btn btn-ghost" href={router.href("cluster")}>Simulate a node failure →</a></div>
  </div>
</section>

<style>
  header { position: relative; }
  .flow-control {
    display: inline-flex;
    gap: 9px;
    align-items: center;
    background: var(--surface-solid);
    padding: 10px 15px;
    border: 1px solid var(--border-strong);
    color: var(--text-2);
    font-size: 14px;
    border-radius: 24px;
    cursor: pointer;
    margin-top: 18px;
  }
  .flow-control:hover { color: var(--text); border-color: var(--accent); }
  .flow-control span { color: var(--accent-strong); width: 14px; }
  @media(min-width: 960px) { .flow-control { position: absolute; bottom: 0; right: 0; } }
  .questions { margin-top: 42px; display: grid; gap: 0 40px; grid-template-columns: 1fr 1fr; align-items: start; }
  details { border-top: 1px solid var(--border-strong); }
  summary { padding: 16px 0; font-weight: 550; cursor: pointer; }
  summary:hover, summary::marker { color: var(--accent-strong); }
  details p { color: var(--text-2); font-size: 15px; margin: 0 0 16px; }
  @media (max-width: 800px) { .questions { grid-template-columns: 1fr; } }
  .links { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 28px; }
  .lane {
    --tone: var(--accent);
    display: grid;
    grid-template-columns: 130px 1fr;
    align-items: center;
    gap: 20px;
    margin-top: 48px;
  }
  .lane.violet {
    --tone: var(--accent-2);
  }
  .lane + .lane {
    margin-top: 20px;
  }
  .lane-name {
    color: var(--accent-strong);
    font: 600 12.5px var(--mono);
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  ol {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    --gap: 36px;
    gap: var(--gap);
    margin: 0;
    padding: 0;
    list-style: none;
  }
  li {
    position: relative;
    display: grid;
    gap: 4px;
    padding: 18px;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: color-mix(in srgb, var(--surface-solid) 72%, transparent);
  }
  li:first-child {
    border-color: color-mix(in srgb, var(--tone) 45%, var(--border));
  }
  strong {
    font-size: 15px;
    overflow-wrap: anywhere;
  }
  li span {
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.45;
  }
  /* The highlight crosses each gap in sequence. Pause the timeline while
     hidden so a late visit never lands on an expired animation. */
  li:not(:last-child)::after {
    content: "";
    position: absolute;
    top: calc(50% - 2px);
    left: calc(100% + 1px);
    width: var(--gap);
    height: 4px;
    --direction: 90deg;
    background:
      linear-gradient(var(--direction), transparent, var(--tone) 45%, var(--accent-strong) 65%, transparent) no-repeat,
      linear-gradient(var(--border-strong), var(--border-strong)) center no-repeat;
    background-size: 65% 100%, 100% 2px;
    animation: pulse 1.8s linear infinite paused;
    animation-delay: calc(var(--i) * .55s - 1.8s);
  }
  .playing .lane:global([data-visible]) li:not(:last-child)::after { animation-play-state: running; }
  @keyframes pulse {
    0% { background-position: -170% 0, center; }
    100% { background-position: 270% 0, center; }
  }
  @media (max-width: 960px) {
    .lane { grid-template-columns: minmax(0,1fr); gap: 14px; margin-top: 32px; }
    ol { --gap: 26px; }
    li { padding: 14px 12px; }
  }
  @media (max-width: 750px) {
    ol { grid-template-columns: minmax(0,1fr); --gap: 24px; }
    li { padding: 14px 18px; }
    li:not(:last-child)::after {
      top: calc(100% + 1px);
      left: calc(50% - 2px);
      width: 4px;
      height: var(--gap);
      --direction: 180deg;
      background-size: 100% 65%, 2px 100%;
      animation-name: downward;
    }
  }
  @keyframes downward {
    0% { background-position: 0 -170%, center; }
    100% { background-position: 0 270%, center; }
  }
  @media (prefers-reduced-motion: reduce) {
    .flow-control { display: none; }
    li:not(:last-child)::after { animation: none; background-position: center; }
  }
</style>
