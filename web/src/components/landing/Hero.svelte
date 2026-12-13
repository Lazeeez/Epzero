<script lang="ts">
  import { onMount, untrack } from "svelte";
  import { engine, type SearchOutcome } from "../../lib/engine/engine.svelte";
  import { agreement } from "../../lib/engine/trace-analysis";
  import { router } from "../../lib/router.svelte";
  import { sceneController } from "../../lib/scene/scene.svelte";
  import Thumb from "../Thumb.svelte";

  let live = $state.raw<SearchOutcome | null>(null);
  let queries = $state(0);
  let visible = $state(false);
  let hero: HTMLElement | undefined = $state();
  let enabled = $state(false);
  let started = $state(false);
  let paused = $state(false);
  let inTab = $state(!document.hidden);
  let busy = $state(false);
  let mounted = false;
  const running = $derived(enabled && visible && inTab && !paused);

  onMount(() => {
    mounted = true;
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    const connection = (navigator as Navigator & {connection?: {saveData?: boolean; effectiveType?: string}}).connection;
    // The search index is ~20 MB. Leave it opt-in on constrained connections.
    const slow = ["slow-2g", "2g", "3g"].includes(connection?.effectiveType ?? "");
    enabled = !motion.matches && !connection?.saveData && !slow;
    const visibility = () => inTab = !document.hidden;
    const reduce = () => { if (motion.matches) paused = true; };
    motion.addEventListener("change", reduce);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      mounted = false;
      motion.removeEventListener("change", reduce);
      document.removeEventListener("visibilitychange", visibility);
    };
  });

  $effect(() => {
    // Direct chapter links should not download the photo index or WebGL bundle.
    if (!running || started) return;
    const timer = setTimeout(() => started = true, 150);
    return () => clearTimeout(timer);
  });
  $effect(() => {
    if (!started) return;
    const stage = document.querySelector<HTMLDivElement>(".stage");
    if (!stage) return;
    untrack(() => {
      void engine.useDemo();
      sceneController.setMode("hero");
      void sceneController.attach(stage);
    });
    return () => sceneController.setMode("hidden");
  });
  $effect(() => {
    if (started && sceneController.ready) sceneController.sync();
  });
  $effect(() => sceneController.setVisible(running));
  async function next() {
    if (busy || engine.status !== "ready" || engine.source !== "demo") return;
    busy = true;
    try {
      const outcome = await engine.search({ kind: "id", id: engine.randomId() }, 64, 12);
      if (!mounted) return;
      live = outcome;
      queries++;
      if (running) sceneController.scene?.play(outcome.trace, { flyTo: false, durationScale: 0.7 });
    } catch {
      // The next query retries after an index change.
    } finally {
      busy = false;
    }
  }
  $effect(() => {
    if (!started || !running || engine.status !== "ready" || busy) return;
    const timer = setTimeout(next, live ? 5200 : 400);
    return () => clearTimeout(timer);
  });

  // The 3D backdrop fades as the story scrolls past the hero; the demo pauses off screen.
  // Set on the backdrop itself, at most once a frame: on the root, every scroll event restyled the
  // whole page.
  $effect(() => {
    const stage = document.querySelector<HTMLElement>(".stage") ?? document.documentElement;
    let frame = 0;
    let shown = "";
    const update = () => {
      frame = 0;
      const fade = 1 - scrollY / (innerHeight * 0.85);
      const opacity = Math.max(0.06, Math.min(1, fade)).toFixed(2);
      if (opacity !== shown) stage.style.setProperty("--hero-scene-opacity", (shown = opacity));
    };
    const onScroll = () => {
      frame ||= requestAnimationFrame(update);
    };
    update();
    addEventListener("scroll", onScroll, { passive: true });
    // Below the hero the backdrop is a faint still frame: stop rendering it (and the demo queries).
    const observer = new IntersectionObserver(
      ([entry]) => {
        visible = entry.isIntersecting;
      },
      { threshold: 0 },
    );
    if (hero) observer.observe(hero);
    return () => {
      removeEventListener("scroll", onScroll);
      cancelAnimationFrame(frame);
      observer.disconnect();
      sceneController.setVisible(true);
      stage.style.removeProperty("--hero-scene-opacity");
    };
  });

  const time = (us: number) => (us >= 1000 ? `${(us / 1000).toFixed(1)} ms` : `${Math.round(us)} µs`);
</script>

<section class="hero" id="intro" bind:this={hero} aria-labelledby="hero-title">
  <div class="shade" aria-hidden="true"></div>
  <div class="container content">
    <p class="eyebrow">
      {#if running}<span class="pulse" aria-hidden="true"></span>{/if}
      {enabled ? paused ? "Live demo paused" : engine.status === "ready" ? "Running live in this tab" : "In-browser demo" : "Epzero · C++20 and WebAssembly"}
    </p>
    <h1 id="hero-title"><span class="gradient-text">A vector database,</span><br />built from scratch.</h1>
    <p class="lede">
      Run vector search inside your app. Epzero’s open-source engine finds related products, documents and images without a separate server.
      {#if enabled}
        Watch it search <strong>29,825 photos</strong> right here in your browser.
      {:else}
        Start a live search across <strong>29,825 photos</strong> on your device, or explore the CPU benchmarks.
      {/if}
    </p>
    <div class="actions">
      <a class="btn btn-primary" href={router.href("try")}>Search it yourself <span aria-hidden="true">→</span></a>
      <a class="btn btn-ghost" href="#uses">Explore use cases</a>
    </div>

    <div class="telemetry num" aria-live="polite">
      {#if !enabled}
        <button class="retry" onclick={() => { paused = false; enabled = true; }}>Start live demo (~20 MB)</button>
      {:else if engine.status === "ready" && engine.graph}
        {#if engine.graph.prebuilt}
          <span><i class="ok"></i>Index ready in {Math.max(1, Math.round(engine.buildMs))} ms · prebuilt graph</span>
        {:else}
          <span><i class="ok"></i>Index built in {(engine.buildMs / 1000).toFixed(1)} s on {engine.graph.threads} {engine.graph.threads === 1 ? "thread" : "threads"}</span>
        {/if}
        <span>{engine.graph.maxLevel + 1} layers</span>
      {:else if engine.status === "error"}
        <span class="failed">The in-browser engine couldn't start: {engine.error}</span>
        {#if !engine.unsupported}<button class="retry" onclick={() => engine.retry()}>Try again</button>{/if}
      {:else}
        <span class="progress"><i class="spin"></i>{engine.stage || "Starting the engine"}</span>
        <span class="bar"><b style:width="{(engine.progress * 100).toFixed(1)}%"></b></span>
      {/if}
    </div>
    <div class="demo-controls" data-running={running}>
      {#if enabled}
        <button onclick={() => paused = !paused}>{paused ? "▶ Resume demo" : "Ⅱ Pause demo"}</button>
        <button disabled={engine.status !== "ready" || busy} onclick={next}>Next query →</button>
      {/if}
      <a href={router.href("benchmarks")}>CPU benchmarks →</a>
    </div>
  </div>

  {#if live}
    {@const trace = live.trace}
    {#key queries}
      <aside class="live card" aria-label="Live query">
        <header>
          <span class="tag">Live query #{queries}</span>
          <span class="num">{time(trace.micros)}</span>
        </header>
        <div class="strip">
          <span class="query"><Thumb id={trace.results[0]} size="q" /></span>
          <span class="arrow" aria-hidden="true">→</span>
          {#each Array.from(trace.results).slice(1, 5) as id (id)}
            <Thumb {id} size="q" />
          {/each}
        </div>
        <p class="num">
          {trace.distanceComputations.toLocaleString()} distances ·
          {agreement(trace)}/{trace.results.length} match an exact scan
        </p>
      </aside>
    {/key}
  {:else if enabled && engine.status !== "error"}
    <div class="placeholder" aria-hidden="true"></div>
  {/if}

  <a class="scroll" href="#uses" aria-label="Scroll to the story">
    <span></span>
  </a>
</section>

<style>
  .hero {
    position: relative;
    display: grid;
    align-items: center;
    min-height: 100svh;
    padding: calc(var(--nav-h) + 40px) 0 80px;
  }
  .shade {
    position: absolute;
    inset: 0;
    background:
      radial-gradient(ellipse 76% 72% at 20% 48%, var(--page), color-mix(in srgb, var(--page) 74%, transparent) 36%, transparent 68%),
      linear-gradient(180deg, transparent 70%, var(--page));
    pointer-events: none;
  }
  .content {
    position: relative;
  }
  .pulse {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--good);
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--good) 60%, transparent);
    animation: ping 2s infinite;
  }
  h1 {
    max-width: 820px;
    font-size: clamp(36px, 7.2vw, 92px);
    font-weight: 700;
    letter-spacing: -0.042em;
    line-height: 1.02;
    text-wrap: balance;
  }
  .lede {
    max-width: 610px;
    margin: 26px 0 0;
    color: var(--text-2);
    font-size: clamp(16px, 1.6vw, 19px);
    line-height: 1.6;
  }
  .lede strong {
    color: var(--text);
    font-weight: 600;
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 34px;
  }
  .actions .btn {
    height: 50px;
    padding: 0 24px;
    font-size: 15.5px;
  }
  .demo-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    margin-top: 8px;
    gap: 0 18px;
    font: 500 13px var(--font);
    color: var(--text-2);
  }
  .demo-controls button, .demo-controls a {
    display: inline-flex;
    align-items: center;
    min-height: 40px;
    background: transparent;
    border: 0;
    color: inherit;
    font: inherit;
    cursor: pointer;
    padding: 0;
  }
  .demo-controls a { color: var(--accent-strong); }
  .demo-controls button:disabled { opacity: .55; cursor: wait; }
  .demo-controls :is(a,button):hover { text-decoration: underline; text-underline-offset: 4px; }
  .telemetry {
    min-height: 22px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 22px;
    margin-top: 28px;
    color: var(--muted);
    font: 12.5px var(--mono);
  }
  .telemetry span {
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  .failed {
    color: var(--warn);
  }
  .retry {
    padding: 4px 12px;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    background: var(--surface);
    color: var(--text);
    font: inherit;
    cursor: pointer;
  }
  .ok {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--good);
  }
  .spin {
    width: 12px;
    height: 12px;
    border: 2px solid var(--border-strong);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  .bar {
    width: 160px;
    height: 4px;
    border-radius: 99px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .bar b {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    transition: width 0.25s var(--ease);
  }
  .placeholder { display: none; }
  .live {
    position: absolute;
    right: max(24px, calc((100% - var(--content)) / 2));
    bottom: 96px;
    width: 330px;
    padding: 14px;
    background: var(--overlay-fill);
    animation: live-in 0.6s var(--ease);
  }
  .live header {
    display: flex;
    justify-content: space-between;
    margin-bottom: 10px;
    font: 12px var(--mono);
    color: var(--text-2);
  }
  .tag {
    color: var(--accent-strong);
  }
  .strip {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .strip :global(.thumb) {
    width: 48px;
    height: 48px;
    border-radius: 9px;
    overflow: hidden;
  }
  .strip :global(img) {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .query :global(.thumb) {
    box-shadow: 0 0 0 2px var(--result);
  }
  .arrow {
    color: var(--muted);
  }
  .live p {
    margin: 10px 0 0;
    color: var(--muted);
    font-size: 11.5px;
    line-height: 1.5;
  }
  .scroll {
    position: absolute;
    left: 50%;
    bottom: 28px;
    width: 26px;
    height: 42px;
    border: 1.5px solid var(--border-strong);
    border-radius: 99px;
    transform: translateX(-50%);
  }
  .scroll span {
    position: absolute;
    left: 50%;
    top: 8px;
    width: 3px;
    height: 8px;
    border-radius: 99px;
    background: var(--text-2);
    transform: translateX(-50%);
    animation: wheel 1.8s var(--ease) infinite;
  }
  @keyframes ping {
    70% {
      box-shadow: 0 0 0 8px transparent;
    }
    100% {
      box-shadow: 0 0 0 0 transparent;
    }
  }
  @keyframes wheel {
    0% {
      opacity: 0;
      transform: translate(-50%, 0);
    }
    30% {
      opacity: 1;
    }
    100% {
      opacity: 0;
      transform: translate(-50%, 14px);
    }
  }
  @keyframes live-in {
    from {
      opacity: 0;
      transform: translateY(10px);
    }
  }
  /* Tablets & short laptops: place the live query card cleanly in flow below the hero content so
     it never overlaps the actions or telemetry line, aligned flush with .container. */
  @media (max-width: 1220px), (max-height: 760px) {
    .hero {
      align-content: center;
      gap: 28px;
    }
    .placeholder { display: block; height: 128px; }
    .live {
      position: relative;
      right: auto;
      bottom: auto;
      width: min(380px, calc(100% - 48px));
      margin-left: max(24px, calc((100% - var(--content)) / 2));
    }
  }
  @media (max-height: 740px) {
    .scroll {
      display: none;
    }
  }
  @media (max-width: 900px) {
    .live {
      width: min(350px, calc(100% - 40px));
      margin-inline: auto;
    }
    .strip :global(.thumb) { width: clamp(32px, 11vw, 48px); height: clamp(32px, 11vw, 48px); }
    .live p { font-size: 11px; }
    /* On narrow screens the text sits over the graph: veil it more. */
    .shade {
      background: linear-gradient(180deg, color-mix(in srgb, var(--page) 52%, transparent), color-mix(in srgb, var(--page) 84%, transparent) 55%, var(--page));
    }
  }
  /* Phones: comfortable spacing, crisp headline scale, full-width buttons, no overlapping scroll cue. */
  @media (max-width: 640px) {
    .hero {
      min-height: min(86svh, 680px);
      padding: calc(var(--nav-h) + 32px) 0 48px;
    }
    h1 {
      font-size: clamp(32px, 8.8vw, 44px);
      line-height: 1.05;
    }
    .lede {
      margin-top: 18px;
      font-size: 16px;
    }
    .actions {
      margin-top: 26px;
      flex-direction: column;
    }
    .actions .btn {
      width: 100%;
      height: 48px;
    }
    .telemetry {
      min-height: 48px;
      margin-top: 28px;
      align-content: flex-start;
      gap: 6px 14px;
    }
    .scroll {
      display: none;
    }
  }
</style>
