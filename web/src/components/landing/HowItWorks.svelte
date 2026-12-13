<script lang="ts">
  import { engine } from "../../lib/engine/engine.svelte";
  import { agreement, touched } from "../../lib/engine/trace-analysis";
  import type { Trace } from "../../lib/engine/protocol";
  import { reveal } from "../../lib/reveal";
  import { UNSUPPORTED_BROWSER, wasmSimdSupported } from "../../lib/support";
  import { buildToy, type ToyGraph } from "../../lib/toy/toy";
  import type { ToyRenderer, ToyStage } from "../../lib/toy/toy-renderer";

  const K = 5;
  const DEMO_QUERY: [number, number] = [0.8, 0.24];

  const steps: { title: string; stage: ToyStage }[] = [
    { title: "Every item becomes a point", stage: { tilt: 0, links: 0, focus: null, play: "none", interactive: false } },
    { title: "Link each point to a few neighbours", stage: { tilt: 0, links: 1, focus: 0, play: "none", interactive: false } },
    { title: "Add express lanes", stage: { tilt: 1, links: 0.6, focus: null, play: "none", interactive: false } },
    { title: "Descend greedily", stage: { tilt: 1, links: 0.6, focus: null, play: "descent", interactive: false } },
    { title: "Widen the search at the bottom", stage: { tilt: 1, links: 0.6, focus: null, play: "all", interactive: false } },
    { title: "Your turn", stage: { tilt: 1, links: 0.6, focus: null, play: "all", interactive: true } },
  ];

  // Keep this comparison tied to a single real query, even if the visitor
  // scrolls back to the hero and the automatic demo resumes.
  function photoExample() {
    const { last, source, graph, count, dim } = engine;
    if (source !== "demo" || last?.query.kind !== "id" || !graph) return null;
    const t = last.trace;
    const bottom = t.layer.reduce((n, layer) => n + Number(layer === 0), 0);
    const upper = t.layer.length - bottom;
    const topSize = graph.levels.reduce((n, level) => n + Number(level === graph.maxLevel), 0);
    return {
      id: last.query.id,
      notes: [
        `The live index represents each of its ${count.toLocaleString()} photos with ${dim} numbers. This smaller map uses two.`,
        `The photo index uses M = ${graph.M}. This map uses M = 6 so you can see the individual links.`,
        `The photo graph has ${graph.maxLevel + 1} layers. Just ${topSize} of its ${count.toLocaleString()} photos reach the highest layer.`,
        `The recorded search entered at layer ${t.entryLayer} and made ${upper.toLocaleString()} comparisons above layer zero.`,
        `On layer zero, the search used a beam width of ${last.ef} and recorded ${bottom.toLocaleString()} comparisons.`,
        `The search visited ${touched(t).length.toLocaleString()} distinct photos. It returned ${agreement(t)} of the exact top ${t.results.length}. How close can you get on this map?`,
      ],
    };
  }
  const photo = photoExample();

  let active = $state(0);
  let canvas: HTMLCanvasElement | undefined = $state();
  let section: HTMLElement | undefined = $state();
  let graph = $state.raw<ToyGraph | null>(null);
  let renderer: ToyRenderer | null = null;
  let failed = $state(false);

  let ef = $state(12);
  let flat = $state(false);
  let query = $state<[number, number]>(DEMO_QUERY);
  let trace = $state.raw<Trace | null>(null);
  let revealed = $state(0);

  const count = $derived(graph ? graph.levels.length : 640);
  const perLayer = $derived.by(() => {
    if (!graph) return [];
    const out = new Array(graph.maxLevel + 1).fill(0);
    for (const level of graph.levels) for (let l = 0; l <= level; l++) out[l]++;
    return out;
  });
  const done = $derived(trace !== null && revealed >= trace.layer.length);
  const hits = $derived.by(() => {
    if (!trace) return 0;
    const truth = new Set(trace.exact);
    return Array.from(trace.results).filter((id) => truth.has(id)).length;
  });
  const currentLayer = $derived(trace && revealed > 0 ? trace.layer[revealed - 1] : (trace?.entryLayer ?? 0));

  // This route is loaded only when the visitor opens the walkthrough.
  $effect(() => {
    if (!wasmSimdSupported()) {
      failed = true;
      return;
    }
    let disposed = false;
    let owned: ToyGraph | undefined;
    buildToy().then(g => {
      if (disposed) g.index.delete();
      else graph = owned = g;
    }, () => (failed = true));
    return () => {
      disposed = true;
      owned?.index.delete();
    };
  });

  $effect(() => {
    if (!canvas || !graph) return;
    let disposed = false;
    let instance: ToyRenderer | null = null;
    import("../../lib/toy/toy-renderer").then(({ ToyRenderer }) => {
      if (disposed) return;
      instance = new ToyRenderer(canvas!, graph!);
      instance.onProgress((n) => {
        if (n !== revealed) revealed = n;
      });
      instance.onQuery((x, y) => {
        query = [x, y];
        run(true);
      });
      renderer = instance;
      applyStage();
      run(false);
    });
    return () => {
      disposed = true;
      instance?.destroy();
      renderer = null;
    };
  });

  function focusNode(g: ToyGraph): number {
    let best = 0;
    let bestDistance = Infinity;
    for (let i = 0; i < g.levels.length; i++) {
      const dx = g.points[i * 2] - 0.42;
      const dy = g.points[i * 2 + 1] - 0.5;
      const d = dx * dx + dy * dy;
      if (g.levels[i] === 0 && d < bestDistance) {
        best = i;
        bestDistance = d;
      }
    }
    return best;
  }

  function applyStage() {
    if (!renderer || !graph) return;
    const base = steps[active].stage;
    renderer.setStage({
      ...base,
      focus: base.focus === null ? null : focusNode(graph),
      tilt: base.interactive && flat ? 0 : base.tilt,
    });
  }

  function run(fast: boolean) {
    if (!graph || !renderer) return;
    trace = graph.index.trace(new Float32Array(query), K, Math.max(ef, K));
    renderer.setTrace(query, trace, { restart: true, fast });
  }

  // Scroll position picks the step; the renderer morphs to it and continues any playback.
  $effect(() => {
    void active;
    void flat;
    applyStage();
  });

  // Phones step through the explanation with buttons and swipes (one card under the figure); wider
  // screens scroll through it beside a pinned figure.
  let compact = $state(matchMedia("(max-width: 900px)").matches);
  $effect(() => {
    const query = matchMedia("(max-width: 900px)");
    const change = () => (compact = query.matches);
    query.addEventListener("change", change);
    return () => query.removeEventListener("change", change);
  });
  const go = (step: number) => (active = Math.min(steps.length - 1, Math.max(0, step)));
  let swipeX = 0;
  let swipeY = 0;
  const swipeStart = (event: PointerEvent) => {
    swipeX = event.clientX;
    swipeY = event.clientY;
  };
  const swipeEnd = (event: PointerEvent) => {
    const dx = event.clientX - swipeX;
    if (Math.abs(dx) > 56 && Math.abs(dx) > 1.5 * Math.abs(event.clientY - swipeY)) go(active + (dx < 0 ? 1 : -1));
  };

  let stepEls: HTMLElement[] = $state([]);
  // The active step is the last one whose middle has passed a trigger line: mid-screen on desktop,
  // below the pinned figure on phones. Computed from positions on every scroll (not from crossing
  // events), so jumping straight to a step, e.g. via a link or Page Down, still lands on it.
  $effect(() => {
    if (!section) return;
    let frame = 0;
    const update = () => {
      frame = 0;
      if (compact) return; // the buttons pick the step
      const box = section!.getBoundingClientRect();
      if (box.bottom < 0 || box.top > innerHeight) return;
      const line = innerHeight * (matchMedia("(max-width: 900px)").matches ? 0.8 : 0.62);
      let next = 0;
      stepEls.forEach((el, i) => {
        const r = el?.getBoundingClientRect();
        if (r && r.top + r.height / 2 < line) next = i;
      });
      if (next !== active) active = next;
    };
    const schedule = () => (frame ||= requestAnimationFrame(update));
    addEventListener("scroll", schedule, { passive: true });
    addEventListener("resize", schedule);
    schedule();
    return () => {
      cancelAnimationFrame(frame);
      removeEventListener("scroll", schedule);
      removeEventListener("resize", schedule);
    };
  });

  // Returning to the demo steps replays the demo query from the start.
  let lastActive = 0;
  $effect(() => {
    const step = active;
    if (step === 3 && lastActive < 3 && renderer) {
      query = DEMO_QUERY;
      ef = 12;
      run(false);
    }
    lastActive = step;
  });

  // Keyboard alternative to clicking the map: arrows move the query (shift for bigger steps).
  function onCanvasKey(event: KeyboardEvent) {
    if (active !== 5) return;
    const step = event.shiftKey ? 0.08 : 0.03;
    const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    query = [Math.min(1, Math.max(0, query[0] + move[0])), Math.min(1, Math.max(0, query[1] + move[1]))];
    run(true);
  }

  function onEf(value: number) {
    ef = value;
    run(true);
  }
</script>

<section class="how section" bind:this={section} aria-labelledby="how-title">
  {#snippet comparison(i: number)}
    {#if photo}
      <aside class="trace-note" aria-label={"Photo example, step " + (i + 1)}>
        <span>Photo search · ID {photo.id}</span>
        {photo.notes[i]}
      </aside>
    {/if}
  {/snippet}
  <div class="container">
    <header class="intro" use:reveal>
      <p class="eyebrow">How it works</p>
      <h2 id="how-title" class="section-title">Follow a search, hop by hop.</h2>
      <p class="section-lede">
        Build an HNSW graph with {count} points. Epzero runs in WebAssembly and records each comparison so you can see how the search narrows down the candidates.
      </p>
    </header>

    <div class="scrolly">
      <div class="steps" role="group" aria-label="How HNSW works, step by step" onpointerdown={swipeStart} onpointerup={swipeEnd}>
        <article class="step" class:active={active === 0} bind:this={stepEls[0]} inert={compact && active !== 0}>
          <span class="index num">01</span>
          <h3>{steps[0].title}</h3>
          <p>
            An embedding model turns each photo, sentence or product into a vector, so similar things land close together. Here
            they're 2-D so you can see them; the photos in the playground are 512-D.
          </p>
          <p>
            Search means: given a query, find the nearest points. Comparing against every point is exact but linear, and at a
            billion vectors that's a billion distance computations per query.
          </p>
          {@render comparison(0)}
        </article>

        <article class="step" class:active={active === 1} bind:this={stepEls[1]} inert={compact && active !== 1}>
          <span class="index num">02</span>
          <h3>{steps[1].title}</h3>
          <p>
            Connect every point to a handful of close neighbours (here <code>M = 6</code>). Now you can navigate: from anywhere,
            hop to whichever neighbour is closer to the query, and repeat.
          </p>
          <p>
            Epzero picks links with the paper's diversity heuristic: a neighbour is skipped if an already-linked one is closer to
            it, which keeps bridges between clusters so greedy routing doesn't get stuck.
          </p>
          {@render comparison(1)}
        </article>

        <article class="step" class:active={active === 2} bind:this={stepEls[2]} inert={compact && active !== 2}>
          <span class="index num">03</span>
          <h3>{steps[2].title}</h3>
          <p>
            Hops along short links are slow to cross the map. So each point also gets a random height, with each level
            <code>M</code>× rarer than the one below, like a skip list. Upper layers are sparse, with long links.
          </p>
          <p class="layers num">
            {#each perLayer as n, layer (layer)}
              <span><i style:--c="var(--layer-{layer})"></i>Layer {layer}: {n} {n === 1 ? "point" : "points"}</span>
            {/each}
          </p>
          {@render comparison(2)}
        </article>

        <article class="step" class:active={active === 3} bind:this={stepEls[3]} inert={compact && active !== 3}>
          <span class="index num">04</span>
          <h3>{steps[3].title}</h3>
          <p>
            A search starts at the single entry point on the top layer. It moves to any neighbour closer to the query
            <span class="query-mark" role="img" aria-label="(the diamond)"></span>, and when none is, it drops a layer and continues from
            the same point.
          </p>
          <p>A few long hops cover most of the distance, touching only a few points.</p>
          <p class="name-note">
            That path is where the name comes from: <strong>e</strong>ntry <strong>p</strong>oint to layer <strong>zero</strong>.
          </p>
          {@render comparison(3)}
        </article>

        <article class="step" class:active={active === 4} bind:this={stepEls[4]} inert={compact && active !== 4}>
          <span class="index num">05</span>
          <h3>{steps[4].title}</h3>
          <p>
            On the dense bottom layer, greedy isn't enough. Epzero keeps a beam of the <code>ef</code> best candidates found so
            far, expands the closest unexpanded one, and stops when nothing left can beat the beam.
          </p>
          <p>
            <span class="swatch good"></span>Green rings are the answer. <span class="swatch warn"></span>A dashed amber ring is
            a true neighbour it missed. That's the recall trade-off: a wider beam finds more, at the cost of more work.
          </p>
          {@render comparison(4)}
        </article>

        <article class="step last" class:active={active === 5} bind:this={stepEls[5]} inert={compact && active !== 5}>
          <span class="index num">06</span>
          <h3>{steps[5].title}</h3>
          <p>
            Click anywhere on the map (or focus it and use the arrow keys) to search from there. Narrow the beam until it starts
            missing neighbours.
          </p>
          <div class="controls">
            <label>
              <span>Beam width <code>ef</code></span>
              <input
                type="range"
                min={K}
                max="64"
                value={ef}
                oninput={(e) => onEf(Number((e.currentTarget as HTMLInputElement).value))}
                disabled={!graph}
              />
              <output class="num">{ef}</output>
            </label>
            <div class="toggle" role="group" aria-label="View">
              <button class:on={!flat} onclick={() => (flat = false)}>Layers</button>
              <button class:on={flat} onclick={() => (flat = true)}>Flat</button>
            </div>
          </div>
          {@render comparison(5)}
        </article>
      </div>

      {#if compact}
        <nav class="stepper" aria-label="Explanation steps">
          <button class="btn btn-ghost" onclick={() => go(active - 1)} disabled={active === 0} aria-label="Previous step">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 6l-6 6 6 6" /></svg>
          </button>
          <div class="dots" role="group" aria-label="Step {active + 1} of {steps.length}">
            {#each steps as step, i (step.title)}
              <button class="dot" class:on={i === active} onclick={() => go(i)} aria-label="Step {i + 1}: {step.title}" aria-current={i === active ? "step" : undefined}></button>
            {/each}
          </div>
          <button class="btn btn-primary next" onclick={() => go(active + 1)} disabled={active === steps.length - 1}>
            {active === steps.length - 2 ? "Try it" : "Next"}
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6" /></svg>
          </button>
        </nav>
      {/if}

      <figure class="figure">
        <div class="frame card">
          <div class="progress" aria-hidden="true">{#each steps as step,i (step.title)}<i class:filled={i <= active}></i>{/each}</div>
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <canvas
            bind:this={canvas}
            class:interactive={active === 5}
            tabindex={active === 5 ? 0 : -1}
            onkeydown={onCanvasKey}
            aria-label={active === 5
              ? "Search map: use the arrow keys to move the query and search from there"
              : `An HNSW graph of ${count} points and a search through it`}
          ></canvas>
          {#if !graph}
            <div class="placeholder">
              {failed ? (wasmSimdSupported() ? "The demo couldn't load WebAssembly." : UNSUPPORTED_BROWSER) : "Building the index…"}
            </div>
          {/if}
          <div class="readout num" aria-live="polite">
            {#if trace && active >= 3}
              <span>Layer <b>{currentLayer}</b></span>
              <span><b>{revealed}</b> distance computations</span>
              <span class:dim={!done}>
                {#if done}
                  <b class:good={hits === K} class:warn={hits < K}>{hits}/{K}</b> true neighbours found · compared
                  <b>{((revealed / count) * 100).toFixed(0)}%</b> of points
                {:else}
                  searching…
                {/if}
              </span>
            {:else}
              <span>{count} points</span>
              {#if graph}<span>{graph.maxLevel + 1} layers</span><span><code>M = 6</code></span>{/if}
            {/if}
          </div>
        </div>
      </figure>
    </div>
  </div>
</section>

<style>
  .progress { position: absolute; inset: 0 0 auto; display: flex; gap: 4px; pointer-events: none; }
  .progress i { flex: 1; height: 4px; background: var(--border-strong); transition: background .3s; }
  .progress i.filled { background: var(--accent); }
  .trace-note { margin-top: 20px; padding: 14px 18px; background: var(--accent-wash); border-left: 2px solid var(--accent); color: var(--text); font-size: 14px; line-height: 1.6; }
  .trace-note span { display: block; margin-bottom: 6px; font: 500 12px var(--mono); color: var(--accent-strong); }
  .step:not(.active) .trace-note { border-color: var(--border-strong); background: transparent; color: var(--text-2); }

  .how {
    --layer-0: var(--text-2);
    --layer-1: var(--series-1);
    --layer-2: var(--accent-2);
    --layer-3: var(--series-3);
    --layer-4: var(--series-4);
  }
  .scrolly {
    display: grid;
    grid-template-columns: minmax(0, 420px) minmax(0, 1fr);
    gap: clamp(32px, 5vw, 72px);
    margin-top: 72px;
  }
  .steps {
    display: grid;
  }
  .step {
    min-height: 88vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 24px 0;
  }
  /* Steps other than the current one recede by color, not transparency: the muted color keeps
     WCAG AA contrast (>= 5:1 in both themes), so they stay readable ahead of time. */
  .step :global(*) {
    transition: color 0.5s var(--ease);
  }
  .step:not(.active) h3,
  .step:not(.active) p,
  .step:not(.active) :global(code),
  .step:not(.active) :global(strong) {
    color: var(--muted);
  }
  .step.last {
    min-height: 70vh;
  }
  .index {
    color: var(--accent-strong);
    font: 600 13px var(--mono);
  }
  h3 {
    margin: 10px 0 14px;
    font-size: clamp(24px, 2.6vw, 32px);
  }
  .step p {
    margin: 0 0 12px;
    color: var(--text-2);
    line-height: 1.7;
  }
  /* Where "Epzero" comes from, under the step that shows it. */
  .step p.name-note {
    padding-left: 12px;
    border-left: 2px solid var(--result);
    font-size: 14px;
  }
  .name-note strong {
    color: var(--text);
  }
  .layers {
    display: grid;
    gap: 6px;
    font: 13px var(--mono);
  }
  .layers span {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .layers i {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--c);
  }
  .query-mark {
    display: inline-block;
    width: 10px;
    height: 10px;
    margin: 0 2px;
    border: 2px solid var(--result);
    transform: rotate(45deg);
  }
  .swatch {
    display: inline-block;
    width: 11px;
    height: 11px;
    margin-right: 6px;
    border: 2px solid;
    border-radius: 50%;
    vertical-align: -1px;
  }
  .swatch.good {
    border-color: var(--good);
  }
  .swatch.warn {
    border-color: var(--warn);
    border-style: dashed;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    margin-top: 8px;
  }
  .controls label {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--text-2);
    font-size: 14px;
  }
  .controls input {
    width: 150px;
    accent-color: var(--accent);
  }
  .controls output {
    min-width: 24px;
    font: 14px var(--mono);
    color: var(--text);
  }
  .toggle {
    display: flex;
    padding: 3px;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .toggle button {
    padding: 5px 12px;
    border: 0;
    border-radius: 7px;
    background: transparent;
    color: var(--muted);
    font-size: 13px;
    cursor: pointer;
  }
  .toggle button.on {
    background: var(--surface-3);
    color: var(--text);
  }
  .figure {
    position: sticky;
    top: calc(var(--nav-h) + max(58px, (100vh - var(--nav-h) - min(76vh, 680px)) / 2));
    height: min(76vh, 680px);
    margin: 0;
  }
  .frame {
    position: relative;
    height: 100%;
    overflow: hidden;
    background: color-mix(in srgb, var(--surface-solid) 70%, transparent);
  }
  canvas {
    display: block;
    width: 100%;
    height: calc(100% - 44px);
  }
  canvas:focus-visible {
    outline-offset: -3px; /* inside the frame, which clips overflow */
  }
  canvas.interactive {
    cursor: crosshair;
  }
  .placeholder {
    position: absolute;
    inset: 0;
    display: grid;
    place-items: center;
    padding: 24px;
    color: var(--muted);
    font: 13px var(--mono);
    line-height: 1.6;
    text-align: center;
  }
  .readout {
    position: absolute;
    inset: auto 0 0 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px 20px;
    min-height: 44px;
    padding: 10px 18px;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font: 12.5px var(--mono);
  }
  .readout b {
    color: var(--text);
    font-weight: 600;
  }
  .readout b.good {
    color: var(--good);
  }
  .readout b.warn {
    color: var(--warn);
  }
  .dim {
    color: var(--muted); /* already the muted color: no opacity on top, to keep contrast */
  }
  /* Phones: the figure on top, then one step at a time in a card (all steps share one grid cell,
     so the card keeps the tallest step's height and nothing jumps), with Back/Next and dots. No
     pinning: on a narrow screen a pinned figure covers the very text that explains it. */
  @media (max-width: 900px) {
    .scrolly {
      display: flex;
      flex-direction: column;
      gap: 14px;
      margin-top: 32px;
    }
    /* Graph, then the controls, then the step: tapping Next changes the graph right above the
       thumb, and graph and controls fit one screen with room for the text. */
    .figure {
      order: -2;
      position: relative;
      top: auto;
      height: min(42vh, 380px);
      min-height: 280px;
    }
    .stepper {
      order: -1;
    }
    .frame {
      background: var(--surface-solid);
    }
    .steps {
      display: grid;
      touch-action: pan-y; /* vertical scrolling stays native; horizontal swipes change the step */
    }
    .step,
    .step.last {
      grid-area: 1 / 1;
      min-height: 0;
      justify-content: flex-start;
      padding: 20px;
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--surface-solid);
      opacity: 0;
      visibility: hidden;
      transform: translateX(12px);
      transition:
        opacity 0.3s var(--ease),
        transform 0.3s var(--ease),
        visibility 0.3s;
    }
    .step.active {
      opacity: 1;
      visibility: visible;
      transform: none;
    }
    .step:not(.active) h3,
    .step:not(.active) p {
      color: inherit;
    }
    h3 {
      margin: 8px 0 10px;
      font-size: 22px;
    }
    .step p {
      font-size: 15px;
      line-height: 1.6;
    }
    .stepper {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .stepper .btn {
      height: 44px;
      min-width: 44px;
      padding: 0 14px;
      font-size: 15px;
    }
    .stepper svg {
      width: 18px;
      height: 18px;
      fill: none;
      stroke: currentColor;
      stroke-width: 2.2;
      stroke-linecap: round;
      stroke-linejoin: round;
    }
    .dots {
      display: flex;
      gap: 2px;
    }
    .dot {
      width: 28px;
      height: 44px; /* a full tap target around a small dot */
      padding: 0;
      border: 0;
      background: none;
      cursor: pointer;
    }
    .dot::before {
      content: "";
      display: block;
      width: 8px;
      height: 8px;
      margin: auto;
      border-radius: 99px;
      background: var(--border-strong);
      transition:
        width 0.3s var(--ease),
        background 0.3s;
    }
    .dot.on::before {
      width: 20px;
      background: var(--accent);
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .step {
      transition: none;
    }
  }
</style>
