<script lang="ts">
  import Ambient from "./components/Ambient.svelte";
  import Footer from "./components/Footer.svelte";
  import Nav from "./components/Nav.svelte";
  import { engine } from "./lib/engine/engine.svelte";
  import { warmUpEncoders } from "./lib/engine/encoders.svelte";
  import { PAGES, SITE } from "./lib/pages";
  import { router } from "./lib/router.svelte";
  import { sceneController, type SceneMode } from "./lib/scene/scene.svelte";
  import Landing from "./pages/Landing.svelte";

  let stage: HTMLDivElement;

  const modes: Record<string, SceneMode> = { home: "hero", try: "explore", download: "hidden", play: "hidden", cluster: "hidden", benchmarks: "hidden", blog: "hidden", notfound: "hidden" };
  // Route-level code splitting: only the landing page ships in the initial bundle; every other
  // page loads on demand and caches its module promise so repeat visits are instantaneous.
  const cached = <T,>(loader: () => Promise<T>) => {
    let promise: Promise<T> | null = null;
    return () => (promise ??= loader());
  };
  const loadTry = cached(() => import("./pages/Try.svelte"));
  const loadDownload = cached(() => import("./pages/Download.svelte"));
  const loadPlay = cached(() => import("./pages/Play.svelte"));
  const loadCluster = cached(() => import("./pages/Cluster.svelte"));
  const loadBenchmarks = cached(() => import("./pages/Benchmarks.svelte"));
  const loadArticle = cached(() => import("./pages/Article.svelte"));
  const loadNotFound = cached(() => import("./pages/NotFound.svelte"));

  // Pages that show the graph start the engine and the scene; the benchmarks page needs neither.
  $effect(() => {
    const mode = modes[router.route];
    sceneController.setMode(mode);
    if (mode !== "hidden") {
      engine.start();
      sceneController.attach(stage);
    }
    if (router.route === "play") engine.start(); // the game needs the index, not the 3D scene
  });

  // The landing hero and the game are built around the demo photos: they switch back to it (the
  // playground returns to the visitor's own photos when it's opened again).
  $effect(() => {
    if ((router.route === "home" || router.route === "play") && engine.source === "mine") void engine.useDemo();
  });

  // Once the index is ready, warm the CLIP models in the background (not on the benchmarks page,
  // which doesn't use them): the first text or photo search then answers without a download.
  let warmed = false;
  $effect(() => {
    if (warmed || engine.status !== "ready" || router.route === "benchmarks" || router.route === "cluster" || router.route === "blog" || router.route === "download") return;
    warmed = true;
    warmUpEncoders();
  });

  // Nodes appear in the scene as the index is built.
  $effect(() => {
    void engine.layout;
    void engine.built;
    void engine.graph;
    void engine.filter;
    void sceneController.ready;
    sceneController.sync();
  });

  // Per-page title, description, link-preview tags and canonical URL, kept in step with the
  // static HTML the build wrote for each page (src/lib/pages.ts), as the visitor moves between
  // pages. A not-found page points back to the home page.
  const setMeta = (selector: string, value: string) => document.querySelector(selector)?.setAttribute("content", value);
  $effect(() => {
    const page = PAGES[router.route];
    document.title = page.title;
    setMeta('meta[name="description"]', page.description);
    setMeta('meta[property="og:title"]', page.title);
    setMeta('meta[property="og:description"]', page.description);
    setMeta('meta[property="og:url"]', SITE + page.path);
    setMeta('meta[name="twitter:title"]', page.title);
    setMeta('meta[name="twitter:description"]', page.description);
    const canonical = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
    if (canonical) canonical.href = SITE + page.path;
  });
</script>

<div
  class="stage"
  class:hidden={modes[router.route] === "hidden"}
  class:hero={router.route === "home"}
  bind:this={stage}
  aria-hidden={router.route !== "try"}
></div>

{#if modes[router.route] === "hidden"}<Ambient />{/if}

<Nav />

<main id="main" tabindex="-1" class:passthrough={router.route === "try"}>
  {#if router.route === "home"}
    <Landing />
  {:else if router.route === "try"}
    {#await loadTry()}
      <div class="page-pending"></div>
    {:then { default: Try }}
      <Try />
    {/await}
  {:else if router.route === "download"}
    {#await loadDownload()}
      <div class="page-pending"></div>
    {:then { default: Download }}
      <Download />
    {/await}
  {:else if router.route === "play"}
    {#await loadPlay()}
      <div class="page-pending"></div>
    {:then { default: Play }}
      <Play />
    {/await}
  {:else if router.route === "cluster"}
    {#await loadCluster()}
      <div class="page-pending"></div>
    {:then { default: Cluster }}
      <Cluster />
    {/await}
  {:else if router.route === "benchmarks"}
    {#await loadBenchmarks()}
      <div class="page-pending"></div>
    {:then { default: Benchmarks }}
      <Benchmarks />
    {/await}
  {:else if router.route === "blog"}
    {#await loadArticle()}
      <div class="page-pending"></div>
    {:then { default: Article }}
      <Article />
    {/await}
  {:else}
    {#await loadNotFound()}
      <div class="page-pending"></div>
    {:then { default: NotFound }}
      <NotFound />
    {/await}
  {/if}
</main>

{#if router.route !== "try"}
  <Footer />
{/if}

<style>
  /* Holds the footer below the fold while a lazily loaded page arrives. */
  .page-pending {
    min-height: 100vh;
  }
  .stage {
    position: fixed;
    inset: 0;
    z-index: 0;
    opacity: 1;
    transition: opacity 0.6s var(--ease);
  }
  .stage.hidden {
    opacity: 0;
    visibility: hidden;
  }
  /* On the landing page the graph is a backdrop that fades as the story scrolls past the hero. */
  .stage.hero {
    opacity: var(--hero-scene-opacity, 1);
    transition: none;
    /* As tall as the viewport with the phone's address bar hidden, so the bar sliding in and out as
       the page scrolls doesn't resize the canvas (which clears it and rebuilds the bloom buffers). */
    bottom: auto;
    height: 100vh;
    height: 100lvh;
  }
  .stage :global(canvas) {
    display: block;
    width: 100% !important;
    height: 100% !important;
  }
  main {
    position: relative;
    z-index: 1;
    outline: none; /* focused programmatically after navigation, not by the user */
  }
  /* The playground's 3D graph sits behind the page: let pointer and touch input through to it
     everywhere except the page's own panels (which opt back in). */
  main.passthrough {
    pointer-events: none;
  }
</style>
