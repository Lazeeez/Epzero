<script lang="ts">
  import Ambient from "./components/Ambient.svelte";
  import Footer from "./components/Footer.svelte";
  import Nav from "./components/Nav.svelte";
  import Preview from "./components/try/Preview.svelte";
  import { PAGES, SITE } from "./lib/pages";
  import { router } from "./lib/router.svelte";
  import Landing from "./pages/Landing.svelte";

  let stage = $state<HTMLDivElement>();

  let optedIn = $state(false);
  const exploring = $derived(router.route === "try" && optedIn);

  const loadTry = () => import("./pages/Try.svelte");
  const pages = {
    download: () => import("./pages/Download.svelte"),
    play: () => import("./pages/Play.svelte"),
    cluster: () => import("./pages/Cluster.svelte"),
    benchmarks: () => import("./pages/Benchmarks.svelte"),
    blog: () => import("./pages/Article.svelte"),
    notfound: () => import("./pages/NotFound.svelte"),
  };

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

<div class="stage" class:hidden={!exploring && router.route !== "home"} class:hero={router.route === "home"} bind:this={stage} aria-hidden={!exploring}></div>
{#if !exploring && router.route !== "home"}<Ambient />{/if}

<Nav />

{#snippet unavailable()}
  <div class="container page-pending" role="alert">
    <h1>This page couldn't load.</h1>
    <p>Check your connection and try again.</p>
    <button class="btn btn-primary" onclick={() => location.reload()}>Reload page</button>
    <a href={router.href("home")}>Back to Epzero</a>
  </div>
{/snippet}

<main id="main" tabindex="-1" class:passthrough={exploring}>
  {#if router.route === "home"}
    <Landing />
  {:else if router.route === "try" && !optedIn}
    <Preview launch={() => { optedIn = true; window.scrollTo(0, 0); }} />
  {:else if router.route === "try"}
    {#await loadTry()}
      <div class="page-pending" role="status">Opening the playground…</div>
    {:then { default: Try }}
      {#if stage}<Try {stage} />{/if}
    {:catch}
      {@render unavailable()}
    {/await}
  {:else}
    {#await pages[router.route]()}
      <div class="page-pending" role="status">Loading page…</div>
    {:then { default: Page }}
      <Page />
    {:catch}
      {@render unavailable()}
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
    padding-top: 30vh;
    text-align: center;
    pointer-events: auto;
  }
  .page-pending a { margin-inline: 1rem; }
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
  @media (min-width: 1000px) {
    .stage.hero {
      transform: translateX(min(13vw, 220px));
      mask-image: linear-gradient(90deg, transparent, black 30%);
    }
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
