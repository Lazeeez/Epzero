<script lang="ts">
  import Architecture from "../components/landing/Architecture.svelte";
  import Engineering from "../components/landing/Engineering.svelte";
  import Hero from "../components/landing/Hero.svelte";
  import Chapters from "../components/landing/Chapters.svelte";
  import UseCases from "../components/landing/UseCases.svelte";
  import Contribute from "../components/landing/Contribute.svelte";
  import Problem from "../components/landing/Problem.svelte";
  import Product from "../components/landing/Product.svelte";
  import ProPreview from "../components/landing/ProPreview.svelte";
  import { engine } from "../lib/engine/engine.svelte";
  import { reveal } from "../lib/reveal";
  import { router } from "../lib/router.svelte";
  let walkthrough = $state(false);
</script>

<Hero />
<Chapters />
<UseCases />
<div id="how">
  <Problem />
  {#if walkthrough}
    {#await import("../components/landing/HowItWorks.svelte")}
      <p class="container" role="status">Loading walkthrough…</p>
    {:then { default: HowItWorks }}
      <HowItWorks />
    {:catch}
      <p class="container" role="alert">Couldn’t load the walkthrough. Check your connection and reload.</p>
    {/await}
  {:else}
    <section class="container guide">
      <div class="actions">
        <button class="btn btn-primary" onclick={() => walkthrough = true}>Start walkthrough →</button>
        <a class="btn btn-ghost" href={router.href("benchmarks", "#lab")}>Benchmark your own vectors</a>
      </div>
    </section>
  {/if}
</div>
<Engineering />
<Product />
<ProPreview />
<Architecture />
<Contribute />

<section class="cta section" aria-labelledby="cta-title">
  <div class="glow" aria-hidden="true"></div>
  <div class="container" use:reveal>
    <h2 id="cta-title" class="section-title">Now search {engine.count ? engine.count.toLocaleString() : "29,825"} photos yourself.</h2>
    <p class="section-lede">
      Describe something, drop in a photo or point your camera. Then step through the search hop by hop, or race it against an
      exact scan.
    </p>
    <div class="actions">
      <a class="btn btn-primary" href={router.href("try")}>Open the playground <span aria-hidden="true">→</span></a>
      <a class="btn btn-ghost" href={router.href("download")}>Download</a>
      <a class="btn btn-ghost" href={router.href("benchmarks")}>See the benchmarks</a>
    </div>
  </div>
</section>

<style>
  :global(main > nav[aria-label="Product tour"] ~ .section), #how {
    scroll-margin-top: calc(var(--nav-h) + 50px);
    padding-block: clamp(44px, 6vw, 88px);
  }
  #how { padding: 0; }
  #how :global(.problem) { padding-top: clamp(44px, 6vw, 88px); }
  .guide { padding-bottom: clamp(42px,6vw,84px); }
  .guide .actions { margin: 0; }
  .cta {
    overflow: hidden;
    text-align: center;
  }
  .cta .section-title,
  .cta .section-lede {
    margin-inline: auto;
  }
  .glow {
    position: absolute;
    left: 50%;
    top: 50%;
    width: min(900px, 120vw);
    aspect-ratio: 2;
    border-radius: 50%;
    background: radial-gradient(closest-side, var(--accent-glow), transparent);
    opacity: 0.55;
    filter: blur(20px);
    transform: translate(-50%, -50%);
    pointer-events: none;
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 12px;
    margin-top: 32px;
  }
  .actions .btn {
    height: 50px;
    padding: 0 24px;
  }
  @media (max-width: 560px) {
    .actions {
      flex-direction: column;
      align-items: stretch;
    }
    .actions .btn {
      width: 100%;
    }
  }
</style>
