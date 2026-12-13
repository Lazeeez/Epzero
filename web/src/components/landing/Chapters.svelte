<script lang="ts">
  import { onMount } from "svelte";
  import { router } from "../../lib/router.svelte";

  const chapters = [
    ["uses", "Use cases"], ["how", "How it works"], ["evidence", "Performance"],
    ["start", "Get started"], ["pro", "Pro"], ["architecture", "Deployment"], ["contribute", "Contribute"],
  ];
  let active = $state(0);
  let nav: HTMLElement;
  onMount(() => {
    const sections = chapters.map(([id]) => document.getElementById(id)!);
    let frame = 0;
    function update() {
      frame = 0;
      const line = Math.max(155, innerHeight * .32);
      active = Math.max(0, sections.filter(el => el.getBoundingClientRect().top <= line).length - 1);
    }
    const schedule = () => { frame ||= requestAnimationFrame(update); };
    // Only observe page position while the chapter strip is in view.
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        schedule();
        window.addEventListener("scroll", schedule, { passive: true });
      } else window.removeEventListener("scroll", schedule);
    });
    observer.observe(nav);
    window.addEventListener("resize", schedule);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      cancelAnimationFrame(frame);
    };
  });
</script>

<nav bind:this={nav} aria-label="Product tour">
  <div class="container">
    <a class="top" href="#intro" aria-label="Back to introduction">Epzero <span>↑</span></a>
    <div class="links">
      {#each chapters as [id, title], i}
        <a href={"#" + id} aria-current={i === active ? "location" : undefined}>{title}</a>
      {/each}
    </div>
    <select aria-label="Jump to chapter" value={active} onchange={e => router.go("home", "#" + chapters[Number(e.currentTarget.value)][0])}>
      {#each chapters as [,title],i}<option value={i}>0{i+1} / {title}</option>{/each}
    </select>
    <span class="count">0{active+1} / 0{chapters.length}</span>
  </div>
  <i style:transform={"scaleX("+(active+1)/chapters.length+")"}></i>
</nav>

<style>
  nav { position: sticky; top: var(--nav-h); z-index: 5; background: var(--overlay-fill); border-block: 1px solid var(--border); }
  .container,.links { display: flex; align-items: center; justify-content: space-between; gap: clamp(12px,2vw,32px); }
  a { font-size: 13px; font-weight: 500; color: var(--text-2); line-height: 48px; }
  .top { font-weight: 650; font-size: 16px; color: var(--text); }
  a[aria-current],a:hover,.top span { color: var(--accent-strong); }
  .count { font: 12px var(--mono); color: var(--text-2); }
  i { position: absolute; inset: auto 0 -1px; height: 2px; background: linear-gradient(90deg,var(--accent),var(--accent-2)); transform-origin: left; transition: transform .35s var(--ease); }
  select { display: none; }
  @media(max-width: 925px) {
    .links,.count { display: none; }
    select { display: block; min-height: 44px; background: var(--surface-solid); border: none; font: 500 14px var(--font); color: var(--text); }
  }
</style>
