<script lang="ts">
  import { FREE_LOOK_TOGGLE, freeLook, setFreeLook } from "../lib/free-look.svelte";
  import { tick, untrack } from "svelte";
  import { router, type Route } from "../lib/router.svelte";
  import { isDark, toggleTheme } from "../lib/theme";
  import Logo from "./Logo.svelte";

  const PAGES: [Route, string][] = [
    ["try", "Try it"],
    ["play", "Play"],
    ["cluster", "Cluster"],
    ["benchmarks", "Benchmarks"],
    ["blog", "Blog"],
  ];

  let scrolled = $state(false);
  let dark = $state(isDark());

  // The active tab's highlight is one pill that glides to the new tab on navigation.
  let links: HTMLElement | undefined = $state();
  let pill = $state({ x: 0, w: 0, on: false });
  $effect(() => {
    void router.route;
    if (!links) return;
    const place = () => {
      const active = links!.querySelector<HTMLElement>('[aria-current="page"]');
      // Without an active tab the pill fades out where it is (read untracked: this effect writes it).
      pill = active ? { x: active.offsetLeft, w: active.offsetWidth, on: true } : { ...untrack(() => pill), on: false };
    };
    // The observer's first callback places the pill after layout: measuring here, while the page
    // is still being built, would force the browser to lay out the whole page early.
    const observer = new ResizeObserver(place); // first layout, fonts loading, breakpoints
    observer.observe(links);
    return () => observer.disconnect();
  });

  $effect(() => {
    const onScroll = () => (scrolled = scrollY > 12);
    // Not synchronously: reading scrollY mid-mount forced a layout of the whole page (measured: 1.8 s
    // of a phone-speed CPU on the 12,000 px home page).
    const first = requestAnimationFrame(onScroll);
    addEventListener("scroll", onScroll, { passive: true });
    return () => {
      cancelAnimationFrame(first);
      removeEventListener("scroll", onScroll);
    };
  });

  function theme() {
    toggleTheme();
    dark = isDark();
  }

  // Phones: the pages live in a menu behind the top-right button.
  let menuOpen = $state(false);
  let menuButton: HTMLButtonElement | undefined = $state();
  let menu: HTMLElement | undefined = $state();
  async function openMenu() {
    menuOpen = true;
    await tick();
    menu?.querySelector<HTMLElement>("a")?.focus();
  }
  function closeMenu(returnFocus = false) {
    menuOpen = false;
    if (returnFocus) menuButton?.focus();
  }
  // A page change closes it (the link was followed), and so does growing past the phone layout.
  $effect(() => {
    void router.route;
    untrack(() => closeMenu());
  });
  $effect(() => {
    if (!menuOpen) return;
    const wide = matchMedia("(min-width: 861px)");
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && closeMenu(true);
    const onWide = () => wide.matches && closeMenu();
    addEventListener("keydown", onKey);
    wide.addEventListener("change", onWide);
    return () => {
      removeEventListener("keydown", onKey);
      wide.removeEventListener("change", onWide);
    };
  });
</script>

<header class="nav" class:scrolled class:overlay={router.route === "try"} class:open={menuOpen}>
  <div class="inner">
    <a class="brand" href={router.href("home")} aria-label="Epzero, home">
      <Logo size={24} />
      <span>Epzero</span>
    </a>
    <nav class="tabs" aria-label="Main" bind:this={links}>
      <span class="pill" class:on={pill.on} style:transform="translateX({pill.x}px)" style:width="{pill.w}px" aria-hidden="true"></span>
      {#each PAGES as [route, label] (route)}
        <a href={router.href(route)} class="link" aria-current={router.route === route ? "page" : undefined}>{label}</a>
      {/each}
    </nav>
    <div class="right">
      {#if router.route === "try" && freeLook.on}
        <!-- Free look hides everything on the playground but this bar, so the way back lives here. -->
        <button
          id={FREE_LOOK_TOGGLE}
          class="look on"
          type="button"
          onclick={() => setFreeLook(false)}
          aria-label="Show the panels"
          title="Show the panels again (H or Esc)"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5h16v14H4zM10 5v14" /></svg>
          <span>Show panels</span>
        </button>
      {/if}
      <button class="icon" type="button" onclick={theme} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}>
        {#if dark}
          <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4.2" /><path d="M12 2.5v2.2M12 19.3v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6" /></svg>
        {:else}
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 14.3A8.5 8.5 0 0 1 9.7 3.5a8.5 8.5 0 1 0 10.8 10.8Z" /></svg>
        {/if}
      </button>
      <a
        class="icon gh"
        href="https://github.com/Lazeeez/Epzero"
        target="_blank"
        rel="noopener noreferrer"
        aria-label="Epzero on GitHub"
        title="Source on GitHub"
      >
        <svg viewBox="0 0 24 24" aria-hidden="true" class="fill"><path d="M12 2C6.48 2 2 6.58 2 12.26c0 4.53 2.87 8.37 6.84 9.73.5.09.68-.22.68-.49 0-.24-.01-.88-.01-1.73-2.78.62-3.37-1.37-3.37-1.37-.45-1.18-1.11-1.49-1.11-1.49-.91-.64.07-.63.07-.63 1 .07 1.53 1.05 1.53 1.05.9 1.57 2.35 1.12 2.92.86.09-.67.35-1.12.63-1.38-2.22-.26-4.56-1.14-4.56-5.07 0-1.12.39-2.03 1.03-2.75-.1-.26-.45-1.3.1-2.71 0 0 .84-.28 2.75 1.05A9.38 9.38 0 0 1 12 6.84c.85 0 1.71.12 2.51.35 1.91-1.33 2.75-1.05 2.75-1.05.55 1.41.2 2.45.1 2.71.64.72 1.03 1.63 1.03 2.75 0 3.94-2.34 4.81-4.57 5.06.36.32.68.94.68 1.9 0 1.37-.01 2.48-.01 2.82 0 .27.18.59.69.49A10.02 10.02 0 0 0 22 12.26C22 6.58 17.52 2 12 2Z" /></svg>
      </a>
      <!-- The product, one click from every page: pip install and the integrations. -->
      <a class="cta" href={router.href("download")} aria-current={router.route === "download" ? "page" : undefined}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11M7 10l5 5 5-5M5 19h14" /></svg>
        Download
      </a>
      <button
        class="icon menu-button"
        type="button"
        bind:this={menuButton}
        onclick={() => (menuOpen ? closeMenu() : openMenu())}
        aria-label={menuOpen ? "Close the menu" : "Open the menu"}
        aria-expanded={menuOpen}
        aria-controls="site-menu"
      >
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path class="bar top" d="M4 7h16" />
          <path class="bar middle" d="M4 12h16" />
          <path class="bar bottom" d="M4 17h16" />
        </svg>
      </button>
    </div>
  </div>
</header>

{#if menuOpen}
  <!-- A tap anywhere outside the menu closes it. -->
  <button class="scrim" type="button" tabindex="-1" aria-hidden="true" onclick={() => closeMenu()}></button>
  <nav id="site-menu" class="menu card" aria-label="Menu" bind:this={menu}>
    {#each PAGES as [route, label] (route)}
      <a href={router.href(route)} aria-current={router.route === route ? "page" : undefined}>
        {label}
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6" /></svg>
      </a>
    {/each}
    <a href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">
      GitHub
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 17L17 7M9 7h8v8" /></svg>
    </a>
    <a class="menu-cta" href={router.href("download")} aria-current={router.route === "download" ? "page" : undefined}>
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11M7 10l5 5 5-5M5 19h14" /></svg>
      Download Epzero
    </a>
  </nav>
{/if}

<style>
  .nav {
    position: fixed;
    inset: 0 0 auto 0;
    z-index: 50;
    height: var(--nav-h);
    padding-inline: env(safe-area-inset-left, 0px) env(safe-area-inset-right, 0px); /* landscape notches */
    transition: background 0.3s, border-color 0.3s, backdrop-filter 0.3s;
    border-bottom: 1px solid transparent;
  }
  .nav.scrolled,
  .nav.overlay,
  .nav.open {
    background: var(--glass);
    border-bottom-color: var(--border);
    backdrop-filter: blur(16px) saturate(1.4);
  }
  .inner {
    display: flex;
    align-items: center;
    gap: 24px;
    width: min(var(--content), 100% - 48px);
    height: 100%;
    margin-inline: auto;
  }
  .overlay .inner {
    width: calc(100% - 48px);
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    color: var(--text);
    font-weight: 650;
    font-size: 17px;
    letter-spacing: -0.02em;
  }
  .tabs {
    position: relative;
    display: flex;
    gap: 4px;
    margin-left: 12px;
  }
  .link {
    position: relative; /* above the pill */
    padding: 7px 12px;
    white-space: nowrap;
    border-radius: 9px;
    color: var(--text-2);
    font-size: 14.5px;
    transition: color 0.2s, background 0.2s;
  }
  .link:hover {
    color: var(--text);
    background: var(--surface);
  }
  .link[aria-current="page"] {
    color: var(--text);
  }
  .link[aria-current="page"]:hover {
    background: none;
  }
  .pill {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 0;
    border-radius: 9px;
    background: var(--surface);
    box-shadow: inset 0 0 0 1px var(--border-strong), 0 6px 20px -10px var(--accent-glow);
    opacity: 0;
    transition:
      transform 0.45s var(--ease),
      width 0.45s var(--ease),
      opacity 0.3s;
    pointer-events: none;
  }
  .pill.on {
    opacity: 1;
  }
  .right {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-left: auto;
  }
  .icon {
    display: grid;
    place-items: center;
    width: 36px;
    height: 36px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    color: var(--text-2);
    cursor: pointer;
    transition: color 0.2s, border-color 0.2s;
  }
  .icon:hover {
    color: var(--text);
    border-color: var(--border-strong);
  }
  .icon svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
  }
  .icon svg.fill {
    fill: currentColor;
    stroke: none;
  }
  .look {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    height: 36px;
    padding: 0 12px 0 10px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    color: var(--text-2);
    font: 550 13.5px var(--font);
    white-space: nowrap;
    cursor: pointer;
    transition:
      color 0.2s,
      border-color 0.2s,
      background 0.2s;
  }
  .look:hover {
    color: var(--text);
    border-color: var(--border-strong);
  }
  /* While everything else is hidden, the way back is the one bright thing in the bar. */
  .look.on {
    border-color: var(--accent);
    background: var(--accent-wash);
    color: var(--accent-strong);
  }
  .look svg {
    width: 16px;
    height: 16px;
    fill: none;
    stroke: currentColor;
    stroke-width: 2;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  .cta {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 36px;
    padding: 0 14px;
    border-radius: 10px;
    background: var(--text);
    color: var(--page);
    font-size: 14px;
    font-weight: 600;
    transition: transform 0.2s var(--ease);
  }
  .cta:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 24px -8px var(--accent-glow);
  }
  .cta svg {
    width: 16px;
    height: 16px;
    fill: none;
    stroke: currentColor;
    stroke-width: 2.2;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  /* On the download page itself: the accent, as the active tab is marked. */
  .cta[aria-current="page"] {
    background: linear-gradient(90deg, var(--accent-strong), var(--accent-2));
    color: var(--page); /* dark text on the dark theme's light accents */
  }
  :global(:root[data-theme="light"]) .cta[aria-current="page"] {
    color: #fff; /* and light text on the light theme's deep ones */
  }
  .menu .menu-cta svg {
    width: 18px;
    height: 18px;
    fill: none;
    stroke: currentColor;
    stroke-width: 2.2;
    stroke-linecap: round;
    stroke-linejoin: round;
  }

  /* The menu button and its menu exist on phones only. */
  .menu-button {
    display: none;
  }
  .menu-button .bar {
    transform-box: fill-box;
    transform-origin: center;
    transition:
      transform 0.3s var(--ease),
      opacity 0.2s;
  }
  .open .menu-button .top {
    transform: translateY(5px) rotate(45deg);
  }
  .open .menu-button .middle {
    opacity: 0;
  }
  .open .menu-button .bottom {
    transform: translateY(-5px) rotate(-45deg);
  }
  .open .menu-button {
    border-color: var(--border-strong);
    color: var(--text);
  }
  .scrim {
    position: fixed;
    inset: 0;
    z-index: 48;
    border: 0;
    background: rgba(0, 0, 0, 0.48);
    backdrop-filter: blur(4px);
    animation: fade 0.2s var(--ease);
  }
  .menu {
    position: fixed;
    z-index: 49;
    top: calc(var(--nav-h) + 10px);
    right: max(16px, env(safe-area-inset-right, 0px));
    width: min(320px, calc(100% - 32px));
    display: grid;
    gap: 4px;
    padding: 10px;
    background: var(--surface-solid);
    transform-origin: top right;
    animation: drop 0.25s var(--ease);
  }
  .menu a {
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 48px; /* a comfortable tap target */
    padding: 0 14px;
    border-radius: 10px;
    color: var(--text-2);
    font-size: 16px;
    font-weight: 500;
  }
  .menu a:hover,
  .menu a:focus-visible {
    background: var(--surface-2);
    color: var(--text);
  }
  .menu a[aria-current="page"] {
    background: var(--surface-3);
    color: var(--text);
  }
  .menu svg {
    width: 16px;
    height: 16px;
    fill: none;
    stroke: var(--muted);
    stroke-width: 2;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  .menu a[aria-current="page"] svg {
    stroke: var(--accent-strong);
  }
  .menu .menu-cta {
    justify-content: center;
    gap: 6px;
    margin-top: 6px;
    background: var(--text);
    color: var(--page);
    font-size: 15px;
    font-weight: 600;
  }
  .menu .menu-cta:hover,
  .menu .menu-cta:focus-visible {
    background: var(--text);
    color: var(--page);
  }
  @keyframes drop {
    from {
      opacity: 0;
      transform: translateY(-6px) scale(0.97);
    }
  }
  @keyframes fade {
    from {
      opacity: 0;
    }
  }

  @media (max-width: 1020px) {
    .inner {
      gap: 14px;
    }
    .tabs {
      margin-left: 4px;
    }
    .link {
      padding: 7px 9px;
      font-size: 14px;
    }
  }
  @media (max-width: 860px) {
    .tabs,
    .cta,
    .gh {
      display: none;
    }
    .menu-button {
      display: grid;
    }
    .icon {
      width: 40px;
      height: 40px;
    }
    .inner,
    .overlay .inner {
      width: calc(100% - 36px);
      gap: 12px;
    }
    /* Narrow bars: the free-look toggle is just its icon, and while it's on it takes the theme
       toggle's place. */
    .look {
      width: 40px;
      height: 40px;
      padding: 0;
      justify-content: center;
    }
    .look span {
      display: none;
    }
    .look.on + .icon {
      display: none;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .menu,
    .scrim {
      animation: none;
    }
  }
</style>
