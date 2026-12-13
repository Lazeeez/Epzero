<script lang="ts">
  import { router } from "../lib/router.svelte";
  import Logo from "./Logo.svelte";
</script>

<footer class="footer">
  <div class="container inner">
    <div class="about">
      <a class="brand" href={router.href("home")}><Logo size={20} /><span>Epzero</span></a>
      <p>An HNSW vector database written from scratch in C++20, compiled to WebAssembly for this site. Searches run on your device. Flickr serves the photos and Cloudflare provides page analytics.</p>
    </div>
    <nav class="cols" aria-label="Footer">
      <div class="col">
        <span class="heading">Explore</span>
        <a href={router.href("home")}>Home</a>
        <a href={router.href("try")}>Try it</a>
        <a href={router.href("play")}>Play</a>
        <a href={router.href("cluster")}>Cluster</a>
      </div>
      <div class="col">
        <span class="heading">Product</span>
        <a href={router.href("download")}>Download</a>
        <a href={router.href("benchmarks")}>Benchmarks</a>
        <a href={router.href("blog")}>Blog</a>
        <a href={router.href("benchmarks", "#advisor")}>Workload advisor</a>
        <a href={router.href("home", "#pro")}>Epzero Pro</a>
      </div>
      <div class="col">
        <span class="heading">Source</span>
        <a href={router.href("home", "#contribute")}>Contribute to OSS</a>
        <a href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
        <a href="https://pypi.org/project/epzero/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
        <a href="https://github.com/Lazeeez/Epzero/blob/main/docs/performance.md" target="_blank" rel="noopener noreferrer">Benchmark log ↗</a>
        <a href="mailto:licensing@epzero.dev?subject=Epzero%20Pro%20License">Pro licensing</a>
      </div>
    </nav>
    <p class="credits">
      MIT licensed open-source core · Photos: <a href="https://storage.googleapis.com/openimages/web/index.html" target="_blank" rel="noopener noreferrer">Open Images</a>, CC BY 2.0 via Flickr
      (authors credited on each photo) · Labels CC BY 4.0
    </p>
  </div>
</footer>

<style>
  .footer {
    position: relative;
    z-index: 1;
    border-top: 1px solid var(--border);
    background: var(--page);
  }
  .inner {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) auto;
    align-items: start;
    gap: 28px 56px;
    padding: 48px 0 40px;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    color: var(--text);
    font-weight: 650;
  }
  .about p {
    max-width: 440px;
    margin: 12px 0 0;
    color: var(--text-2);
    font-size: 14px;
    line-height: 1.6;
  }
  .cols {
    display: grid;
    grid-template-columns: repeat(3, minmax(105px, auto));
    gap: 24px 36px;
  }
  .col {
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 14px;
  }
  .heading {
    margin-bottom: 2px;
    color: var(--muted);
    font: 600 11.5px var(--mono);
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  .col a {
    color: var(--text-2);
    white-space: nowrap;
  }
  .col a:hover {
    color: var(--text);
  }
  .credits {
    grid-column: 1 / -1;
    margin: 0;
    padding-top: 24px;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.6;
  }
  .credits a {
    color: var(--text-2);
  }
  @media (max-width: 820px) {
    .inner {
      grid-template-columns: 1fr;
      padding: 36px 0 32px;
      gap: 28px;
    }
    .cols {
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 20px;
    }
  }
  @media (max-width: 480px) {
    .cols {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 20px 16px;
    }
  }
</style>
