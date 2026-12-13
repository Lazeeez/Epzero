<script lang="ts">
  import BenchmarkNote from "../components/BenchmarkNote.svelte";
  import PayloadCalculator from "../components/PayloadCalculator.svelte";
  import article from "virtual:article";
  import { router } from "../lib/router.svelte";

  // The engineering write-up, from docs/blog (converted at build time: see scripts/article.ts).
  const parts = article.html.split("<!-- payload-calculator -->");
  const minutes = Math.max(1, Math.round(article.words / 230));
</script>

<article class="article container" aria-labelledby="article-title">
  <nav aria-label="Engineering library">
    <a href="#article-title">Memory and recall</a>
    <a href="#build-variation">Build variation</a>
    <a href="#reproduce">Reproduce results</a>
    <a href={router.href("home","#contribute")}>Contribute ↗</a>
  </nav>
  <header>
    <p class="eyebrow">Engineering notes</p>
    <h1 id="article-title">{article.title}</h1>
    <p class="lede">{article.subtitle}</p>
    <p class="byline">
      <span>{minutes} min read</span>
      <span aria-hidden="true">·</span>
      <a href="https://github.com/Lazeeez/Epzero/blob/main/docs/blog/vector-search-is-a-memory-problem.md" target="_blank" rel="noopener noreferrer">
        Source on GitHub <span aria-hidden="true">↗</span>
      </a>
      <span aria-hidden="true">·</span>
      <a href={router.href("benchmarks")}>
        CPU benchmarks <span aria-hidden="true">→</span>
      </a>
    </p>
  </header>

  <div class="prose">
    <!-- Converted from the repository's Markdown at build time; no user input reaches it. -->
    {@html parts[0]}
    {#if parts.length === 2}
      <PayloadCalculator />
      {@html parts[1]}
    {/if}
  </div>

  <BenchmarkNote />

  <aside class="next card" aria-label="Try it">
    <div>
      <strong>See the engine run</strong>
      <p>Search the photo collection in your browser, inspect the source, or benchmark your own embeddings.</p>
    </div>
    <div class="actions">
      <a class="btn btn-primary" href={router.href("try")}>Search photos</a>
      <a class="btn btn-ghost" href={router.href("benchmarks", "#lab")}>Benchmark your data</a>
      <a class="btn btn-ghost" href="https://github.com/Lazeeez/Epzero" target="_blank" rel="noopener noreferrer">GitHub source ↗</a>
      <a class="btn btn-ghost" href={router.href("home","#contribute")}>Contribute to OSS</a>
    </div>
  </aside>
</article>

<style>
  nav { display: flex; flex-wrap: wrap; gap: 12px 20px; margin-bottom: 38px; border-bottom: 1px solid var(--border-strong); padding-bottom: 18px; }
  nav a { color: var(--accent-strong); font-size: 14px; font-weight: 540; }
  nav a:hover { text-decoration: underline; text-underline-offset: 4px; }
  .article {
    max-width: 760px;
    padding-top: calc(var(--nav-h) + 72px);
    padding-bottom: 96px;
  }
  header {
    margin-bottom: 40px;
  }
  h1 {
    margin: 0;
    font-size: clamp(34px, 5vw, 52px);
    letter-spacing: -0.035em;
    line-height: 1.06;
    text-wrap: balance;
  }
  .lede {
    margin: 18px 0 0;
    color: var(--text-2);
    font-size: 19px;
    line-height: 1.5;
    text-wrap: pretty;
  }
  .byline {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 10px;
    margin: 16px 0 0;
    color: var(--muted);
    font: 13px var(--mono);
  }
  .byline a {
    color: var(--accent-strong);
  }
  .prose {
    color: var(--text-2);
    font-size: 17px;
    line-height: 1.75;
  }
  .prose :global(p),
  .prose :global(ul),
  .prose :global(ol) {
    margin: 0 0 20px;
  }
  .prose :global(h2) {
    margin: 52px 0 16px;
    color: var(--text);
    font-size: 27px;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }
  .prose :global(h3) {
    margin: 34px 0 12px;
    color: var(--text);
    font-size: 20px;
    letter-spacing: -0.01em;
  }
  .prose :global(strong) {
    color: var(--text);
  }
  .prose :global(a) {
    color: var(--accent-strong);
    text-decoration: underline;
    text-underline-offset: 3px;
  }
  .prose :global(li) {
    margin-bottom: 8px;
  }
  .prose :global(code) {
    padding: 2px 6px;
    border-radius: 6px;
    background: var(--surface-3);
    color: var(--text);
    font: 0.88em var(--mono);
  }
  .prose :global(pre) {
    margin: 0 0 24px;
    padding: 16px 18px;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface-solid);
    font: 13.5px/1.65 var(--mono);
    color: var(--text);
  }
  .prose :global(pre code) {
    padding: 0;
    border: 0;
    background: none;
    font: inherit;
  }
  .prose :global(blockquote) {
    margin: 0 0 24px;
    padding: 4px 0 4px 18px;
    border-left: 3px solid var(--accent);
    color: var(--text-2);
  }
  .prose :global(hr) {
    margin: 36px 0;
    border: 0;
    border-top: 1px solid var(--border);
  }
  .prose :global(.table-wrap) {
    --table-bg: var(--surface-solid);
    margin: 0 0 24px;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface-solid);
  }
  .prose :global(table) {
    width: 100%;
    border-collapse: collapse;
    font-size: 14.5px;
    line-height: 1.55;
  }
  .prose :global(th),
  .prose :global(td) {
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }
  .prose :global(th),
  .prose :global(.table-wrap thead th:first-child) {
    background: var(--surface-2);
    color: var(--text);
    font-weight: 600;
    white-space: nowrap;
  }
  .prose :global(tr:last-child td) {
    border-bottom: 0;
  }
  /* Phones: a table of three or more columns would squeeze its prose into a tall, narrow column.
     Each row becomes a card instead, every cell under its column's name. */
  @media (max-width: 640px) {
    .prose :global(.table-wrap.stack) {
      overflow: visible;
      border: 0;
      border-radius: 0;
      background: none;
    }
    .prose :global(.stack thead) {
      display: none;
    }
    .prose :global(.stack :is(table, tbody, tr, td)) {
      display: block;
    }
    .prose :global(.stack tr) {
      margin-bottom: 12px;
      padding: 4px 16px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--surface);
    }
    .prose :global(.stack td) {
      position: static;
      padding: 10px 0;
      background: none;
    }
    .prose :global(.stack td:not(:last-child)) {
      border-bottom: 1px solid var(--border);
    }
    .prose :global(.stack td::before) {
      content: attr(data-label);
      display: block;
      margin-bottom: 2px;
      color: var(--muted);
      font: 600 11px var(--mono);
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }
    .prose :global(.stack td:first-child) {
      color: var(--text);
      font-weight: 600;
    }
    .prose :global(.stack td:first-child::before) {
      display: none; /* the row's name heads its card */
    }
  }
  .next {
    display: grid;
    grid-template-columns: 1fr;
    gap: 18px;
    margin-top: 56px;
    padding: 24px 26px;
  }
  .next strong {
    font-size: 18px;
  }
  .next p {
    margin: 6px 0 0;
    color: var(--text-2);
    font-size: 14.5px;
    line-height: 1.55;
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }
  @media (max-width: 700px) {
    .article {
      padding-top: calc(var(--nav-h) + 36px);
      padding-bottom: 64px;
    }
    .prose {
      font-size: 16px;
    }
    .prose :global(pre) {
      overflow-x: auto;
      max-width: 100%;
    }
    .next {
      grid-template-columns: 1fr;
      padding: 20px;
    }
    .actions {
      flex-direction: column;
      align-items: stretch;
    }
    .actions .btn {
      width: 100%;
    }
  }
</style>
