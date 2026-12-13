<script lang="ts">
  import { reveal } from "../../lib/reveal";
  const repo = "https://github.com/Lazeeez/Epzero";
  const paths = [
    {
      name: "Report a bug", heading: "Make the problem reproducible.",
      body: "Share the smallest example that shows the problem, what you expected and what happened. For slow or incorrect searches, include your version, machine and index plan. Use synthetic data if your collection is private.",
      code: "print(epzero.__version__)\nprint(epzero.machine())\nprint(index.plan)",
      label: "Open a GitHub issue", path: "/issues/new/choose",
    },
    {
      name: "Improve the docs", heading: "Help the next person get started.",
      body: "Try a README example in a clean environment. If a step is missing or confusing, edit the example, verify it locally and open a focused pull request explaining the change.",
      code: "README.md      First search\ndocs/          Guides and technical notes\nweb/           Site and interactive demos",
      label: "Browse the docs", path: "/tree/main/docs",
    },
    {
      name: "Test performance", heading: "Bring a workload we haven’t measured.",
      body: "Compare the same vectors, queries, search depth and recall target. Report achieved recall, threading, hardware, package versions and variation across runs. Separate tuning queries from evaluation queries.",
      code: "bench/         Comparison scripts\ndocs/          Methods and results\nengine/        Native benchmarks and tests",
      label: "Explore the benchmarks", path: "/tree/main/bench",
    },
    {
      name: "Change the engine", heading: "Keep the change small and measurable.",
      body: "Fork the OSS repository and build from the root of your checkout. Add a regression test, run the suite and the sanitizers in the guide, and include before-and-after measurements for performance changes.",
      code: "cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release\ncmake --build build\nctest --test-dir build --output-on-failure",
      label: "Read the build instructions", path: "/blob/main/CONTRIBUTING.md#build-and-test",
    },
  ];
  let selected = $state(0);
  const current = $derived(paths[selected]);
</script>

<section class="section" id="contribute" aria-labelledby="oss-heading">
  <div class="container">
    <header use:reveal>
      <p class="eyebrow">07 &nbsp; / &nbsp; Open source</p>
      <h2 id="oss-heading" class="section-title">Build Epzero with us.</h2>
      <p class="section-lede">Epzero OSS is MIT licensed. A clear bug report, a better example or a reproducible benchmark can be as useful as a change to the C++ engine.</p>
    </header>
    <div class="panel">
      <div role="group" aria-label="Choose a contribution">
        {#each paths as path,i}
          <button aria-pressed={selected === i} onclick={() => selected = i}>{path.name}<span aria-hidden="true">→</span></button>
        {/each}
      </div>
      <div class="detail" aria-live="polite">
        <h3>{current.heading}</h3>
        <p>{current.body}</p>
        <pre><code>{current.code}</code></pre>
        <a href={repo + current.path}>{current.label} ↗</a>
      </div>
    </div>
    <div class="links">
      <a class="btn btn-primary" href={repo}>View Epzero on GitHub ↗</a>
      <a class="btn btn-ghost" href={repo + "/blob/main/CONTRIBUTING.md"}>Contribution guide ↗</a>
    </div>
  </div>
</section>

<style>
  pre code { padding: 0; border: 0; background: transparent; }
  section { background: radial-gradient(ellipse 65% 85% at 0 60%,var(--accent-wash),transparent); border-top: 1px solid var(--border); }
  .panel { display: grid; grid-template-columns: 1fr 2fr; align-items: start; gap: clamp(24px,6vw,96px); margin: 46px 0 32px; }
  button { display: flex; align-items: center; justify-content: space-between; text-align: left; padding: 18px 0; width: 100%; border: none; border-bottom: 1px solid var(--border-strong); background: transparent; font: 550 18px var(--font); color: var(--text-2); cursor: pointer; }
  button span { opacity: 0; transform: translateX(-10px); transition: .3s var(--ease); }
  button[aria-pressed="true"],button:hover,.detail a { color: var(--accent-strong); }
  button[aria-pressed="true"] span { opacity: 1; transform: none; }
  h3 { font-size: clamp(22px,2vw,30px); letter-spacing: -.03em; line-height: 1.25; }
  .detail { min-width: 0; }
  p:not(.eyebrow) { color: var(--text-2); }
  pre { padding: 18px; border: 1px solid var(--border-strong); border-radius: 12px; white-space: pre-wrap; overflow-wrap: anywhere; background: var(--surface-solid); }
  code { font: 13px/1.75 var(--mono); }
  .detail a { font-weight: 520; font-size: 15px; }
  .links { display: flex; gap: 12px; flex-wrap: wrap; }
  @media(max-width: 800px) {
    .panel { grid-template-columns: minmax(0,1fr); margin-top: 22px; }
    [role="group"] { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 12px; }
    button { font-size: 14px; padding: 12px 0; }
  }
</style>
