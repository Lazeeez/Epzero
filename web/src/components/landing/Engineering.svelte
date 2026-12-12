<script lang="ts">
  import { router } from "../../lib/router.svelte";
</script>

<section class="section container" aria-labelledby="engineering-title">
  <p class="eyebrow">CPU performance · OSS 1.3.0 and Pro 1.4.0</p>
  <h2 class="section-title" id="engineering-title">Choose your recall target first.</h2>
  <p class="section-lede">How many of the exact neighbours do you need to find? Compare all seven configurations at your search depth and check how much recall each one actually achieved.</p>
  <div class="links">
    <a class="btn btn-primary" href={router.href("benchmarks")}>Explore Fashion-MNIST results</a>
    <a class="btn btn-ghost" href={router.href("benchmarks", "#lab")}>Run a browser benchmark</a>
  </div>
</section>

<style>
  .links { display: flex; flex-wrap: wrap; gap: 1rem; margin-top: 2rem; }
  .links a { white-space: normal; }
</style>
