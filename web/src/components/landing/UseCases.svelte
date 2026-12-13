<script lang="ts">
  import { reveal } from "../../lib/reveal";

  // Nine illustrative embeddings. Rank in screen coordinates so the distance
  // rings, highlighted points and result order agree for every query.
  const points = [[107,104],[179,75],[133,165],[371,82],[432,132],[342,163],[273,243],[191,273],[339,304]];
  const queries = [[137,119],[385,114],[246,282]];
  const examples = [
    {
      name: "AI assistants", title: "Give an answer a source.",
      intro: "A support bot needs the right paragraph before it can answer. Embed each help article in chunks and store its source alongside each vector.",
      request: "Customer question", output: "Passages",
      actions: ["Can I get my money back?", "Where’s my package?", "I’m locked out."],
      groups: ["Returns", "Delivery", "Account"],
      items: ["Refund eligibility", "Return window", "Refund timelines", "Track an order", "Carrier delays", "Missing packages", "Reset a password", "Recover an account", "Two-step sign-in"],
      finish: "Your app sends the retrieved passages to a language model and links back to the sources. This is retrieval-augmented generation, or RAG.",
    },
    {
      name: "Product search", title: "Find a product in the shopper’s words.",
      intro: "A shopper might never type the name of the item. Embed product descriptions and search by meaning, then restrict results to available stock and the right size.",
      request: "Search box", output: "Products",
      actions: ["Shoes for muddy paths", "A layer for the rain", "Carry water on a run"],
      groups: ["Footwear", "Outerwear", "Hydration"],
      items: ["Trail running shoes", "All-terrain trainers", "Waterproof hikers", "Packable rain shell", "Storm jacket", "Windbreaker", "Hydration vest", "Soft running flask", "Bottle belt"],
      finish: "Epzero returns product IDs. Your store looks up prices and photos, checks inventory and decides how to display the matches.",
    },
    {
      name: "Recommendations", title: "Turn one choice into the next.",
      intro: "Represent each title in a catalogue with a vector. Use a title someone enjoyed as the query and ask for similar items.",
      request: "Recently played", output: "Related titles",
      actions: ["Journeys by rail", "The deep ocean", "A history of jazz"],
      groups: ["Travel", "Wildlife", "Music"],
      items: ["Night trains", "Across the Alps", "The last station", "Into the abyss", "Coral cities", "Whale migration", "Blue notes", "A night in Harlem", "Brass and rhythm"],
      finish: "Your recommendation service removes watched titles and mixes in new topics. Epzero supplies candidates for that final ranking.",
    },
  ];
  let choice = $state(0);
  let preset = $state(0);
  const example = $derived(examples[choice]);
  let x = $state(queries[0][0]);
  let y = $state(queries[0][1]);
  const nearest = $derived(points.map(([px,py], i) => ({
    i, distance: Math.hypot(x - px, y - py), name: example.items[i]
  })).sort((a,b) => a.distance - b.distance).slice(0,3));

  function pick(index: number) {
    preset = index;
    [x,y] = queries[index];
  }
  function position(left: number, top: number) {
    preset = -1;
    x = Math.round(Math.min(488, Math.max(12, left)));
    y = Math.round(Math.min(338, Math.max(12, top)));
  }
  function point(e: MouseEvent & {currentTarget: HTMLButtonElement}) {
    if (!e.detail) { pick((preset + 1) % 3); return; }
    const box = e.currentTarget.getBoundingClientRect();
    position((e.clientX-box.left) * 500 / box.width, (e.clientY-box.top) * 350 / box.height);
  }
  function move(e: KeyboardEvent) {
    const delta: Record<string,number[]> = {ArrowLeft:[-12,0], ArrowRight:[12,0], ArrowUp:[0,-12], ArrowDown:[0,12]};
    if (!delta[e.key]) return;
    e.preventDefault();
    position(x + delta[e.key][0], y + delta[e.key][1]);
  }
</script>

<section id="uses" class="section container" aria-labelledby="uses-title">
  <div use:reveal>
    <p class="eyebrow">01 &nbsp; / &nbsp; Use cases</p>
    <h2 class="section-title" id="uses-title">What does “similar” mean in your app?</h2>
    <p class="section-lede">An embedding model turns a document, image or product into a list of numbers called a vector. Epzero indexes those vectors so your app can find nearby items, even when the words differ.</p>
  </div>
  <div class="choices" role="group" aria-label="Choose an application">
    {#each examples as item, i}
      <button aria-pressed={choice === i} onclick={() => { choice = i; pick(i); }}>{item.name}</button>
    {/each}
  </div>
  <div class="panel card">
    <div class="copy">
      <h3>{example.title}</h3>
      <p>{example.intro}</p>
      <label>{example.request}
        <select value={preset} onchange={e => pick(Number(e.currentTarget.value))}>
          {#if preset === -1}<option value={-1} disabled>Custom position on the map</option>{/if}
          {#each example.actions as action,i}<option value={i}>{action}</option>{/each}
        </select>
      </label>
      <div class="output" aria-live="polite" aria-atomic="true">
        <div class="meta"><span>{example.output} returned</span><span>Distance</span></div>
        <ol>
          {#each nearest as result, rank (result.name)}
            <li><b>0{rank+1}</b> {result.name}<span>{result.distance.toFixed(1)}</span></li>
          {/each}
        </ol>
      </div>
      <p>{example.finish}</p>
    </div>
    <div class="plot">
      <div class="legend"><span><i></i> Query</span><span><i></i> Nearest three</span></div>
      <button class="map" aria-label="Move the query on the example map" aria-describedby="move-tip" onclick={point} onkeydown={move}>
        <svg viewBox="0 0 500 350" aria-hidden="true">
          <defs>
            <pattern id="mapdots" width="18" height="18" patternUnits="userSpaceOnUse">
              <circle cx="1" cy="1" r="1" fill="var(--muted)" opacity=".3" />
            </pattern>
            <radialGradient id="near"><stop stop-color="var(--accent)" stop-opacity=".36"/><stop offset="1" stop-color="var(--accent)" stop-opacity="0"/></radialGradient>
          </defs>
          <rect width="500" height="350" fill="url(#mapdots)"/>
          {#each queries as [qx,qy],i}
            <g transform={"translate("+qx+" "+qy+") rotate("+(i===0?-33:22)+")"}>
              <ellipse rx="158" ry="115" fill="url(#near)" opacity=".65"/>
              {#each [1,2,3,4,5,6,7] as band}
                <ellipse rx={54+band*13} ry={30+band*10} fill="none" stroke="var(--accent)" stroke-opacity={.24-band*.025}/>
              {/each}
            </g>
          {/each}
          {#each example.groups as name,i}
            <text x={[44,308,70][i]} y={[32,33,325][i]}>{name}</text>
          {/each}
          <circle cx={x} cy={y} r={nearest[2].distance} stroke="var(--result)" stroke-opacity=".65" stroke-dasharray="3 5" fill="var(--result)" fill-opacity=".05"/>
          {#each points as [px,py], i}
            <circle cx={px} cy={py} r="6" fill="var(--muted)" stroke="var(--page)" stroke-width="2"><title>{example.items[i]}</title></circle>
          {/each}
          {#each nearest as result, rank (result.name)}
            {@const p = points[result.i]}
            <line x1={x} y1={y} x2={p[0]} y2={p[1]} pathLength="1" stroke="var(--accent-strong)" stroke-width="2"/>
            <circle cx={p[0]} cy={p[1]} r="19" fill="var(--accent)" opacity=".25"/>
            <circle cx={p[0]} cy={p[1]} r="13" fill="var(--accent-strong)" />
            <text x={p[0]} y={p[1]+5} class="rank" text-anchor="middle">{rank+1}</text>
          {/each}
          <circle cx={x} cy={y} r="12" fill="var(--result)" opacity=".24"/>
          <path transform={"translate("+x+" "+y+")"} d="M0 -9 9 0 0 9 -9 0Z" fill="var(--result)" stroke="var(--page)" stroke-width="2"/>
        </svg>
      </button>
      <p id="move-tip">Tap the map or use the arrow keys to move the query. Shorter distances mean closer matches.</p>
    </div>
  </div>
  <p class="caption">Illustrative data · This map calculates exact distances between hand-placed points in two dimensions. The photo demo uses Epzero’s graph on 512-dimensional vectors.</p>
</section>

<style>
  .section-title { max-width: 850px; }
  .section-lede { max-width: 750px; }
  .choices { display: flex; flex-wrap: wrap; gap: 8px; margin: 34px 0 18px; }
  button { background: transparent; color: var(--text-2); border: none; cursor: pointer; font: inherit; }
  .choices button { padding: 10px 16px; font-size: 14px; font-weight: 560; border-radius: 24px; border: 1px solid var(--border-strong); }
  .choices button:hover { color: var(--text); }
  .choices [aria-pressed="true"] { background: var(--text); color: var(--page); }
  .panel { display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1.25fr); overflow: hidden; background: var(--surface-solid); }
  .copy,.plot { padding: clamp(22px,3vw,42px); }
  h3 { font-size: clamp(23px,2.3vw,34px); line-height: 1.15; letter-spacing: -.035em; text-wrap: balance; }
  p:not(.eyebrow,.section-lede) { color: var(--text-2); margin: 14px 0 0; font-size: 15px; }
  label,.meta,.legend { display: flex; color: var(--text-2); font: 500 12px var(--mono); }
  label { margin: 26px 0; flex-direction: column; gap: 9px; }
  select { appearance: auto; padding: 12px; border: 1px solid var(--border-strong); border-radius: 9px; background: var(--surface-2); color: var(--text); font: 520 16px var(--font); width: 100%; cursor: pointer; }
  .meta { justify-content: space-between; }
  ol { padding: 0; margin: 8px 0 0; list-style: none; }
  li { display: flex; align-items: center; gap: 14px; padding: 8px 0; border-top: 1px solid var(--border); font-size: 15px; animation: appear .45s var(--ease); }
  li b,li span { font: 13px var(--mono); }
  li b { color: var(--accent-strong); }
  li span { margin-left: auto; }
  .plot { border-left: 1px solid var(--border); display: flex; flex-direction: column; justify-content: space-between; background: radial-gradient(ellipse at 50% 40%, var(--accent-wash), transparent 76%),var(--page); }
  .legend { justify-content: center; gap: 26px; }
  i { width: 9px; height: 9px; display: inline-block; background: var(--accent-strong); border-radius: 50%; }
  .legend span:first-child i { background: var(--result); transform: rotate(45deg); border-radius: 0; }
  .map { padding: 0; width: 100%; cursor: crosshair; margin: 16px 0; }
  svg { display: block; width: 100%; }
  text { fill: var(--text-2); font: 500 15px var(--mono); }
  .rank { fill: var(--page); font-weight: 700; }
  line { stroke-dasharray: 1; animation: draw .55s var(--ease); }
  .plot p,.caption { color: var(--text-2); font-size: 13px; }
  .plot p { text-align: center; margin: 0; }
  @keyframes draw { from { stroke-dashoffset: 1; } }
  @keyframes appear { from { opacity: .2; transform: translateY(5px); } }
  @media(max-width: 850px) {
    .panel { grid-template-columns: minmax(0,1fr); }
    .plot { border-left: none; border-top: 1px solid var(--border); }
    .choices button { padding: 9px 10px; font-size: 13px; }
    .copy,.plot { padding: 20px; }
    .map { max-width: 480px; margin-inline: auto; }
    text { font-size: 19px; }
    .legend { gap: 15px; }
  }
</style>
