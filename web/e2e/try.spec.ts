import { expect, test } from "@playwright/test";

const shots = process.env.SCREENSHOT_DIR;

// A fake camera, so the webcam search runs headless.
test.use({
  launchOptions: { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] },
  permissions: ["camera", "clipboard-read", "clipboard-write"],
});

test("searches 29,825 photos by text, photo and camera, with the debugger and race", async ({ page, request }) => {
  test.setTimeout(600_000); // downloads both CLIP models (156 MB) on a cold cache, on a GPU-less CI runner
  const errors: string[] = [];
  // A photo since deleted from Flickr 404s; the page shows a placeholder, but the browser still logs it.
  page.on("console", (m) => m.type() === "error" && !m.location().url.includes("staticflickr.com") && errors.push(m.text()));
  page.on("pageerror", (error) => errors.push(error.message));

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("try");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  const results = panel.locator(".result");

  // The page runs a first search on its own once the graph is built.
  await expect(results).toHaveCount(12, { timeout: 150_000 });
  await expect(panel.locator(".stats")).toContainText("HNSW search");
  const agreement = await panel.locator(".detail strong").nth(1).textContent();
  expect(Number(agreement!.split("/")[0])).toBeGreaterThanOrEqual(10); // recall vs the exact scan

  // Clicking a result searches for similar photos; the query photo ranks first.
  await results.nth(3).click();
  await expect(panel.locator(".rank").first()).toHaveText("query");
  expect(new URL(page.url()).searchParams.get("photo")).not.toBeNull();

  // Text search: the in-browser CLIP text encoder lands in the same space as the photo embeddings.
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await expect(input).toHaveAttribute("data-model", "idle");
  await input.fill("a red apple");
  await input.press("Enter");
  await expect(input).toHaveAttribute("data-model", "ready", { timeout: 120_000 });
  await expect(panel.locator(".results h2")).toContainText("a red apple");
  const captions = await panel.locator(".caption > span:first-child").allTextContents();
  expect(captions.filter((c) => /apple/i.test(c)).length).toBeGreaterThanOrEqual(4);
  expect(new URL(page.url()).searchParams.get("q")).toBe("a red apple");
  await expect(panel.getByRole("group", { name: "Recent searches" })).toContainText("a red apple");

  // Category filter: the same search, restricted to dog photos. Every result is a dog, and the
  // stats say which way the engine honored the filter.
  const filter = panel.getByRole("group", { name: "Filter by category" });
  await filter.getByRole("button", { name: "Dog", exact: true }).click();
  await expect(filter).toContainText(/of 29,825 photos/);
  await expect(panel.locator(".strategy .tag")).toHaveText(/exact scan|graph walk|two-hop walk/);
  await expect(panel.locator(".results h2")).toContainText("a red apple");
  const dogs = await panel.locator(".caption > span:first-child").allTextContents();
  expect(dogs).toHaveLength(12);
  for (const caption of dogs) expect(caption).toMatch(/\bDog\b/);
  // The picker finds any category; a second one widens the filter (photos with either label).
  await filter.getByRole("button", { name: "+ Add" }).click();
  await filter.getByRole("searchbox", { name: "Search categories" }).fill("cat");
  await filter.getByRole("button", { name: /^Cat\s/ }).click();
  await expect(filter.getByRole("button", { name: "Remove the Cat filter" })).toBeVisible();
  for (const caption of await panel.locator(".caption > span:first-child").allTextContents()) {
    expect(caption).toMatch(/\b(Dog|Cat)\b/);
  }
  await page.keyboard.press("Escape");
  await filter.getByRole("button", { name: "All photos" }).click();
  await expect(panel.locator(".strategy")).toHaveCount(0);
  await expect(filter).not.toContainText(/of 29,825 photos/);

  // Share copies a link that reopens this exact search.
  await page.getByRole("button", { name: "Share this search" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Link copied" })).toBeVisible();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("q=a+red+apple");

  // "?" lists every shortcut; Escape closes it.
  await page.keyboard.press("?");
  const shortcuts = page.getByRole("dialog", { name: "Keyboard shortcuts" });
  await expect(shortcuts).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(shortcuts).toHaveCount(0);

  // Step-through debugger: stepping pauses the replay and explains each decision.
  const debuggerBar = page.getByRole("region", { name: "Search debugger" });
  await debuggerBar.getByRole("button", { name: "Next step" }).click();
  await expect(debuggerBar.locator(".inspector")).toContainText("distance");
  const step = async () => Number((await debuggerBar.locator(".count").textContent())!.split("/")[0].replace(/,/g, ""));
  // Back then forward: works whether the search was still replaying or already shown finished (as it
  // is with reduced motion, or on a GPU-less machine).
  const before = await step();
  await page.keyboard.press("ArrowLeft");
  await expect.poll(step).toBe(before - 1); // paused: one event per keypress
  await page.keyboard.press("ArrowRight");
  await expect.poll(step).toBe(before);

  // Free look: the view controls' reset button resets the camera and slides everything but the top
  // bar away (search panel, settings bar, debugger, HUD and view controls), leaving the graph. The
  // top bar's "Show panels", H or Esc bring it all back. There is no separate Free look button.
  const hud = page.getByRole("complementary", { name: "Navigator instruments" });
  const chrome = [".knobs", ".dock", ".view-anchor"];
  await expect(hud).toBeVisible();
  await expect(page.getByRole("button", { name: /Free look|Hide the panels/ })).toHaveCount(0);
  await page.getByRole("button", { name: "Reset the view and hide the panels" }).click();
  await expect(panel).toHaveClass(/collapsed/);
  for (const part of chrome) await expect(page.locator(part)).toHaveClass(/away/);
  await expect(hud).toHaveCount(0);
  // Below the top bar, nothing is left over the graph.
  await expect
    .poll(() =>
      page.evaluate(() => {
        const seen = new Set<string>();
        for (let x = 0.03; x < 1; x += 0.047)
          for (let y = 0.1; y < 1; y += 0.045) {
            const el = document.elementFromPoint(innerWidth * x, innerHeight * y);
            if (el && el.tagName !== "CANVAS") seen.add(`${el.tagName.toLowerCase()}.${el.className}`);
          }
        return [...seen];
      }),
    )
    .toEqual([]);
  if (shots) await page.screenshot({ path: `${shots}/free-look.png` });
  const showPanels = page.getByRole("button", { name: "Show the panels" });
  await expect(showPanels).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(panel).not.toHaveClass(/collapsed/);
  for (const part of chrome) await expect(page.locator(part)).not.toHaveClass(/away/);
  await expect(hud).toBeVisible();
  await page.keyboard.press("h");
  await expect(panel).toHaveClass(/collapsed/);
  await showPanels.click();
  await expect(panel).not.toHaveClass(/collapsed/);
  await expect(showPanels).toHaveCount(0); // only there in free look
  // From the reset button, the keyboard focus moves to the way back, and back again.
  const reset = page.getByRole("button", { name: "Reset the view and hide the panels" });
  await reset.focus();
  await page.keyboard.press("Enter");
  await expect(showPanels).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(panel).not.toHaveClass(/collapsed/);
  await expect(reset).toBeFocused();

  // Race against the exact scan.
  await page.getByRole("button", { name: "Race vs. exact" }).click();
  const race = page.getByRole("dialog", { name: "HNSW vs. an exact scan, same query" });
  await expect(race.locator("footer p")).toHaveClass(/show/, { timeout: 10_000 });
  await expect(race.locator("footer p")).toContainText("identical");
  if (shots) await page.screenshot({ path: `${shots}/race.png` });
  await page.keyboard.press("Escape");
  await expect(race).toHaveCount(0);

  // Photo search: upload one of the collection's own photos; it should find itself.
  const src = (await results.first().locator("img").getAttribute("src"))!;
  const photo = await request.get(src);
  await panel.getByRole("tab", { name: /Photo/ }).click();
  await panel.locator('input[type="file"]').setInputFiles({ name: "apple.jpg", mimeType: "image/jpeg", buffer: await photo.body() });
  await expect(panel.locator(".results h2")).toContainText("your photo", { timeout: 150_000 });
  const top3 = await results.locator("img").evaluateAll((imgs) => imgs.slice(0, 3).map((i) => (i as HTMLImageElement).src));
  expect(top3.map((s) => s.replace(/_\w\.jpg$/, ""))).toContain(src.replace(/_\w\.jpg$/, ""));

  // Camera search with Chrome's fake webcam.
  await panel.getByRole("tab", { name: /Camera/ }).click();
  await panel.getByRole("button", { name: /Start the camera|Turn on|camera/i }).first().click();
  await panel.getByRole("button", { name: "Capture & search" }).click();
  await expect(panel.locator(".results h2")).toContainText("camera frame", { timeout: 30_000 });

  // Blend: a collection photo plus words, mixed by a slider; the link reproduces it.
  await panel.getByRole("tab", { name: "Describe" }).click();
  await results.nth(1).click();
  await expect(panel.locator(".results h2")).toContainText("Photos like");
  await panel.getByRole("tab", { name: "Blend" }).click();
  await panel.getByRole("button", { name: "in the snow" }).click();
  await expect(panel.locator(".results h2")).toContainText("in the snow", { timeout: 30_000 });
  await panel.getByRole("slider", { name: /Balance between the photo and the words/ }).fill("0.8");
  await expect.poll(() => new URL(page.url()).searchParams.get("mix")).toBe("0.80");
  expect(new URL(page.url()).searchParams.get("plus")).toBe("in the snow");

  // Navigator HUD follows the replay.
  await expect(page.getByRole("complementary", { name: "Navigator instruments" })).toContainText("Heading");

  // Tune and rebuild: a new graph, measured against an exact scan.
  await page.getByRole("button", { name: "Index settings" }).click();
  const tune = page.getByRole("region", { name: "Tune the index" });
  await expect(tune.locator("tbody tr")).toHaveCount(1, { timeout: 60_000 });
  await tune.getByRole("button", { name: "8", exact: true }).click();
  await tune.getByRole("button", { name: "Rebuild index" }).click();
  await expect(tune.locator("tbody tr")).toHaveCount(2, { timeout: 120_000 });
  await expect(tune.locator("tbody tr").nth(1).locator("td").nth(5)).toHaveText(/^0\.\d{3}$/, { timeout: 60_000 });
  if (shots) await page.screenshot({ path: `${shots}/tune.png` });
  await page.keyboard.press("Escape");
  await expect(tune).toHaveCount(0);

  // The 3D graph takes the mouse: hovering a star shows its photo, clicking searches from it.
  await page.getByRole("button", { name: "Auto-rotate" }).click(); // hold the camera still
  await page.waitForTimeout(3000); // let any camera flight finish
  const hovercard = page.locator(".hovercard");
  const heading = panel.locator(".results h2");
  // Probe outward from the dense middle of the graph (the free area right of the panel).
  let searched = false;
  const [cx, cy] = [(424 + 1440) / 2, 430];
  for (let i = 0; i < 60 && !searched; i++) {
    const angle = i * 2.4;
    const radius = 14 * Math.sqrt(i);
    await page.mouse.move(cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius);
    // The scene picks what's under the pointer once per rendered frame: wait for two frames (on a
    // GPU-less CI runner one can take several hundred ms) instead of a fixed delay.
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    if (!(await hovercard.isVisible())) continue;
    await page.mouse.down();
    await page.mouse.up();
    searched = await heading.getByText("Photos like").waitFor({ timeout: 3_000 }).then(() => true, () => false);
  }
  expect(searched).toBe(true);

  // Shift-clicking a star opens its details, which say whether it is a result and, if not, why not.
  await page.waitForTimeout(3000); // the search above flew the camera: let it settle
  const card = page.getByRole("dialog", { name: "Selected photo" });
  for (let i = 0; i < 60 && !(await card.isVisible()); i++) {
    const angle = i * 2.4;
    const radius = 14 * Math.sqrt(i);
    await page.mouse.move(cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius);
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    if (!(await hovercard.isVisible())) continue;
    await page.keyboard.down("Shift");
    await page.mouse.down();
    await page.mouse.up();
    await page.keyboard.up("Shift");
  }
  await expect(card).toBeVisible();
  await expect(card.locator(".why")).toHaveText(/Result #\d|Not a miss|A miss|Filtered out/, { timeout: 15_000 });
  if (shots) await page.screenshot({ path: `${shots}/why-not.png` });
  await card.getByRole("button", { name: "Close" }).click();
  await expect(card).toHaveCount(0);

  // The recall guard: switched on, it measures recall over every search and moves ef to hold the
  // target; a burst of random searches shows it working.
  const guard = panel.getByRole("region", { name: "Recall guard" });
  await guard.getByRole("switch", { name: "Hold recall at a target" }).click();
  await expect(guard.getByRole("switch", { name: "Hold recall at a target" })).toHaveAttribute("aria-checked", "true");
  await guard.getByRole("button", { name: "Run 30 random searches" }).click();
  await expect(guard.getByRole("button", { name: "Run 30 random searches" })).toBeEnabled({ timeout: 120_000 });
  await expect(guard.locator(".numbers strong")).toHaveText(/^0\.\d{3}$|^1\.000$/);
  await expect(guard.locator("polyline")).toHaveCount(1);
  if (shots) await page.screenshot({ path: `${shots}/recall-guard.png` });
  await guard.getByRole("switch", { name: "Hold recall at a target" }).click();

  // Changing ef re-runs the query live.
  const ef = page.getByRole("slider", { name: /Beam width/ });
  await ef.fill("128");
  await expect(page.locator(".knobs output")).toHaveText("128");

  if (shots) {
    await page.getByRole("tab", { name: /Describe/ }).click();
    await input.fill("a lighthouse by the sea");
    await input.press("Enter");
    await page.waitForTimeout(4000); // let the traversal replay finish
    await page.screenshot({ path: `${shots}/try-dark.png` });
    await page.getByRole("button", { name: "Switch to light theme" }).click();
    await page.waitForTimeout(800);
    await page.screenshot({ path: `${shots}/try-light.png` });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `${shots}/try-mobile.png` });
  }
  expect(errors).toEqual([]);
});

test("a shared photo-only blend keeps its zero word weight", async ({ page }) => {
  await page.goto("try?photo=24&plus=in+the+snow&mix=0.00");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  await expect(page.getByRole("slider", { name: /Balance between the photo and the words/ })).toHaveValue("0");
  await expect(page.locator(".results h2")).toContainText("in the snow", { timeout: 90_000 });
  expect(new URL(page.url()).searchParams.get("mix")).toBe("0.00");
});
