import { expect, test } from "@playwright/test";

// While the text model downloads, the examples search at once (their vectors ship with the page) and
// a typed search waits for the model, then runs. The model is held back here until the test lets it go.
// Without the service worker: its requests bypass the test's hold on the download.
test.use({ serviceWorkers: "block" });

test("a stalled model request retries automatically and keeps the query", async ({ page }) => {
  test.setTimeout(300_000);
  let attempts = 0;
  await page.route("**/text_model_quantized.onnx", route => {
    // Hold the first request before headers until the worker aborts it.
    if (++attempts > 1) return route.continue();
  });
  await page.goto("try");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await input.fill("a train beside a lake", { timeout: 150_000 });
  await input.press("Enter");
  await expect.poll(() => attempts, { timeout: 60_000 }).toBeGreaterThan(1);
  await expect(input).toHaveAttribute("data-model", "ready", { timeout: 150_000 });
  await expect(panel.locator(".results h2")).toContainText("a train beside a lake");
  await expect(panel.getByRole("alert")).toHaveCount(0);
});

test("an incomplete cached model is discarded before inference", async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto("try");
  await page.evaluate(async () => {
    const cache = await caches.open("epzero-models-v1");
    await cache.put("/models/clip-vit-base-patch32/onnx/text_model_quantized.onnx", new Response("partial"));
  });
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await expect(input).toBeEnabled({ timeout: 150_000 });
  await input.fill("a train beside a lake");
  await input.press("Enter");
  await expect(input).toHaveAttribute("data-model", "ready", { timeout: 200_000 });
  await expect(panel.locator(".results h2")).toContainText("a train beside a lake");
});

test("a failed text worker can be replaced without a page reload", async ({ page }) => {
  test.setTimeout(300_000);
  await page.route("**/assets/text.worker-*.js", route => route.abort(), { times: 1 });
  await page.goto("try");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await expect(input).toBeEnabled({ timeout: 150_000 });
  await input.fill("a red apple");
  await input.press("Enter");
  await expect(input).toHaveAttribute("data-model", "error");
  await expect(input).toBeEnabled();
  await expect(input).toHaveValue("a red apple");
  await expect(panel.getByRole("alert")).toBeVisible();
  await expect(panel.getByText(/Submit your search to retry/)).toBeVisible();
  await input.press("Enter");
  await expect(input).toHaveAttribute("data-model", "ready", { timeout: 200_000 });
  await expect(panel.locator(".results h2")).toContainText("a red apple");
  await expect(panel.getByRole("alert")).toHaveCount(0);
  await expect(panel.getByText(/Submit your search to retry/)).toHaveCount(0);
});

test("text search before the model has loaded: examples now, typed searches when it's ready", async ({ page }) => {
  test.setTimeout(300_000);
  let release!: () => void;
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/text_model_quantized.onnx", async (route) => {
    await held;
    await route.continue();
  });

  await page.goto("try");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await expect(input).toHaveAttribute("data-model", "idle");
  await expect(input).toBeEnabled({ timeout: 150_000 });
  await expect(page.locator("#text-model-status")).toHaveCount(0);

  const example = panel.getByRole("group", { name: "Example searches" }).getByRole("button", { name: "snowy mountains" });
  await example.click();
  await expect(panel.getByText("Results for “snowy mountains”")).toBeVisible();
  await expect(panel.locator(".result")).toHaveCount(12);

  await expect(input).toHaveAttribute("data-model", "idle");
  await input.fill("a cat sleeping on a sofa");
  await input.press("Enter");
  await expect(page.locator("#text-model-status")).toContainText("Searching as soon as the text model is ready");
  release();
  await expect(input).toHaveAttribute("data-model", "ready", { timeout: 200_000 });
  await expect(panel.getByText("Results for “a cat sleeping on a sofa”")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#text-model-status")).toHaveCount(0);
});
