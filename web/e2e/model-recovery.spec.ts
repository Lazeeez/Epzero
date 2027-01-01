import { expect, test } from "@playwright/test";

test("a typed search repairs a damaged model in the active service worker cache", async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto("try");
  await page.waitForFunction(() => !!navigator.serviceWorker.controller);
  const model = "/models/clip-vit-base-patch32/onnx/text_model_quantized.onnx";
  await page.evaluate(async (path) => {
    const cache = await caches.open("epzero-data-v1");
    await cache.put(path, new Response("partial"));
  }, model);
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await input.fill("a train beside a lake", { timeout: 150_000 });
  await input.press("Enter");
  await expect(input).toHaveAttribute("data-model", "ready", { timeout: 200_000 });
  await expect(panel.locator(".results h2")).toContainText("a train beside a lake");
  await expect.poll(() => page.evaluate(async (path) => {
    const hit = await (await caches.open("epzero-data-v1")).match(path, { ignoreVary: true });
    return hit && (await hit.blob()).size;
  }, model)).toBe(64_504_507);
});
