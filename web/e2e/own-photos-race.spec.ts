import { expect, test, type Page } from "@playwright/test";

// The visitor's own photos: embedded in the browser, indexed, searched, kept and forgotten. The
// "photos" are drawn here (red, green and blue shapes), so the test needs no image files.
async function drawPhotos(page: Page) {
  const photos = await page.evaluate(async () => {
    const colours: [string, string][] = [
      ["red", "#d42a2a"],
      ["green", "#2a9d3a"],
      ["blue", "#2a52d4"],
    ];
    const out: { name: string; data: string }[] = [];
    for (const [name, fill] of colours) {
      for (let i = 0; i < 4; i++) {
        const canvas = new OffscreenCanvas(640, 480);
        const ctx = canvas.getContext("2d")!;
        ctx.fillStyle = fill;
        ctx.fillRect(0, 0, 640, 480);
        ctx.fillStyle = "#f4f1ea";
        ctx.beginPath();
        if (i % 2) ctx.arc(320, 240, 90 + i * 20, 0, Math.PI * 2);
        else ctx.rect(200 - i * 10, 140, 240 + i * 20, 200);
        ctx.fill();
        const blob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 });
        const bytes = new Uint8Array(await blob.arrayBuffer());
        let binary = "";
        for (const b of bytes) binary += String.fromCharCode(b);
        out.push({ name: `${name}-${i + 1}.jpg`, data: btoa(binary) });
      }
    }
    return out;
  });
  return photos.map((p) => ({ name: p.name, mimeType: "image/jpeg", buffer: Buffer.from(p.data, "base64") }));
}

// Regression: the demo's keyword list is built when the browser is idle. If the visitor indexes
// their own photos first, that late callback must not touch the demo's (dropped) metadata.
test("indexing your own photos before the idle keyword build raises no error", async ({ page }) => {
  test.setTimeout(600_000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.addInitScript(() => {
    const held: Array<() => void> = [];
    (window as unknown as { flushIdle: () => void }).flushIdle = () => held.splice(0).forEach((f) => f());
    (window as unknown as { requestIdleCallback: (f: () => void) => number }).requestIdleCallback = (f) => (held.push(f), 1);
  });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("try");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  await expect(panel.locator(".result")).toHaveCount(12, { timeout: 150_000 });
  await panel.getByRole("radiogroup", { name: "Photos to search" }).getByRole("radio", { name: /Your photos/ }).click();
  const dialog = page.getByRole("dialog", { name: "Search your own photos" });
  await dialog.locator('input[type="file"][accept="image/*"]').setInputFiles(await drawPhotos(page));
  await expect(dialog).toBeHidden({ timeout: 300_000 });
  await page.evaluate(() => (window as unknown as { flushIdle: () => void }).flushIdle());
  await page.waitForTimeout(1000);
  expect(errors).toEqual([]);
});
