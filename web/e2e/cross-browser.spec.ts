import { expect, test, type Page } from "@playwright/test";

// Exercise the same router and worker lifetimes as a visitor following the main navigation.
async function visit(page: Page, name: string, path: string) {
  const link = page.getByRole("navigation", { name: "Main" }).getByRole("link", { name, exact: true });
  const destination = new URL(path, page.url()).href;
  await link.click();
  await expect(link).toHaveAttribute("aria-current", "page");
  await page.waitForURL(destination, { timeout: 10_000 });
}

// The core journeys in Firefox and WebKit (Safari's engine); Chromium runs the full suites.
test("landing, text search, similar photos, the game and the lab all work", async ({ page, browserName }) => {
  test.setTimeout(600_000);
  const errors: string[] = [];
  // "ResizeObserver loop completed with undelivered notifications" is benign by the spec (the
  // remaining notifications arrive on the next frame) and invisible to visitors; WebKit on a busy
  // CI runner raises it now and then. Every other page error still fails the test.
  page.on("pageerror", (error) => /^ResizeObserver loop/.test(error.message) || errors.push(error.message));
  await page.setViewportSize({ width: 1280, height: 900 });

  await page.goto("./");
  // Registration can resolve before the first isolation reload has finished.
  await page.waitForFunction(() => {
    const state = (window as Window & { epzeroIsolation?: string }).epzeroIsolation;
    return state === "isolated" || state === "unavailable";
  });
  await expect(page.getByRole("heading", { level: 1 })).toContainText("A vector database");
  await expect(page.getByRole("button", { name: /Next query/ })).toBeVisible();

  await visit(page, "Try it", "try");
  await page.getByRole("button", { name: /Load photo index/ }).click();
  const panel = page.getByRole("complementary", { name: "Search" });
  await expect(panel.locator(".result")).toHaveCount(12, { timeout: 200_000 });
  const input = panel.getByRole("searchbox", { name: "Describe a photo to search for" });
  await expect(input).toHaveAttribute("data-model", "idle");
  await input.fill("a red apple");
  await input.press("Enter");
  await expect(input).toHaveAttribute("data-model", /^(ready|error)$/, { timeout: 300_000 });
  const loadError = await panel.getByRole("alert").allTextContents();
  expect(await input.getAttribute("data-model"), loadError.join("\n")).toBe("ready");
  await expect(panel.locator(".results h2")).toContainText("a red apple", { timeout: 60_000 });
  const captions = await panel.locator(".caption > span:first-child").allTextContents();
  expect(captions.filter((c) => /apple/i.test(c)).length, `${browserName}: ${captions.join(" | ")}`).toBeGreaterThanOrEqual(4);
  await panel.locator(".result").nth(2).click();
  await expect(panel.locator(".results h2")).toContainText("Photos like");

  await visit(page, "Play", "play");
  await page.getByRole("button", { name: "Start navigating" }).click({ timeout: 150_000 });
  await expect(page.locator(".options button").first()).toBeVisible({ timeout: 30_000 });
  for (let hop = 0; hop < 3 && !(await page.locator(".result").isVisible()); hop++) {
    await page.getByRole("button", { name: /Ask Epzero/ }).click();
    await page.locator(".options button.hinted").click();
  }

  await visit(page, "Benchmarks", "benchmarks");
  const lab = page.locator("#lab");
  await expect(lab.getByRole("button", { name: /Open benchmark lab/ })).toBeVisible();
  // A direct load must also restore the benchmark page after the worker has taken control.
  await page.reload();
  await lab.getByRole("button", { name: /Open benchmark lab/ }).click();
  await expect(lab.locator(".env")).toContainText("SIMD128", { timeout: 60_000 });
  await lab.locator("label", { hasText: "20k" }).click();
  await lab.getByRole("button", { name: "Run on this device" }).click();
  await expect(lab.locator('.stages li[data-state="done"]')).toHaveCount(6, { timeout: 300_000 });
  const recalls = await lab.locator("tbody tr td:nth-child(2)").allTextContents();
  expect(Number(recalls.at(-1))).toBeGreaterThan(0.99);
  console.log(`${browserName}: lab ran on "${(await lab.locator(".env").textContent())?.replace(/\s+/g, " ").trim()}"`);
  expect(errors, errors.join("\n")).toEqual([]);
});
