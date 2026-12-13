import { expect, test, type BrowserContext } from "@playwright/test";
import { readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";

// Listen on the context, including service-worker install requests and worker imports.
function observe(context: BrowserContext) {
  const paths = new Set<string>();
  context.on("request", request => paths.add(new URL(request.url()).pathname));
  return paths;
}
const heavy = /\/(?:data|models|ort|wasm)\/|\.wasm$|\.onnx$|graph-scene|\.worker-|\/Lab-|\/Try-/;

test("data-saver homepage stays within its budget, including the offline shell", async ({ page, context, baseURL }) => {
  const paths = observe(context);
  await page.addInitScript(() => Object.defineProperty(navigator, "connection", { value: { saveData: true } }));
  await page.goto("./");
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
    await document.fonts.ready;
  });
  await expect(page.getByRole("button", { name: /Start live demo/ })).toBeVisible();
  await page.locator("#how").scrollIntoViewIfNeeded();
  await page.waitForTimeout(1500);
  expect([...paths].filter(p => heavy.test(p) || /HowItWorks-|\/sample-|example-vectors/.test(p))).toEqual([]);
  // Model compressed size independently of the local preview server's HTTP encoding.
  if (process.env.E2E_BASE_URL) return;
  expect(paths.has("/sw-register.js")).toBe(true);
  expect([...paths].some(p => /index-.*\.js$/.test(p))).toBe(true);
  let total = 0, scripts = 0;
  const assets = new Set([...paths, "/sw.js", "/manifest.webmanifest", "/favicon.svg"].map(p => p === "/" ? "/index.html" : p));
  for (const path of assets) {
    const file = readFileSync("dist" + path);
    const size = /\.(woff2|png|ico)$/.test(path) ? file.length : gzipSync(file).length;
    total += size;
    if (path.endsWith(".js")) scripts += size;
  }
  console.log(`Cold shell at ${baseURL}: ${total} bytes, ${scripts} JS bytes (gzip, unique files)`);
  expect(total).toBeLessThanOrEqual(500_000);
  expect(scripts).toBeLessThanOrEqual(150_000);
});

test("reduced motion, keyboard actions and browsing avoid compute downloads", async ({ page, context }) => {
  const paths = observe(context);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("./");
  await expect(page.getByRole("button", {name: /Start live demo/})).toBeVisible();
  await page.getByRole("link", {name:"Explore use cases",exact:true}).focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#uses")).toBeInViewport();
  await page.getByLabel("Jump to chapter").selectOption({label: "02 / How it works"});
  await expect(page.locator("#how")).toBeInViewport();
  await page.getByRole("link", { name: /Benchmark your own vectors/ }).click();
  await expect(page.getByRole("button", { name: /Open benchmark lab/ })).toBeInViewport();
  await expect(page.locator("#pro-benchmarks tbody tr")).toHaveCount(7);
  for (const route of ["play", "blog", "download"]) {
    await page.goto(route);
    await expect(page.locator("h1")).toBeVisible();
  }
  expect([...paths].filter(p => heavy.test(p))).toEqual([]);
});

test("sample works before opting in and transfers the query without loading encoders", async ({ page, context }) => {
  const paths = observe(context);
  await page.goto("try");
  const preview = page.locator(".sample");
  await preview.getByRole("button", { name: /Try “snowy mountains”/ }).click();
  const results = preview.locator(".matches a");
  await expect(results).toHaveCount(3);
  const scores = await results.locator("strong").allTextContents();
  expect(scores.map(parseFloat)).toEqual(scores.map(parseFloat).sort((a,b) => b-a));
  await expect(results.first().locator("img")).toHaveAttribute("alt", /mountain|snow|alpe/i);
  expect([...paths].filter(p => heavy.test(p))).toEqual([]);
  await page.getByRole("button", { name: /Load photo index/ }).click();
  await expect(page.getByText("Results for “snowy mountains”")).toBeVisible({ timeout: 90_000 });
  for (const name of ["Photo", "Camera", "Blend", "Describe"]) {
    await page.getByRole("tab", { name, exact: true }).click();
  }
  await page.waitForTimeout(1500);
  expect([...paths].filter(p => /\/(models|ort)\/|\.onnx$|(?:text|image)\.worker-/.test(p))).toEqual([]);
});

test("an uncached feature explains offline failure and leaves the homepage usable", async ({ page, context }) => {
  await page.goto("./");
  await page.evaluate(() => navigator.serviceWorker.ready.then(() => true));
  await context.setOffline(true);
  await page.getByRole("link", { name: /CPU benchmarks/ }).click();
  await expect(page.getByRole("alert")).toContainText("Check your connection");
  await page.getByRole("link", { name: "Back to Epzero" }).click();
  await expect(page.getByRole("button", { name: /Next query/ })).toBeVisible();
  await context.setOffline(false);
});

test("a slow connection leaves the live index opt-in even with motion enabled", async ({ page, context }) => {
  const paths = observe(context);
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.addInitScript(() => Object.defineProperty(navigator, "connection", {
    value: { effectiveType: "3g", saveData: false },
  }));
  await page.goto("./");
  const start = page.getByRole("button", { name: /Start live demo/ });
  await expect(start).toBeVisible();
  await page.waitForTimeout(900);
  expect([...paths].filter(path => heavy.test(path))).toEqual([]);
  await start.click();
  await expect(page.locator(".live .tag")).toContainText("Live query", { timeout: 90_000 });
});
