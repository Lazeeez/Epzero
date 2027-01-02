import { expect, test } from "@playwright/test";

test("download page: reached from the header, code for every workflow, copyable", async ({ page, context, browserName }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (error) => errors.push(error.message));
  await page.setViewportSize({ width: 1280, height: 900 });

  // The header's Download button, from another page; it is marked as the current page once there.
  await page.goto("benchmarks");
  const button = page.locator(".nav .cta");
  await expect(button).toHaveText(/Download/);
  await button.click();
  await expect(page).toHaveURL(/\/download$/);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("pip install epzero");
  await expect(button).toHaveAttribute("aria-current", "page");

  // The code tabs: by click and by arrow keys.
  const tabs = page.getByRole("tab");
  await expect(tabs).toHaveCount(16);
  await expect(page.getByRole("tabpanel")).toContainText("epzero.build(vectors");
  await page.getByRole("tab", { name: /C11 \/ Polyglot/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("epzero_store_search_hybrid");
  await page.getByRole("tab", { name: /Docker cluster/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("deploy/docker-compose.yml");
  await page.getByRole("tab", { name: /Keep it accurate/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("epzero.auto_maintain(index");
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: /Keep growing/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tabpanel")).toContainText("refine_links(ef=100, first=first)");
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: /Multi-modal/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tabpanel")).toContainText("epzero.SparseIndex()");
  await page.getByRole("tab", { name: /Metadata v2/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("meta.select(");
  await page.getByRole("tab", { name: /Evaluate retrieval/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("ir.evaluate(run, qrels)");
  await page.getByRole("tab", { name: /Sharded search/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("epzero.ShardedIndex.build(");
  await expect(page.getByRole("tabpanel")).toContainText("db.verify()");
  await page.getByRole("tab", { name: /Local CLI/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("epzero-collection build");

  await expect(page.getByRole("tabpanel")).toContainText("epzero-collection validate documents.jsonl --dimensions 2");
  await expect(page.getByRole("tabpanel")).toContainText("--vector - --k 1");
  await expect(page.getByRole("link", { name: /Installation guide/ })).toHaveAttribute("href", /v1\.6\.0\/docs\/quickstart\.md$/);
  const metadata = await page.locator('script[type="application/ld+json"]').first().textContent();
  expect(JSON.parse(metadata!)["@graph"]).toContainEqual(
    expect.objectContaining({ "@type": "WebApplication", softwareVersion: "1.6.0" }),
  );

  // Copying the install command (Chromium grants clipboard access to tests).
  if (browserName === "chromium") {
    await context.grantPermissions(["clipboard-read", "clipboard-write"]);
    await page.getByRole("button", { name: "Copy the install command" }).click();
    await expect(page.getByRole("button", { name: "Copy the install command" })).toHaveText("Copied");
    expect(await page.evaluate(() => navigator.clipboard.readText())).toBe('python -m pip install "epzero==1.6.0"');
  }

  await expect(page.locator("#editions")).toContainText("1.7.0");
  await expect(page.locator("#editions")).toContainText("1.6.0");
  await expect(page.getByText(/0\.713|1\.4\.0 benchmark/)).toHaveCount(0);

  // Phones: nothing scrolls sideways, and the menu leads with Download.
  await page.setViewportSize({ width: 360, height: 780 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  await page.getByRole("button", { name: "Open the menu" }).click();
  await expect(page.locator(".menu .menu-cta")).toContainText("Download Epzero");
  expect(errors).toEqual([]);
});

test("the first search is self-contained and copy failures have a fallback", async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, "clipboard", { value: undefined }));
  await page.goto("download#code-title");
  const panel = page.getByRole("tabpanel");
  await expect(panel).toBeInViewport();
  await expect(panel).toContainText("queries = rng.standard_normal");
  await expect(panel).toContainText("print(labels[0])");
  await panel.getByRole("button", { name: "Copy this example" }).click();
  await expect(panel.getByRole("status")).toContainText("copy it manually");
  await page.getByRole("tab", { name: /Keep it accurate/ }).click();
  await expect(panel).toContainText('report["actions"]');
});
