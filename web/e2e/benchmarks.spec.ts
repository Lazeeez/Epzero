import { expect, test } from "@playwright/test";

const shots = process.env.SCREENSHOT_DIR;

test("benchmarks page: interactive charts, and the lab runs on this device", async ({ page }) => {
  const errors: string[] = [];
  // A photo since deleted from Flickr 404s; the page shows a placeholder, but the browser still logs it.
  page.on("console", (m) => m.type() === "error" && !m.location().url.includes("staticflickr.com") && errors.push(m.text()));
  page.on("pageerror", (error) => errors.push(error.message));

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("benchmarks");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Epzero performance measurements");
  const pilot = page.locator("#pro-benchmarks");
  await expect(pilot.locator("tbody tr")).toHaveCount(7);
  const dataset = pilot.getByRole("combobox", { name: "Dataset", exact: true });
  await expect(pilot.getByRole("heading", { level: 2 })).toContainText("COCO");
  await expect(pilot.getByRole("row", { name: /OSS auto/ })).toContainText("1,512");
  await expect(pilot.getByRole("row", { name: /Glass SQ4/ })).toContainText("Qualified in 0 of 3 builds");
  await dataset.selectOption({ label: "GIST" });
  await expect(pilot.locator("tbody tr").first()).toContainText("3,207");
  await pilot.getByLabel("Neighbours").selectOption({ label: "100" });
  await expect(pilot.locator("tbody tr").first()).toContainText("1,560");
  await dataset.selectOption({ label: "GooAQ" });
  await expect(pilot.locator("tbody tr").first()).toContainText("5,394");
  await expect(pilot.locator("a[download]").first()).toHaveAttribute("href", /server-130-140-summary/);
  await dataset.selectOption({ label: "Fashion-MNIST" });
  await pilot.getByLabel("Neighbours").selectOption({ label: "10" });
  await expect(pilot.locator("a[download]").first()).toHaveAttribute("href", /fashion-130-140-summary/);
  await expect(pilot.locator("tbody tr").first()).toContainText("Glass SQ4");
  await expect(pilot.locator("tbody tr").first()).toContainText("53,711");
  await expect(pilot.getByRole("row", { name: /OSS auto/ })).toContainText("23,969");
  await pilot.getByLabel("Recall floor").selectOption({ label: "0.99" });
  await expect(pilot.getByRole("row", { name: /OSS auto/ })).toContainText("Qualified in 0 of 3 builds");
  await pilot.getByLabel("Neighbours").selectOption({ label: "100" });
  await pilot.getByLabel("Recall floor").selectOption({ label: "0.95" });
  await expect(pilot.getByRole("row", { name: /Pro SAH4-half/ })).toContainText("11,045");
  await expect(pilot.getByRole("row", { name: /Glass SQ4/ })).toContainText("0.9937");
  await expect(pilot.locator("a[download]")).toHaveCount(2);

  const lab = page.locator("#lab");
  await lab.getByRole("button", { name: /Open benchmark lab/ }).click();
  await expect(lab.locator(".env")).toContainText("SIMD128", { timeout: 30_000 });
  await expect(lab.locator(".env")).toContainText("threads");
  await lab.locator("label", { hasText: "20k" }).click();
  // Configured automatically (the default): the plan, with a reason per choice, and the sweep includes
  // the calibrated beam width, the highlighted operating point.
  await expect(lab.getByRole("radio", { name: /Configure automatically/ })).toHaveAttribute("aria-checked", "true");
  await lab.getByRole("button", { name: "Run on this device" }).click();
  await expect(lab.locator('.stages li[data-state="done"]')).toHaveCount(6, { timeout: 150_000 });
  await expect(lab.locator(".plan")).toContainText(/Calibrated ef \d+ for recall 0\.95/);
  await expect(lab.locator(".plan dt").first()).toBeVisible();
  await expect(lab.locator("tbody tr.op")).toHaveCount(1);
  expect(Number(await lab.locator("tbody tr.op td:nth-child(2)").textContent())).toBeGreaterThan(0.9);
  await expect(lab.locator(".tile.hero")).toContainText("calibrated beam width");
  expect(await lab.locator("tbody tr").count()).toBeGreaterThanOrEqual(10);
  if (shots) await lab.screenshot({ path: `${shots}/lab-auto.png` });

  // By hand: M and efConstruction as chosen, ten beam widths, no plan.
  await lab.getByRole("radio", { name: /By hand/ }).click();
  await lab.getByRole("button", { name: "Run on this device" }).click();
  await expect(lab.locator('.stages li[data-state="done"]')).toHaveCount(6, { timeout: 150_000 });
  await expect(lab.locator(".plan")).toHaveCount(0);
  await expect(lab.locator("tbody tr")).toHaveCount(10);
  const recalls = await lab.locator("tbody tr td:nth-child(2)").allTextContents();
  expect(Number(recalls.at(-1))).toBeGreaterThan(0.99);

  // Phones: nothing may scroll sideways.
  await page.setViewportSize({ width: 360, height: 780 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  await page.setViewportSize({ width: 1440, height: 900 });

  if (shots) {
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(500);
    await page.screenshot({ path: `${shots}/bench-dark.png`, fullPage: true });
    await page.getByRole("button", { name: "Switch to light theme" }).click();
    await page.waitForTimeout(600);
    await page.screenshot({ path: `${shots}/bench-light.png`, fullPage: true });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(600);
    await page.screenshot({ path: `${shots}/bench-mobile.png`, fullPage: true });
  }
  expect(errors).toEqual([]);
});
