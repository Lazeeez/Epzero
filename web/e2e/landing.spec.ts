import { expect, test } from "@playwright/test";

const shots = process.env.SCREENSHOT_DIR;

test("landing page: interactive graph, and the HNSW explainer runs real searches", async ({ page }) => {
  test.setTimeout(300_000);
  const errors: string[] = [];
  // A photo since deleted from Flickr 404s, and so does the deliberate visit to a page that doesn't
  // exist (production answers it with a real 404 status); the browser logs both.
  page.on(
    "console",
    (m) => m.type() === "error" && !m.location().url.includes("staticflickr.com") && !m.location().url.includes("no-such-page") && errors.push(m.text()),
  );
  page.on("pageerror", (error) => errors.push(error.message));

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("./");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("A vector database");
  await expect(page).toHaveTitle(/Epzero/);

  const live = page.getByRole("complementary", {name:"Live query"});
  await expect(live).toContainText("match an exact scan", { timeout: 90_000 });
  await page.getByRole("button", { name: /Pause demo/ }).click();
  const previous = await live.locator(".tag").innerText();
  await page.getByRole("button", { name: /Next query/ }).click();
  await expect(live.locator(".tag")).not.toHaveText(previous);
  await page.getByRole("button", {name:/Resume demo/}).click();
  if (shots) {
    await page.waitForTimeout(2500);
    await page.screenshot({ path: `${shots}/home-hero.png` });
  }

  await page.getByRole("button", { name: /Start walkthrough/ }).click();

  // Scrollytelling: each step morphs the toy index; the last step takes clicks.
  const how = page.locator("#how");
  await how.scrollIntoViewIfNeeded();
  const readout = how.locator(".readout");
  await expect(readout).toContainText("layers", { timeout: 20_000 });
  const steps = how.locator(".step");
  await expect(steps).toHaveCount(6);
  await expect(how.locator(".trace-note")).toHaveCount(6);
  await expect(how.locator(".trace-note").first()).toContainText("29,825 photos");
  await expect(how.locator(".trace-note").last()).toContainText("distinct photos");
  for (let i = 0; i < 5; i++) {
    await steps.nth(i).evaluate((el) => el.scrollIntoView({ block: "center" }));
    await expect(steps.nth(i)).toHaveClass(/active/);
    if (shots && (i === 1 || i === 3)) {
      await page.waitForTimeout(1600);
      await page.screenshot({ path: `${shots}/home-how-${i}.png` });
    }
  }
  await expect(readout).toContainText("true neighbours found", { timeout: 15_000 });

  await steps.nth(5).evaluate((el) => el.scrollIntoView({ block: "center" }));
  await expect(steps.nth(5)).toHaveClass(/active/);
  const canvas = how.locator("canvas");
  await page.waitForTimeout(1200); // the morph settles
  const box = (await canvas.boundingBox())!;
  await canvas.click({ position: { x: box.width * 0.5, y: box.height * 0.72 } });
  await expect(readout).toContainText("true neighbours found", { timeout: 15_000 });
  // Keyboard alternative: arrows move the query.
  await canvas.focus();
  await page.keyboard.press("Shift+ArrowUp");
  await expect(readout).toContainText("true neighbours found", { timeout: 15_000 });
  await how.getByRole("button", { name: "Flat" }).click();
  await how.getByRole("slider").fill("5");
  await expect(how.locator(".controls output")).toHaveText("5");
  if (shots) {
    await page.waitForTimeout(2000);
    await page.screenshot({ path: `${shots}/home-how-5.png` });
  }

  // Phones: nothing may scroll sideways.
  await page.setViewportSize({ width: 360, height: 780 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  await page.setViewportSize({ width: 1440, height: 900 });

  // Unknown addresses get a real "not found" page, with a way back.
  await page.goto("no-such-page");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("drifted out of the graph");
  await expect(page).toHaveTitle(/Page not found/);
  await page.getByRole("link", { name: "Go to the home page" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("A vector database");
  await expect(page.getByRole("button", { name: /Next query/ })).toBeVisible();

  // Navigating by the nav bar is client-side (the engine survives).
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Benchmarks" }).click();
  await expect(page).toHaveURL(/\/benchmarks$/);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Epzero performance measurements");

  if (shots) {
    await page.goto("./");
    await expect(page.getByRole("button", { name: /Next query/ })).toBeVisible();
    await page.getByRole("button", { name: "Switch to light theme" }).click();
    await page.waitForTimeout(3000);
    await page.screenshot({ path: `${shots}/home-light.png` });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(1200);
    await page.screenshot({ path: `${shots}/home-mobile.png` });
    await page.getByRole("button", { name: /Start walkthrough/ }).click();
    await page.locator("#how .step").nth(3).evaluate((el) => el.scrollIntoView({ block: "end" }));
    await page.waitForTimeout(2500);
    await page.screenshot({ path: `${shots}/home-how-mobile.png` });
  }
  expect(errors).toEqual([]);
});

test("the live graph pauses on request and offscreen", async ({ page }) => {
  await page.goto("./");
  const controls = page.locator(".demo-controls");
  await expect(controls).toHaveAttribute("data-running", "true");
  await page.getByRole("button", { name: /Pause demo/ }).click();
  await expect(controls).toHaveAttribute("data-running", "false");
  await page.getByRole("button", { name: /Resume demo/ }).click();
  await expect(controls).toHaveAttribute("data-running", "true");
  await page.locator("#how").scrollIntoViewIfNeeded();
  await expect(controls).toHaveAttribute("data-running", "false");
  await page.evaluate(() => window.scrollTo(0, 0));
  await expect(controls).toHaveAttribute("data-running", "true");
});
