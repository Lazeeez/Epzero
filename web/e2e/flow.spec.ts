import { expect, test } from "@playwright/test";

test("deployment pulses continue, pause offscreen, and move vertically on phones", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("./#architecture");
  const section = page.locator("#architecture");
  const first = section.locator("li").first();
  const state = () => first.evaluate(el => {
    const css = getComputedStyle(el, "::after");
    return { play: css.animationPlayState, pos: css.backgroundPosition, count: css.animationIterationCount };
  });
  await expect.poll(async () => (await state()).play).toBe("running");
  await expect.poll(async () => (await state()).count).toBe("infinite");
  // The previous connector exhausted its two cycles in under five seconds.
  await page.waitForTimeout(5200);
  const after = await state();
  await expect.poll(async () => (await state()).pos).not.toBe(after.pos);
  await section.getByRole("button", {name:"Pause flow"}).click();
  await expect.poll(async () => (await state()).play).toBe("paused");
  await page.waitForTimeout(100);
  const paused = await state();
  await page.waitForTimeout(300);
  expect((await state()).pos).toBe(paused.pos);
  await section.getByRole("button", {name:"Resume flow"}).click();
  await expect.poll(async () => (await state()).pos).not.toBe(paused.pos);
  await page.locator("#uses").evaluate(el => el.scrollIntoView());
  await expect.poll(async () => (await state()).play).toBe("paused");
  await page.setViewportSize({width:390,height:844});
  await first.evaluate(el => el.scrollIntoView({block:"center"}));
  await expect.poll(async () => (await state()).play).toBe("running");
  const mobile = await state();
  expect(mobile.pos).toMatch(/^0(px|%) /);
  await expect.poll(async () => (await state()).pos).not.toBe(mobile.pos);
  await page.emulateMedia({reducedMotion:"reduce"});
  await expect(section.locator(".flow-control")).toBeHidden();
  await expect.poll(() => first.evaluate(el => getComputedStyle(el,"::after").animationName)).toBe("none");
});

test("the workload advisor separates payload limits and measured p99", async ({page}) => {
  test.setTimeout(45_000);
  await page.goto("benchmarks#advisor");
  const advisor=page.locator("#advisor");
  await expect(advisor.locator("h2")).toBeInViewport();
  await expect(advisor.locator(".answer")).toContainText("Pro auto");
  await advisor.getByLabel("Vectors", {exact:true}).fill("100000000");
  await advisor.getByLabel("Dimensions", {exact:true}).fill("768");
  await expect(advisor.locator(".capacity")).toContainText("320 GB");
  await expect(advisor.locator(".capacity")).toContainText("627.2 GB");
  await advisor.getByLabel("Graph links").fill("32");
  await expect(advisor.locator(".capacity")).toContainText("25.6 GB");
  await advisor.locator("section[aria-labelledby=payload]").getByRole("button", {name:"Reset"}).click();
  await advisor.getByLabel("Available RAM").fill("0.5");
  await expect(advisor.locator(".advice")).toContainText("Only the 4-bit payload");
  await advisor.getByLabel("Available RAM").fill("0.1");
  await expect(advisor.locator(".advice")).toContainText("entire budget");
  await advisor.getByLabel("Available RAM").fill("2");
  await expect(advisor.locator(".advice")).toContainText("Full vectors leave no space");
  await advisor.getByLabel("p99 budget").fill("0.001");
  await expect(advisor.locator(".answer")).toContainText("No reported Epzero setting");
  await advisor.getByLabel("p99 budget").fill("");
  await expect(advisor.locator(".answer")).toContainText("positive");
  await advisor.getByLabel("p99 budget").fill("100");
  await advisor.getByLabel("Reference data").selectOption({label:"GIST"});
  await advisor.getByLabel("Results per query").selectOption({label:"100"});
  await expect(advisor.locator(".answer")).toContainText("1,560");
  await advisor.getByRole("link",{name:/Compare all configurations/}).click();
  await expect(page.locator("#pilot-title")).toBeInViewport();
  await expect(page.locator("#pro-benchmarks tbody tr").first()).toContainText("1,560");
});

test("the rebuild chart and the detailed benchmark agree", async ({ page }) => {
  await page.goto("blog#build-variation");
  const note = page.locator("#build-variation");
  await expect(note.locator("h2")).toBeInViewport();
  await expect(note.locator("li")).toHaveCount(5);
  await expect(note.locator("li").first()).toContainText("1,503–1,535");
  await note.getByLabel("Search depth").selectOption({label:"Top 100"});
  await expect(note.locator("li").first()).toContainText("Glass");
  await note.getByLabel("Server dataset").selectOption({label:"GIST"});
  await expect(note.locator("li").first()).toContainText("1,560");
  await note.getByRole("link",{name:/Compare achieved recall/}).click();
  await expect(page.locator("#pro-benchmarks tbody tr").first()).toContainText("1,560");
});
