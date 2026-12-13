import { expect, test } from "@playwright/test";

test("article payload arithmetic and the linked private system comparison", async ({page}) => {
  await page.setViewportSize({width: 360, height: 800});
  await page.goto("blog");
  const estimate = page.getByRole("region", {name:"Estimate your vector payload"});
  await expect(estimate).toContainText("3.528 GB");
  await estimate.getByLabel("Vectors").fill("100");
  await estimate.getByLabel("Dimensions").fill("3");
  await expect(estimate.locator(".combined")).toContainText("1.4 KB");
  await estimate.getByLabel("Vectors").fill("-1");
  await expect(estimate).toContainText("Enter whole numbers");
  await estimate.getByRole("button", {name:"Reset"}).click();
  await expect(estimate).toContainText("392 MB");
  await page.getByRole("link",{name:"Open these settings"}).click();
  await expect(page.getByRole("combobox", {name: "Dataset",exact: true})).toHaveValue("fashion");
  await expect(page.getByRole("combobox", {name: "Neighbours",exact: true})).toHaveValue("100");
  await expect(page.locator("#pro-benchmarks tbody tr").first()).toContainText("11,045");
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

test("rank the same qualifying settings and reopen a copied comparison", async ({page}) => {
  await page.addInitScript(()=>Object.defineProperty(navigator, "clipboard", {value:{
    writeText: async (link:string) => sessionStorage.setItem("testLink", link)
  }}));
  await page.goto("benchmarks?dataset=fashion&k=100&recall=0.95");
  const rank = page.getByLabel("Rank by");
  const first = page.locator("#pro-benchmarks tbody tr").first();
  await expect(first).toContainText("Pro SAH4-half");
  await rank.selectOption("recall");
  await expect(first).toContainText("99.38");
  await rank.selectOption("p99");
  await expect(first).toContainText("0.164");
  await rank.selectOption("seconds");
  await expect(first).toContainText("4.08");
  await page.getByRole("button",{name:"Copy link ↗"}).click();
  await expect(page.getByText("Link copied ✓")).toBeVisible();
  await page.goto(await page.evaluate(()=>sessionStorage.getItem("testLink")!));
  await expect(rank).toHaveValue("seconds");
  await expect(first).toContainText("4.08");
});
