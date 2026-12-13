import { expect, test } from "@playwright/test";

test.use({ reducedMotion: "reduce" });

test("the example map ranks the nearest items and follows pointer and keyboard input", async ({page}) => {
  await page.goto("./#uses");
  const example = page.locator("#uses");
  await expect(example.locator("li").first()).toContainText("Refund eligibility");
  await expect(example.locator("li").first()).toContainText("33.5");
  await example.getByRole("button", {name: "Product search"}).click();
  await expect(example.locator("li").first()).toContainText("Packable rain shell");
  await example.getByRole("combobox").selectOption({label: "Shoes for muddy paths"});
  await expect(example.locator("li").first()).toContainText("Trail running shoes");
  const map = example.getByRole("button", {name:/Move the query/});
  const box = (await map.boundingBox())!;
  await map.click({position: {x: 273 * box.width/500, y: 243 * box.height/350}});
  await expect(example.locator("li").first()).toContainText("Hydration vest");
  const first = await example.locator("li").first().innerText();
  await map.press("ArrowLeft");
  await expect(example.locator("li").first()).not.toHaveText(first);
  await example.getByRole("button", {name:"Recommendations"}).click();
  await expect(example.getByRole("combobox")).toHaveValue("2");
  await expect(example.locator("li").first()).toContainText("Blue notes");
});

test("changing depth reveals a different leader and preserves the comparison on the benchmarks page", async ({page}) => {
  await page.goto("./#evidence");
  const section = page.locator("#evidence");
  const first = section.locator("tbody tr").first();
  await expect(first).toContainText("Pro auto");
  await section.getByRole("combobox", {name:"Neighbours"}).selectOption({label:"Top 100"});
  await expect(first).toContainText("Glass");
  await section.getByRole("combobox", {name:"Dataset"}).selectOption({label:"GIST"});
  await expect(first).toContainText("1,560");
  await section.getByRole("link", {name:/Explore these results/}).click();
  await expect(page.locator("#pro-benchmarks tbody tr").first()).toContainText("1,560");
  const cost = page.getByRole("region", {name:"What does higher recall cost?"});
  await cost.getByRole("combobox").selectOption({label:"Glass SQ4"});
  await expect(cost).toContainText("Qualified in");
  await cost.getByRole("button", {name:/^99%/}).click();
  await expect(page.getByLabel("Recall floor")).toHaveValue("0.99");
  await expect(page.locator("#pilot-title")).toBeInViewport();
});

test("chapter links, example code, edition guidance and OSS contribution paths", async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator,"clipboard", {value:{
    writeText: (s:string) => sessionStorage.setItem("testCopy",s)
  }}));
  await page.goto("./");
  const nav = page.getByRole("navigation",{name:"Product tour"});
  await nav.getByText("Get started", {exact:true}).click();
  await expect(page.locator("#start")).toBeInViewport();
  await page.getByRole("button", {name:/Find matches/}).click();
  await expect(page.locator("#start .active")).toContainText("index.search");
  await page.getByRole("button",{name:"Copy Python"}).click();
  expect(await page.evaluate(()=>sessionStorage.getItem("testCopy"))).toMatch(/import epzero[\s\S]*print\(labels\[0\]\)/);
  await nav.getByRole("link",{name:"Pro",exact:true}).click();
  const pro = page.locator("#pro");
  await pro.locator("summary").nth(1).click();
  await expect(pro.getByText(/MmapOverlay records/)).toBeVisible();
  await nav.getByRole("link",{name:"Contribute",exact:true}).click();
  const oss = page.locator("#contribute");
  await expect(oss).toBeInViewport();
  await oss.getByRole("button",{name:"Change the engine"}).click();
  await expect(oss.locator("pre")).toContainText("ctest");
  await expect(oss.getByRole("link",{name:/Contribution guide/})).toHaveAttribute("href",/CONTRIBUTING.md$/);
  await oss.getByRole("button",{name:"Improve the docs"}).click();
  await expect(oss.locator("pre")).toContainText("README.md");
});

test("opening an OSS chapter skips the photo index until an on-device comparison is requested", async ({page, context}) => {
  await page.emulateMedia({reducedMotion:"no-preference"});
  const paths = new Set<string>();
  context.on("request", r => paths.add(new URL(r.url()).pathname));
  await page.goto("./#contribute");
  await expect(page.locator("#contribute")).toBeInViewport();
  await page.waitForTimeout(450);
  await expect(page.locator("#contribute")).toBeInViewport();
  expect([...paths].filter(path => /graph-scene|\/data\/|\.wasm$/.test(path))).toEqual([]);
  await page.getByRole("navigation",{name:"Product tour"}).getByRole("link",{name:"How it works"}).click();
  await page.getByRole("button",{name:/Run comparison/}).click();
  await expect(page.locator("#problem .facts")).toContainText("Speed ratio",{timeout:90000});
});
