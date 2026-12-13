// Run against a production preview with the machine otherwise idle.
// Diagnostic timing only. CI gates the deterministic asset and network budgets.
import { chromium } from "@playwright/test";

const url = process.env.E2E_BASE_URL || "http://localhost:4173/";
const median = values => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];

async function measure(browser, mobile) {
  const context = await browser.newContext({
    viewport: mobile ? { width: 390, height: 844 } : { width: 1440, height: 900 },
    isMobile: mobile, hasTouch: mobile,
  });
  try {
    const page = await context.newPage();
    if (mobile) {
      const cdp = await context.newCDPSession(page);
      await cdp.send("Network.enable");
      await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
      await cdp.send("Network.emulateNetworkConditions", {
        offline: false, latency: 120, downloadThroughput: 500000, uploadThroughput: 125000,
      });
    }
    await page.addInitScript(() => {
      window.metrics = { lcpMs: 0, cls: 0, longestTaskMs: 0 };
      function observe(type, callback) {
        new PerformanceObserver(list => list.getEntries().forEach(callback)).observe({ type, buffered: true });
      }
      observe("largest-contentful-paint", entry => window.metrics.lcpMs = Math.round(entry.startTime));
      observe("layout-shift", entry => {
        if (!entry.hadRecentInput) window.metrics.cls += entry.value;
      });
      observe("longtask", entry => {
        window.metrics.longestTaskMs = Math.max(window.metrics.longestTaskMs, Math.round(entry.duration));
      });
    });
    await page.goto(url);
    await page.locator("h1").waitFor();
    await page.evaluate(() => document.fonts.ready.then(() => true));
    await page.waitForTimeout(2500);
    const metrics = await page.evaluate(() => ({
      fcpMs: Math.round(performance.getEntriesByName("first-contentful-paint")[0]?.startTime),
      ...window.metrics,
    }));
    if (!metrics.lcpMs || !metrics.fcpMs) throw new Error("Missing paint metrics");
    return metrics;
  } finally {
    await context.close();
  }
}

const browser = await chromium.launch();
try {
  for (const mobile of [true, false]) {
    const runs = [];
    for (let i = 0; i < 3; i++) runs.push(await measure(browser, mobile));
    const medians = Object.fromEntries(Object.keys(runs[0]).map(key => [key, median(runs.map(run => run[key]))]));
    console.log(JSON.stringify({ url, mobile, runs, medians }, null, 2));
  }
} finally {
  await browser.close();
}
