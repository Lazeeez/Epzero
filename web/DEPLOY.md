# Deploying epzero.dev

Show the localhost production preview of the landing page, benchmarks and blog to the site owner for review before deploying. Keep preview work local until approved.

## Local preview

Use the OSS checkout. Install Node.js 22, npm, Ninja, CMake, Go (see [go.mod](../cluster/go.mod)) and the Emscripten SDK version in the [site workflow](../.github/workflows/site.yml). Activate the SDK and start at the repository root in a Bash shell.

```bash
scripts/build_wasm.sh
scripts/build_sim_wasm.sh
cd web
npm ci
npm run build
npm run preview -- --port 4173 --strictPort
```

Open the [landing page](http://localhost:4173/), [benchmarks](http://localhost:4173/benchmarks) and [blog](http://localhost:4173/blog). Try a phone-sized viewport, keyboard navigation and a CSV download. Stop the preview with Ctrl+C. For model requests and Worker routes use the [local Worker setup](#running-it-locally-the-way-cloudflare-does).

## Production deployment

The site runs on Cloudflare Workers. Every push to `main` that touches the site builds it, runs
the end-to-end tests, and deploys ([`.github/workflows/site.yml`](../.github/workflows/site.yml)):

| What | Where | Why |
|---|---|---|
| Pages, scripts, styles, fonts, vectors, WebAssembly | Workers static assets (`dist/`) | Served from Cloudflare's edge without running any code; free and unmetered |
| Response headers | [`public/_headers`](public/_headers) | Cross-origin isolation (WebAssembly threads), CSP `frame-ancestors`, HSTS, `nosniff`, one-year caching for hashed bundles |
| The two CLIP models (64 and 89 MB) | R2 bucket `epzero-assets`, served by [`worker/index.js`](worker/index.js) at `/models/*` | Same-origin delivery keeps the page isolated. Plain downloads use the edge cache. Brotli downloads stream directly from R2 on browser cache misses to preserve encoding metadata. |
| `www.epzero.dev` | [`worker/www.js`](worker/www.js) | A 301 to the same path on `epzero.dev` |

Unknown paths get the app's not-found page with a real 404 status; `/try/` redirects to `/try`.

## One-time setup

1. **API token.** In the Cloudflare dashboard: *My Profile → API Tokens → Create Token*, start from
   the *Edit Cloudflare Workers* template, and make sure it has:
   - Account › Workers Scripts › Edit
   - Account › Workers R2 Storage › Edit
   - Account › Account Settings › Read
   - Zone (`epzero.dev`) › Workers Routes › Edit
   - Zone (`epzero.dev`) › DNS › Edit (the custom domains create their own DNS records)
   - Zone (`epzero.dev`) › Zone › Read
2. **Account ID.** On the dashboard's overview page for `epzero.dev`, in the right-hand column.
3. **GitHub secrets.** In the repository: *Settings → Secrets and variables → Actions → New
   repository secret*: `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.
4. **Deploy.** *Actions → site → Run workflow* (or push). The first run creates the R2 bucket,
   deploys both Workers, attaches `epzero.dev` and `www.epzero.dev` (DNS records included),
   uploads the models, and smoke-tests the live site. Later runs upload missing files.
   The smoke test downloads each ONNX file twice with Brotli enabled and compares the
   decoded bytes with the build. A mismatch on the second request can indicate that
   a cached response lost its encoding header.

Without the secrets the Cloudflare job skips itself with a warning; everything else still runs.

Recommended zone settings (*SSL/TLS* and *Speed* in the dashboard): *Always Use HTTPS* on,
*Minimum TLS* 1.2, *Brotli* on (the default). The site sends its own HSTS header, and `.dev`
domains are HTTPS-only in browsers anyway.

## Running it locally the way Cloudflare does

```bash
npm run build
npx wrangler dev                      # http://localhost:8787 with the production routing and headers
# the models, into a local R2 bucket (once):
cd dist && for f in $(find models -type f); do npx wrangler r2 object put "epzero-assets/$f" --file "$f" --local -c ../wrangler.jsonc; done
E2E_BASE_URL=http://localhost:8787/ npx playwright test --project=chromium
```

`npx wrangler deploy --dry-run` checks the configuration without deploying.

## Performance and offline checks

Run these commands in `web/` with the normal WebAssembly and site assets in place.

```sh
npm run build
npx playwright test e2e/performance.spec.ts --project=chromium
npm run preview -- --port 4173 --strictPort
```

While the preview is running, use `node scripts/measure-home.mjs` in another terminal.
It reports three fresh Chromium contexts per profile and their medians. The mobile
profile uses a 390 × 844 viewport, 4× CPU slowdown, 120 ms latency and 4 Mbps
download throughput. Throttling applies to the page. Worker traffic can behave
differently. The script samples layout shifts and long tasks through 2.5 seconds
after the heading and fonts are ready. Local timings exclude production delivery
latency. Use field data to evaluate real visitor experience.

The site workflow runs the Playwright checks on every web build. The data-saver homepage
budget is 500,000 bytes including 150,000 bytes of JavaScript. The test counts
unique local files, using gzip for text and original sizes for compressed fonts and
images. Wire totals will vary with caching, headers and server compression. The
network checks include service worker activity. Keep the precache limited to the
shell, leave the walkthrough and lab behind their buttons, and verify that visiting
the playground and changing tabs never start encoder downloads. Offline use
requires loading the desired feature online first.

The homepage uses the live WebAssembly photo index and the shared WebGL scene.
A normal visit downloads the photo index (about 20 MB). Reduced-motion and
data-saver visitors, and browsers reporting 3G or slower, start with an explicit opt-in. The scene and automatic searches
pause offscreen, on hidden tabs and on request. The CLIP encoders stay on demand.
The six-step walkthrough runs the actual WebAssembly index. The playground
preview ranks 24 curated CLIP photo vectors with a cosine scan. It is a teaching
sample and must stay separate from performance and recall evidence. Rebuild the
sample with `python scripts/preview-sample.py` (NumPy required) when changing
the collection or example vectors. Check in the updated
`src/lib/engine/preview-sample.json` with those inputs.

## Search engines

What the site already does: every page's HTML has its own title, description, canonical address,
link-preview tags and a no-JavaScript fallback with its heading and links; there is structured
data (`WebSite`, `WebApplication`, `Person`), a sitemap written at each build with the build date,
`robots.txt` pointing at it, and a `noindex` 404 page ([`e2e/seo.spec.ts`](e2e/seo.spec.ts) tests
all of it). To get it indexed:

1. **Google Search Console** (search.google.com/search-console): *Add property → Domain →
   `epzero.dev`*. For a domain on Cloudflare, Google offers to add its verification TXT record
   for you; otherwise add the `google-site-verification=...` TXT record under *DNS* in Cloudflare
   (name `@`), then *Verify*.
2. *Sitemaps*: submit `https://epzero.dev/sitemap.xml`.
3. *URL inspection*: inspect `https://epzero.dev/`, `/try`, `/benchmarks`, `/cluster` and `/play`,
   and *Request indexing* for each. Indexing usually takes a few days.
4. **Bing Webmaster Tools** (bing.com/webmasters): *Import from Google Search Console*. That covers
   Bing, DuckDuckGo and Yahoo too.
5. **Cloudflare → Caching → Configuration → Crawler Hints**: on. Cloudflare then tells search
   engines (IndexNow) when pages change, so updates are picked up without waiting for a crawl.
6. Check the structured data with Google's Rich Results Test (search.google.com/test/rich-results).
7. Links from elsewhere are what search engines weigh most for a new domain: put `epzero.dev` in
   the GitHub repository's *About → Website* field, on LinkedIn and your résumé, and in posts that
   share the project.
