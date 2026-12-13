// Client-side routing for the pages, with the View Transitions API for page changes.
// Paths are relative to the site's base (e.g. /Epzero/).

export type Route = "home" | "try" | "download" | "play" | "cluster" | "benchmarks" | "blog" | "notfound";

const BASE = import.meta.env.BASE_URL.replace(/\/$/, "");

const ROUTES: Record<string, Route> = { "": "home", "/": "home", "/try": "try", "/download": "download", "/play": "play", "/cluster": "cluster", "/benchmarks": "benchmarks", "/blog": "blog" };

function parse(pathname: string): { route: Route; hash: string } {
  let path = pathname.startsWith(BASE) ? pathname.slice(BASE.length) : pathname;
  path = path.replace(/\/index\.html$/, "").replace(/\/$/, "");
  // Unknown paths get a real "not found" page rather than silently showing the landing page.
  return { route: ROUTES[path] ?? "notfound", hash: location.hash };
}

class Router {
  route = $state<Route>(parse(location.pathname).route);

  href(route: Route, hash = ""): string {
    const path = route === "home" ? "/" : `/${route}`;
    return `${BASE}${path}${hash}`;
  }

  go(route: Route, hash = "") {
    const url = this.href(route, (route === this.route ? location.search : "") + hash);
    if (url === location.pathname + location.search + location.hash) {
      if (hash) this.apply(route, hash);
      else window.scrollTo(0, 0);
      return;
    }
    const update = () => {
      history.pushState({}, "", url);
      this.apply(route, hash);
    };
    // WebKit can crash when snapshotting the interactive photo scene on exit.
    const animate = route !== this.route && this.route !== "try" && !matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (animate && "startViewTransition" in document) {
      (document as Document & { startViewTransition(cb: () => void): unknown }).startViewTransition(update);
    } else {
      update();
    }
  }

  private pendingAnchor?: MutationObserver;

  private apply(route: Route, hash: string) {
    const changed = route !== this.route;
    this.route = route;
    queueMicrotask(() => {
      // A route chunk can arrive after this microtask. Wait for the actual anchor
      // before scrolling and stop watching on the next navigation.
      this.pendingAnchor?.disconnect();
      let target: Element | null = null;
      try {
        const id = decodeURIComponent(hash.slice(1));
        target = id ? document.getElementById(id) : null;
        if (id && !target) {
          const observer = new MutationObserver(() => {
            const anchor = document.getElementById(id);
            if (anchor) {
              observer.disconnect();
              anchor.scrollIntoView({ behavior: "instant" });
            }
          });
          this.pendingAnchor = observer;
          observer.observe(document.getElementById("main")!, { childList: true, subtree: true });
          setTimeout(() => observer.disconnect(), 5000);
        }
      } catch {
        target = null; // not a valid selector (e.g. a stray #fragment)
      }
      if (target) target.scrollIntoView({ behavior: changed || matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "start" });
      else if (changed) window.scrollTo({ top: 0, behavior: "instant" });
      // Screen readers: move focus to the new page's content, as a full page load would.
      if (changed) document.getElementById("main")?.focus({ preventScroll: true });
    });
  }

  /** Intercepts same-site link clicks and history navigation. Call once. */
  start() {
    if (location.hash) this.apply(this.route, location.hash);
    addEventListener("popstate", () => this.apply(parse(location.pathname).route, location.hash));
    document.addEventListener("click", (event) => {
      if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const anchor = (event.target as Element).closest("a");
      if (!anchor || anchor.target || anchor.hasAttribute("download") || anchor.origin !== location.origin) return;
      if (!anchor.pathname.startsWith(BASE) || anchor.search) return;
      event.preventDefault();
      const next = parse(anchor.pathname);
      this.go(next.route, anchor.hash);
    });
  }
}

export const router = new Router();
