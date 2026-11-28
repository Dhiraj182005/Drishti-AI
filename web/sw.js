// Service worker: makes Drishti installable and lets the app screen open even on a bad connection.
// Strategy: network first (so updates show up immediately), cached copy as fallback.
// Only the app's own files are cached; the WebSocket and API calls always go to the server.

const CACHE = "drishti-v1";
const APP_SHELL = ["./", "index.html", "app.js", "style.css", "manifest.json", "icons/icon-192.png", "icons/icon-512.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(APP_SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  const isApi = ["/ws/", "/debug/", "/health", "/docs", "/openapi.json"].some((p) => url.pathname.startsWith(p));
  if (event.request.method !== "GET" || url.origin !== location.origin || isApi) return;

  event.respondWith(
    fetch(event.request)
      .then((response) => {
        const copy = response.clone();
        caches.open(CACHE).then((cache) => cache.put(event.request, copy));
        return response;
      })
      .catch(() => caches.match(event.request)),
  );
});
