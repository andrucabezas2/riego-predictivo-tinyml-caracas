const CACHE_NAME = "tinyml-riego-v11";
const ASSETS = [
  "/",
  "/static/styles.css",
  "/static/app.js",
  "/static/js/main.js",
  "/static/js/state.js",
  "/static/js/api.js",
  "/static/js/ui.js",
  "/static/js/charts.js",
  "/static/manifest.json"
];

self.addEventListener("install", (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS))
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.url.includes("/api/")) return;
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
