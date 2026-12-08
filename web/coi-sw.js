// Service worker: (1) keeps the app files and the onnxruntime files in a cache so the app starts without the network,
// (2) with "?coi" in its URL also adds the headers that make the page cross-origin isolated (multi-threaded WebAssembly).
// "credentialless" lets third-party files (onnxruntime from jsDelivr, models from Hugging Face) keep loading.
// Models are cached by the page itself (Cache API), so they are not touched here.
const CACHE = 'birdseye-app-v1';
const COI = false;   // cross-origin isolation (multi-thread wasm) is not used
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

function isolate(res) {
  if (!COI || res.status === 0) return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Embedder-Policy', 'credentialless');
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  const url = new URL(req.url);
  const own = url.origin === self.location.origin;
  const ort = url.hostname === 'cdn.jsdelivr.net';           // versioned files: cache first
  const cacheable = req.method === 'GET' && !req.headers.has('range') && (own || ort) && !url.pathname.endsWith('.onnx');
  if (!cacheable) {
    if (COI) e.respondWith(fetch(req).then(isolate).catch(() => Response.error()));
    return;
  }
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    if (ort) { const hit = await cache.match(req); if (hit) return isolate(hit); }
    try {
      const res = await fetch(req);
      if (res.ok && res.type !== 'opaque') cache.put(req, res.clone()).catch(() => {});
      return isolate(res);
    } catch (err) {
      const hit = await cache.match(req);      // offline: the last good copy
      return hit ? isolate(hit) : Response.error();
    }
  })());
});
