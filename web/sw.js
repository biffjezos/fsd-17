// Service worker bootstrap (the logic is Rust: crates/sw). It lets the page become cross-origin isolated, see crates/sw/src/lib.rs.
// No silent fallback: when the wasm cannot start the page gets an error response that says so, when the network fails it gets the network error (and the next request tries again).
importScripts('./pkg-sw/fsd_sw.js');
let ready = null;
const load = () => (ready = ready || wasm_bindgen('./pkg-sw/fsd_sw_bg.wasm').catch((e) => { ready = null; throw e; }));
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
// A failed request (no connection) is given to the page as the network error it is. A worker that cannot start answers a page load with its
// own text; any other request gets a network error too (the reason is in this worker's console).
self.addEventListener('fetch', (e) => e.respondWith(load().then(() => wasm_bindgen.coi_fetch(e.request), (err) => {
  console.error('FSD service worker could not start:', err);
  if (e.request.mode === 'navigate') return new Response('The service worker could not start (' + e.request.url + '): ' + err, { status: 502, headers: { 'content-type': 'text/plain' } });
  throw err;
})));
