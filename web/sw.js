// Service worker bootstrap (the logic is Rust: crates/sw). It lets the page become cross-origin isolated, see crates/sw/src/lib.rs.
// No silent fallback: when the wasm or the fetch fails, the page gets an error response that says so (and the next request tries again).
importScripts('./pkg-sw/fsd_sw.js');
let ready = null;
const load = () => (ready = ready || wasm_bindgen('./pkg-sw/fsd_sw_bg.wasm').catch((e) => { ready = null; throw e; }));
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => e.respondWith(load().then(() => wasm_bindgen.coi_fetch(e.request)).catch((err) => new Response('Service worker error for ' + e.request.url + ': ' + err, { status: 502, headers: { 'content-type': 'text/plain' } }))));
