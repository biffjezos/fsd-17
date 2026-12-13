// Service worker bootstrap (the logic is Rust: crates/sw). It lets the page become cross-origin isolated and start without a connection, see crates/sw/src/lib.rs.
// No silent fallback: when the wasm cannot start the page gets an error response that says so, when the network fails the page gets the network error
// (or, for a file of the app that this browser kept, that copy, marked with the header x-fsd-served: cache), and the next request tries again.
importScripts('./pkg-sw/fsd_sw.js');
const WASM = './pkg-sw/fsd_sw_bg.wasm';
// The worker's own code has to come from somewhere before it can run: the network first, the copy kept by this browser when there is no connection.
async function wasmSource() {
  const kept = await caches.open('fsd-sw-code');
  try {
    const r = await fetch(WASM, { cache: 'no-cache' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    await kept.put(WASM, r.clone());
    return r;
  } catch (e) {
    const r = await kept.match(WASM);
    if (r) return r;
    throw e;
  }
}
let ready = null;
const load = () => (ready = ready || wasmSource().then((r) => wasm_bindgen(r)).catch((e) => { ready = null; throw e; }));
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
// A failed request (no connection) is given to the page as the network error it is. A worker that cannot start answers a page load with its
// own text; any other request gets a network error too (the reason is in this worker's console).
self.addEventListener('fetch', (e) => e.respondWith(load().then(() => wasm_bindgen.coi_fetch(e.request), (err) => {
  console.error('FSD service worker could not start:', err);
  if (e.request.mode === 'navigate') return new Response('The service worker could not start (' + e.request.url + '): ' + err, { status: 502, headers: { 'content-type': 'text/plain' } });
  throw err;
})));
