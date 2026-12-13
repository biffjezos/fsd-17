// Service worker bootstrap (the logic is Rust: crates/sw). It lets the page become cross-origin isolated and start without a connection, see crates/sw/src/lib.rs.
// No silent fallback: when the wasm cannot start the page gets an error response that says so, when the network fails the page gets the network error
// (or, for a file of the app that this browser kept, that copy, marked with the header x-fsd-served: cache), and the next request tries again.
// The glue (JavaScript) and the wasm are two files that must come from the SAME build. The deploy writes the commit into BUILD (Pages workflow,
// "Assemble static site"), so every deploy changes this file, the browser installs a new worker, and both files are asked for under that build's
// own address (?v=): no HTTP-cache copy of an older glue can pair with a newer wasm. The wasm is kept per build and an installed worker only
// ever uses its own build's copy (an older worker that fetched the wasm fresh on every start got a NEWER wasm with its OLDER glue after a
// deploy: "LinkError: ... function import requires a callable").
const BUILD = '__BUILD__';
importScripts('./pkg-sw/fsd_sw.js?v=' + BUILD);
const WASM = './pkg-sw/fsd_sw_bg.wasm?v=' + BUILD;
// The worker's own code: this build's copy kept in the browser, else the network (once; then it is kept). Other builds' copies are removed when this worker takes over (the one still running may need its own).
async function wasmSource() {
  const kept = await caches.open('fsd-sw-code');
  const have = await kept.match(WASM);
  if (have) return have;
  const r = await fetch(WASM);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  await kept.put(WASM, r.clone());
  return r;
}
let ready = null;
const load = () => (ready = ready || wasmSource().then((r) => wasm_bindgen(r)).catch((e) => { ready = null; throw e; }));
self.addEventListener('install', (e) => e.waitUntil(wasmSource().then(() => self.skipWaiting())));
self.addEventListener('activate', (e) => e.waitUntil((async () => {
  const kept = await caches.open('fsd-sw-code');
  for (const k of await kept.keys()) if (k.url !== new URL(WASM, self.location).href) await kept.delete(k);
  await self.clients.claim();
})()));
// A failed request (no connection) is given to the page as the network error it is. A worker that cannot start answers a page load with its
// own text; any other request gets a network error too (the reason is in this worker's console).
self.addEventListener('fetch', (e) => e.respondWith(load().then(() => wasm_bindgen.coi_fetch(e.request), (err) => {
  console.error('FSD service worker could not start:', err);
  if (e.request.mode === 'navigate') return new Response('The service worker could not start (' + e.request.url + '): ' + err, { status: 502, headers: { 'content-type': 'text/plain' } });
  throw err;
})));
