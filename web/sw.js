// Service worker bootstrap (the logic is Rust: crates/sw). It lets the page become cross-origin isolated, see crates/sw/src/lib.rs.
importScripts('./pkg-sw/fsd_sw.js');
const ready = wasm_bindgen('./pkg-sw/fsd_sw_bg.wasm');
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => e.respondWith(ready.then(() => wasm_bindgen.coi_fetch(e.request)).catch(() => fetch(e.request))));
