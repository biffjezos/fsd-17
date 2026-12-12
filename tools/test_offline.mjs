// The connection is cut (and comes back) while the app is used, in headless Chromium.
//   node tools/test_offline.mjs <camera.y4m>
// The connection is cut where it hurts: the test server drops every connection while "cut" (page, service worker, workers alike), which is
// what a lost signal looks like to the app; when it is back the test sends the page the `online` event the browser sends then (the
// browser's own offline switch, `context.setOffline`, hung Playwright after the service worker had been stopped). Compute is CPU only (the sandbox's only "card" is a software one, which blocks the page for tens of seconds per picture).
// Limits set BEFORE the first run of this version:
//  1. Live in the Render view, connection cut for 40 s (the service worker stopped meanwhile, as the browser does when it is idle):
//     at least 15 more pictures arrive in the memory, no page error, the page is not reloaded.
//  2. Connection back: the live view goes on (at least 5 more pictures), still no reload, no page error.
//  3. A setting that has to load a network (Depth scene = indoor, not kept in this browser) while the connection is cut: the message says
//     "No connection" (not "HTTP 502"), the networks icon is the failed one, the old network is not claimed to be loaded.
//  4. Connection back: the load starts again by itself, no click and no reload; the download dialog for the indoor network opens (it is
//     not kept) and after "Download" the page says "Networks loaded" for indoor.
//  5. (left out: the map tiles come from tile.openstreetmap.org, which this sandbox's proxy refuses, and a test must not ask for it. The
//     retry of failed tiles (`map::connection_back`) is therefore NOT checked in a browser.)
//  6. (12 Dec 2026, Biff: "the app should start without a network connection, given that everything has been loaded into the browser";
//     this REPLACES the earlier limit that an offline reload shows no app.) A reload while the connection is cut starts the app from the copy
//     this browser kept: the page is there and isolated, the networks that are kept in the browser load ("Networks loaded"), the status line
//     and the networks icon SAY that it runs from the kept copy without a check against the server, no HTTP error text, no page error.
//     When the connection is back the page says to reload; a reload then starts normally (the icon no longer says "kept copy").
//  7. A browser that never had the app (fresh profile) with the connection cut gets no app (the first start needs the network).
//  3/4 above run with the kept copy of weights.json removed first (the case "the manifest was never kept"): with a kept manifest the load
//     goes on to the download dialog instead, which is limit 6's world.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const cam = process.argv[2];
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.onnx': 'application/octet-stream' };
let down = false;
const server = http.createServer((q, r) => {
  if (down) { q.socket.destroy(); return; }
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, permissions: ['camera'] });
await ctx.addInitScript(() => {
  localStorage.setItem('fsd-compute', 'cpu');
  localStorage.setItem('fsd-dev', '1');
  localStorage.setItem('fsd-power', 'full');
  delete window.showSaveFilePicker;
});
const page = await ctx.newPage();
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource|ERR_INTERNET_DISCONNECTED/.test(m.text())) errs.push('console: ' + m.text()); });
let navs = 0;
page.on('framenavigated', (f) => { if (f === page.mainFrame()) navs++; });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const cut = () => { down = true; };
const restore = async () => { down = false; await page.evaluate(() => window.dispatchEvent(new Event('online'))); };
const tap = (sel) => page.dispatchEvent(sel, 'click');
const text = (id) => page.evaluate((i) => document.getElementById(i)?.textContent || '', id);
const pictures = async () => Number(((await text('fsd-status-t')) + ' ' + (await text('pc-out'))).match(/(\d+) pictures? in the memory/)?.[1] || 0);

await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
// the download dialog: act as the user who presses "Download" (kept in the browser, no file)
await page.evaluate(() => {
  const look = () => { const d = document.getElementById('model-dlg'); if (d && d.classList.contains('show')) setTimeout(() => document.getElementById('md-auto')?.click(), 100); };
  new MutationObserver(look).observe(document, { subtree: true, attributes: true, attributeFilter: ['class'] });
});
const loaded = () => page.waitForFunction(() => /Networks loaded|failed|cancel/i.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
await loaded();
check(/Networks loaded/.test(await text('fsd-status-t')), 'start: networks loaded');
navs = 0;

// 1 + 2: live Render
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
await page.waitForFunction(() => /\d+ pictures? in the memory/.test(document.getElementById('fsd-status-t').textContent + document.getElementById('pc-out').textContent), null, { timeout: 120000 });
const p0 = await pictures();
cut();
await page.waitForTimeout(15000);
const cdp = await ctx.newCDPSession(page);
await cdp.send('ServiceWorker.enable').catch(() => {});
await cdp.send('ServiceWorker.stopAllWorkers').catch(() => {});
await page.waitForTimeout(25000);
const p1 = await pictures();
console.log(`pictures before the cut ${p0}, after 40 s cut ${p1}`);
check(p1 - p0 >= 15, `1. live view goes on with the connection cut (+${p1 - p0} pictures)`);
check(errs.length === 0 && navs === 0, `1b. no page error, no reload (errors ${errs.length}, navigations ${navs})`);
await restore();
await page.waitForTimeout(15000);
const p2 = await pictures();
check(p2 - p1 >= 5, `2. connection back: live view goes on (+${p2 - p1} pictures)`);
check(errs.length === 0 && navs === 0, `2b. still no page error, no reload (errors ${errs.length}, navigations ${navs})`);
await tap('#pc-live');
await page.waitForTimeout(3000);

// 3 + 4: a setting that has to load a network, connection cut
await tap('#menu-btn');
// the manifest is normally kept by the service worker (limit 6); remove that copy so that this step meets the "never kept" case
await page.evaluate(async () => { const c = await caches.open('fsd-shell'); for (const k of await c.keys()) if (/weights\.json$/.test(k.url)) await c.delete(k); });
cut();
await page.waitForTimeout(500);
await tap('[data-group=scene][data-value=indoor]');
await page.waitForTimeout(8000);
const msg = (await text('set-msg')) + ' | ' + (await text('fsd-status-t'));
console.log('message while cut:', msg.replace(/\s+/g, ' ').slice(0, 300));
check(/No connection/.test(msg) && !/HTTP 502/.test(msg), '3. the message says "No connection" and not "HTTP 502"');
const icon = await page.evaluate(() => [...document.querySelectorAll('#sbar [title]')].map((e) => e.title + ' ' + e.className).filter((t) => /etwork/.test(t)).join(' ; '));
console.log('networks icon:', icon);
check(/exclamation|fail/i.test(icon), '3b. the networks icon shows the failed state');
await restore();
await page.waitForFunction(() => /Networks loaded/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 120000 }).catch(() => {});
const after = (await text('fsd-status-t')) + ' | ' + (await text('pc-out'));
console.log('after the connection is back:', after.replace(/\s+/g, ' ').slice(0, 300));
check(/Networks loaded/.test(after) && navs === 0, `4. the load started again by itself and the indoor network is loaded (navigations ${navs})`);
check(await page.evaluate(() => document.querySelector('[data-group=scene][data-value=indoor]').classList.contains('active')), '4b. the setting is still indoor');
await page.evaluate(() => document.getElementById('settings')?.classList.contains('show') && document.getElementById('settings-close')?.click());

check(errs.length === 0, `no page errors in 1-4 (${errs.length}) ${errs.slice(0, 3).join(' | ')}`);
// 6: a reload while cut starts from the kept copy (errors counted from here on again, the page is a real page)
errs.length = 0;
cut();
await page.reload();
await page.waitForFunction(() => /Networks loaded|failed|cancel/i.test(document.getElementById('fsd-status-t')?.textContent || ''), null, { timeout: 300000 }).catch(() => {});
const offStatus = (await text('fsd-status-t')) + ' | ' + (await text('pc-out'));
const offIcon = await page.evaluate(() => document.getElementById('sb-net')?.title || '');
const iso = await page.evaluate(() => self.crossOriginIsolated);
console.log('offline start:', offStatus.replace(/\s+/g, ' ').slice(0, 300));
console.log('networks icon:', offIcon);
check(await page.evaluate(() => !!document.getElementById('fsd-status-t')), '6a the app is there with the connection cut');
check(iso, '6b the page is cross-origin isolated (the CPU worker can run)');
check(/Networks loaded/.test(await text('fsd-status-t')), '6c the kept networks load without the server');
check(/copy kept in this browser/.test(offStatus + ' ' + offIcon) && /kept copy|copy kept/i.test(offIcon), '6d the page says it runs from the kept copy (status line or latest message, and the networks icon)');
check(!/HTTP 502/.test(offStatus), '6e no HTTP error text');
check(errs.length === 0, `6f no page error (${errs.length}) ${errs.slice(0, 2).join(' | ')}`);
await restore();
await page.waitForTimeout(1500);
check(/reload/i.test(await text('fsd-status-t')), '6g connection back: the page says to reload for the newest build', (await text('fsd-status-t')).slice(0, 120));
await page.reload();
await page.waitForFunction(() => /Networks loaded|failed|cancel/i.test(document.getElementById('fsd-status-t')?.textContent || ''), null, { timeout: 300000 }).catch(() => {});
check(/Networks loaded/.test(await text('fsd-status-t')), '6h connection back and reloaded: the app starts and the networks load');
check(!/kept in this browser, no connection/.test(await page.evaluate(() => document.getElementById('sb-net')?.title || '')), '6i the icon no longer says "kept copy"');
// 7: never had the app
const fresh = await browser.newContext();
const pf = await fresh.newPage();
cut();
const reached = await pf.goto('http://localhost:' + server.address().port + '/').then(() => true, () => false);
check(!reached, '7 a browser that never had the app gets no app while the connection is cut');
await fresh.close();
await restore();
console.log(fails ? `${fails} CHECK(S) FAILED` : 'ALL PASSED');
await browser.close();
server.close();
process.exit(fails ? 1 : 0);
