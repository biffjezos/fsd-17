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
//  6. A reload of the page while the connection is cut shows the browser's own offline page or a message, never an empty app that
//     claims to run (the page's own status line does not exist), and after the connection is back and a reload the app starts.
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
// 6: reload while cut (Chrome's own error page is a document of the page: the init script that touches localStorage fails there, which is
// the test's doing, so errors are counted only up to here)
cut();
await page.reload().catch(() => {});
await page.waitForTimeout(3000);
const hasApp = await page.evaluate(() => !!document.getElementById('fsd-status-t')).catch(() => false);
console.log('offline reload: app present =', hasApp, '; page text =', (await page.evaluate(() => document.body?.innerText?.slice(0, 120)).catch(() => '?')).replace(/\s+/g, ' '));
check(!hasApp, '6. a reload while cut does not show an app that cannot work');
await restore();
await page.reload();
await page.waitForFunction(() => /Networks loaded|failed|cancel/i.test(document.getElementById('fsd-status-t')?.textContent || ''), null, { timeout: 300000 }).catch(() => {});
check(/Networks loaded/.test(await text('fsd-status-t')), '6b. connection back and reloaded: the app starts and the networks load');
console.log(fails ? `${fails} CHECK(S) FAILED` : 'ALL PASSED');
await browser.close();
server.close();
process.exit(fails ? 1 : 0);
