// What the user sees when a setting cannot be applied, in the isolated (threaded) page, with REAL mouse clicks:
//   1. WebGPU click without an adapter: the real error in the settings window, the choice kept, no reload
//   2. a full browser storage: a setting says NOT SAVED instead of silently vanishing
//   3. the downloaded networks are kept in the browser: a second start downloads no weights file
//   5. the source (camera / video file) and every element switch of the screen survive a reload
//   4. the networks load at start-up, not from a view click
//   node tools/test_settings_feedback.mjs
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.gz': 'application/gzip' };
let weightDownloads = 0;
const server = http.createServer((q, r) => {
  if (q.url.includes('.onnx')) weightDownloads++;
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const url = 'http://localhost:' + server.address().port + '/';
const browser = await chromium.launch();
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-dev')) localStorage.setItem('fsd-dev', '1'); if (!localStorage.getItem('fsd-compute')) localStorage.setItem('fsd-compute', 'cpu'); }); // headless Chromium has navigator.gpu but no adapter: Auto would report that error
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errs = []; page.on('pageerror', (e) => errs.push(e.message));
const ready = async () => {
  await page.waitForFunction(() => crossOriginIsolated || !navigator.serviceWorker, null, { timeout: 60000 });
  await page.waitForFunction(() => document.getElementById('pc-out')?.textContent.length > 0 && document.body.classList.contains('ready'), null, { timeout: 60000 });
};
await page.goto(url); await ready();
const msg = () => page.textContent('#set-msg');
const openDev = async () => { await page.click('#menu-btn'); await page.click('.fsd-nav[data-pane=dev]'); };

// 4. start-up loading: the depth network is loaded without any view click (Phone sizes to keep it short)
await page.evaluate(() => { localStorage.setItem('fsd-depthsize', '0'); localStorage.setItem('fsd-segsize', '0'); });
await page.reload(); await ready();
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
check(/Networks loaded/.test(await page.textContent('#fsd-status-t')), 'networks load at start-up without a click: ' + (await page.textContent('#fsd-status-t')));

// 3. the weights stay in the browser
const first = weightDownloads;
check(first >= 1, 'first start fetched the depth graph from this server (the weights come from their original source) (' + first + ' files)');
await page.reload(); await ready();
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
check(weightDownloads === first, 'second start downloaded no weights file (' + (weightDownloads - first) + ' more)');

// 2. full storage
await openDev();
await page.evaluate(() => { let n = 0; for (let size = 1 << 20; size >= 1; size >>= 1) { for (;;) { try { localStorage.setItem('junk' + n++, 'x'.repeat(size)); } catch (e) { break; } } } });
await page.click('[data-group=motion][data-value=on]');
check(/NOT SAVED/.test(await msg()) && await page.isVisible('#set-msg'), 'full storage: the settings window says NOT SAVED: ' + (await msg()).slice(0, 90));
await page.evaluate(() => { for (const k of Object.keys(localStorage)) if (k.startsWith('junk')) localStorage.removeItem(k); });

// 1. WebGPU click
await page.click('[data-group=motion][data-value=off]');
await page.locator('#btn-gpu').scrollIntoViewIfNeeded();
await page.click('#btn-gpu');
// Compute no longer reloads the page (both places live in it). Headless Chromium has navigator.gpu but no adapter, so the click must show the REAL
// error inside the open settings window, keep the choice (no fallback to the CPU) and not reload.
await page.waitForFunction(() => /WebGPU could not start|no WebGPU adapter/.test(document.getElementById('set-msg').textContent), null, { timeout: 120000 }).catch(() => {});
check(/WebGPU could not start|no WebGPU adapter/.test(await msg()) && await page.isVisible('#set-msg'), 'WebGPU click: the adapter error shows in the settings window: ' + (await msg()).slice(0, 120));
check(await page.evaluate(() => document.querySelector('#settings')?.classList.contains('show')), 'the settings window is still open (no reload)');
check(await page.evaluate(() => localStorage.getItem('fsd-compute')) === 'gpu', 'compute=gpu stored (no fallback to the CPU)');
check(await page.evaluate(() => localStorage.getItem('fsd-motion')) === 'off', 'other setting stored');
// 5. source and element switches
await page.evaluate(() => localStorage.setItem('fsd-compute', 'cpu'));
await page.reload(); await ready();
await openDev();
await page.click('[data-group=source][data-value=file]');
await page.click('.fsd-nav[data-pane=view]');
await page.click('#sw-ui-menu', { force: true });
await page.click('#sw-ui-hint', { force: true });
await page.reload(); await ready();
check(await page.evaluate(() => localStorage.getItem('fsd-source')) === 'file', 'source file stored');
check(await page.evaluate(() => document.querySelector('[data-group=source][data-value=file]').classList.contains('active')), 'source file shown active after the reload');
check(await page.evaluate(() => getComputedStyle(document.getElementById('menu-btn')).opacity) === '0', 'menu button invisible when switched off');
check(await page.evaluate(() => getComputedStyle(document.getElementById('hint')).display) === 'none', 'hint hidden when switched off');
for (const k of ['ui-menu', 'ui-unit', 'ui-hint', 'ui-qclock', 'ui-qdate', 'ui-qplayer', 'ui-qtitle']) check(await page.evaluate((k) => !!document.getElementById('sw-' + k), k), 'switch for ' + k + ' exists');
check(errs.length === 0, 'no page errors ' + errs.join('|'));
await browser.close(); server.close();
console.log(fails ? fails + ' FAILED' : 'all passed');
process.exit(fails ? 1 : 0);
