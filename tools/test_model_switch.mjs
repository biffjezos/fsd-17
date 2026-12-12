// The three depth sizes live in the browser side by side (Biff, 12 Dec 2026): once a size has been downloaded (or loaded from a file) switching to it
// and back never asks and never downloads again.   node tools/test_model_switch.mjs
// Limits, written BEFORE the first run:
//   1 first use of each size (196, 266, 518) asks once (the test presses "Download and save to file") and downloads that file once
//   2 after all three are in the browser, switching 266 -> 196 -> 518 -> 266 -> 196 shows no dialog and fetches no .onnx file from the server
//   3 every switch ends with "Networks loaded"; the time of each switch is printed (no limit)
//   4 no page errors
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };
const gets = {};
const server = http.createServer((q, r) => {
  const f = path.join(web, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    if (f.endsWith('.onnx') && q.headers.range) { r.statusCode = 206; r.setHeader('content-range', `bytes 0-0/${d.length}`); r.end(d.subarray(0, 1)); return; }
    if (f.endsWith('.onnx')) gets[path.basename(f)] = (gets[path.basename(f)] || 0) + 1;
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
let failed = 0;
const check = (ok, what, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + what + (extra ? ' | ' + extra : '')); if (!ok) failed++; };
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, acceptDownloads: true });
await ctx.addInitScript(() => { localStorage.setItem('fsd-compute', 'cpu'); localStorage.setItem('fsd-segsize', '0'); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS);
const errors = []; page.on('pageerror', (e) => errors.push(e.message));
let dialogs = [];
let open = false;
await page.exposeFunction('seenDialog', (n, shown) => { if (shown && !open) dialogs.push(n); open = shown; });
await page.addInitScript(() => { new MutationObserver(() => { const d = document.getElementById('model-dlg'); if (d) window.seenDialog(document.getElementById('md-title').textContent, d.classList.contains('show')); }).observe(document, { subtree: true, attributes: true, attributeFilter: ['class'] }); });
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
const loaded = () => page.waitForFunction(() => /Networks loaded|failed|cancelled/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
const pick = async (v) => { await page.evaluate(() => { document.getElementById('fsd-status-t').textContent = ''; }); await page.dispatchEvent('[data-group=depthsize][data-value="' + v + '"]', 'click'); await page.waitForTimeout(300); await loaded(); };
await loaded();
const names = { 0: 'depth_outdoor_small_196.onnx', 1: 'depth_outdoor_small_266.onnx', 2: 'depth_outdoor_small_518.onnx' };
const WEIGHTS = 'depth_anything_v2_metric_outdoor_small.safetensors'; // the three sizes share this one file
for (const v of [0, 2]) await pick(v);
await pick(1);
check(Object.values(names).every((n) => gets[n] === 1) && dialogs.filter((d) => d === WEIGHTS).length === 1, '1 the three sizes ask for their shared weights once (their small graphs come with the page)', JSON.stringify(gets) + ' dialogs ' + JSON.stringify(dialogs));
const g0 = JSON.stringify(gets), d0 = dialogs.length;
const times = [];
for (const v of [0, 2, 1, 0]) {
  const t = Date.now(); await pick(v); times.push(`${names[v].replace('depth_outdoor_small_', '').replace('.onnx', '')}: ${((Date.now() - t) / 1000).toFixed(1)} s`);
  await page.waitForTimeout(100);
  check(/Networks loaded/.test(await page.textContent('#fsd-status-t')), '3 switch to ' + names[v] + ' ends with Networks loaded');
}
check(JSON.stringify(gets) === g0 && dialogs.length === d0, '2 switching between the three sizes asks nothing and downloads nothing', 'extra dialogs ' + (dialogs.length - d0) + ', GETs ' + JSON.stringify(gets));
console.log('switch times (build included): ' + times.join(', '));
check(errors.length === 0, '4 no page errors', errors.slice(0, 2).join(' | '));
await browser.close(); server.close();
console.log(failed ? failed + ' CHECK(S) FAILED' : 'ALL PASSED');
process.exit(failed ? 1 : 0);
