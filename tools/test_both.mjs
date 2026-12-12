// The networks on BOTH places (the card and the CPU worker) in headless Chromium. The sandbox has no real GPU: its only adapter is
// SwiftShader (software, on the same four cores), so it cannot show a speed-up from using both at once; it checks the plumbing, the
// measuring, the setting Compute without a reload, and that the CPU work no longer blocks the page.
//   node tools/test_both.mjs <camera.y4m>
// Limits set BEFORE the first run:
//  1. default Compute (Auto): the places line says "card and CPU worker" with at least 2 threads, the depth and segmentation networks load
//     on both, the page is never reloaded after it settled;
//  2. the background test measures BOTH places of BOTH networks by itself within 600 s (no picture run by anyone);
//  3. live with both networks for 30 s (Auto): pictures are produced, both networks keep answering, statistics count passes, no errors;
//  4. the page stays responsive while the CPU worker computes: with Compute = CPU only, live depth + segmentation, a 10 ms timer on the
//     page has p95 gap < 150 ms (the previous single-thread CPU build blocked the page for 0.7-1.4 s per pass);
//  5. changing Compute (CPU only, WebGPU only, Auto) never reloads the page, the places line follows each choice ("CPU worker only",
//     "card only", "card and CPU worker"), the networks load again for each;
//  6. no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const cam = process.argv[2];
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.onnx': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, permissions: ['camera'] });
await ctx.addInitScript(() => {
  if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0');
  if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0');
  localStorage.setItem('fsd-dev', '1');
  localStorage.setItem('fsd-power', 'full');
});
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errs.push('console: ' + m.text()); });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const tap = (sel) => page.dispatchEvent(sel, 'click');
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
const loaded = () => page.waitForFunction(() => /Networks loaded|failed|could not/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 600000 });
await loaded();
let navs = 0;
page.on('framenavigated', (f) => { if (f === page.mainFrame()) navs++; });
await tap('#menu-btn');
const where = async () => {
  // the Live button closes the settings window, and the statistics are only redrawn while it is open
  if (!(await page.evaluate(() => document.getElementById('settings').classList.contains('show')))) await tap('#menu-btn');
  await tap('.fsd-nav[data-pane=about]');
  await tap('.fsd-nav[data-pane=dev]');
  return page.evaluate(() => {
    const dt = [...document.querySelectorAll('#stats dt')].find((d) => d.textContent === 'Where the networks run');
    return dt ? dt.nextElementSibling.innerText : '';
  });
};

// 1 + 2
let line = await where();
console.log(line);
const threads = Number((line.match(/CPU worker \((\d+) threads\)/) || [])[1]);
check(/places: card and CPU worker/.test(line) && threads >= 2, `1. default Auto: card and CPU worker with ${threads} threads`);
const t0 = Date.now();
const measured = (l) => {
  const d = l.split('\n').find((x) => x.startsWith('depth:')) || '';
  const s = l.split('\n').find((x) => /^segmentation:/.test(x)) || '';
  const both = (x) => /GPU \d+ ms/.test(x) && /CPU \d+ ms/.test(x);
  return both(d) && both(s);
};
while (Date.now() - t0 < 600e3 && !measured(line)) { await page.waitForTimeout(3000); line = await where(); }
console.log(line);
check(measured(line), `2. both places of both networks measured by the background test in ${Math.round((Date.now() - t0) / 1000)} s`);
check(navs === 0, '1b. the page was not reloaded after it settled');

// 3: live with both networks, Auto
await tap('[data-group=view][data-value=render]'); // runs both networks
await page.evaluate(() => { window.__gaps = []; let last = performance.now(); setInterval(() => { const n = performance.now(); window.__gaps.push(n - last); last = n; }, 10); });
await tap('#pc-live');
await page.waitForFunction(() => /frames in|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
await page.waitForTimeout(30000);
const liveText = await page.textContent('#pc-out');
console.log(liveText);
const gapsAuto = await page.evaluate(() => { const a = window.__gaps.slice().sort((x, y) => x - y); return { n: a.length, p50: a[Math.floor(a.length / 2)], p95: a[Math.floor(a.length * 0.95)], max: a[a.length - 1] }; });
console.log('timer gaps in Auto (ms):', JSON.stringify(gapsAuto));
check(/depth \d+ ms/.test(liveText) && /segmentation \d+ ms/.test(liveText), '3. both networks answer in the live loop (Auto)');
await tap('#pc-live');
await page.waitForFunction(() => /Live stopped|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });
line = await where();
console.log(line);
check(/passes: \d+ on the GPU, \d+ on the CPU/.test(line), '3b. the statistics count the passes per place');

// 5 + 4: CPU only
await tap('[data-group=compute][data-value=cpu]');
await page.waitForTimeout(500);
await loaded();
line = await where();
console.log(line);
check(/places: CPU worker only/.test(line) && !/GPU \d+ ms/.test(line), '5a. CPU only: the places line says so, the networks run on the worker');
await page.evaluate(() => { window.__gaps = []; });
await tap('#pc-live');
await page.waitForFunction(() => /frames in|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
await page.waitForTimeout(20000);
const gapsCpu = await page.evaluate(() => { const a = window.__gaps.slice().sort((x, y) => x - y); return { n: a.length, p50: a[Math.floor(a.length / 2)], p95: a[Math.floor(a.length * 0.95)], max: a[a.length - 1] }; });
console.log('timer gaps with CPU only (ms):', JSON.stringify(gapsCpu));
console.log(await page.textContent('#pc-out'));
check(gapsCpu.p95 < 150, `4. the page stays responsive while the worker computes (p95 gap ${gapsCpu.p95} ms, max ${gapsCpu.max} ms)`);
await tap('#pc-live');
await page.waitForFunction(() => /Live stopped|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });

// WebGPU only
await tap('[data-group=compute][data-value=gpu]');
await page.waitForTimeout(500);
await loaded();
line = await where();
console.log(line);
check(/places: card only/.test(line), '5b. WebGPU only: the places line says "card only"');

// back to Auto
await tap('[data-group=compute][data-value=auto]');
await page.waitForTimeout(500);
await loaded();
line = await where();
console.log(line);
check(/places: card and CPU worker/.test(line), '5c. Auto again: card and CPU worker');
check(navs === 0, '5d. changing Compute never reloaded the page');
check(errs.length === 0, '6. no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
await browser.close(); server.close();
console.log(fails ? fails + ' FAILURES' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
