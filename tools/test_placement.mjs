// Where the networks run (Compute = Auto: card and CPU worker) and the card reserved for training, in headless Chromium (SwiftShader is the only adapter
// in the sandbox: the "GPU" is software, so on it the CPU is the faster place, which is exactly what the rule has to find out).
//   PATCHES=<file.fsp> node tools/test_placement.mjs
// Limits set before the first run:
//  1. both places of the depth network get measured by themselves (the background test), without anyone running a picture, within 600 s;
//  2. with no training, the network goes where it measured faster (the line says "goes to X", X = the smaller of the two times, and
//     the CPU is more than 20 % faster here so no tie rule is involved);
//  3. while a burst of training steps runs, the line says the card is reserved and the CPU is used; after it ends it does not say so;
//  4. the model line says where the training runs (GPU);
//  5. no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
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
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => {
  localStorage.setItem('fsd-depthsize', '0');
  localStorage.setItem('fsd-segsize', '0');
  localStorage.setItem('fsd-dev', '1');
  localStorage.setItem('fsd-trainsize', 'tiny');
});
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
await page.dispatchEvent('#menu-btn', 'click');
await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
const where = async () => {
  // the statistics are redrawn when the pane is opened (and only while the settings window is)
  if (!(await page.evaluate(() => document.getElementById('settings').classList.contains('show')))) await page.dispatchEvent('#menu-btn', 'click');
  await page.dispatchEvent('.fsd-nav[data-pane=about]', 'click');
  await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
  return page.evaluate(() => {
  const dts = [...document.querySelectorAll('#stats dt')];
  const dt = dts.find((d) => d.textContent === 'Where the networks run');
  return dt ? dt.nextElementSibling.innerText : '';
  });
};
const t0 = Date.now();
let line = '';
while (Date.now() - t0 < 600e3) {
  line = await where();
  const d = line.split('\n').find((l) => l.startsWith('depth:')) || '';
  const sg0 = line.split('\n').find((l) => /^segmentation:/.test(l)) || '';
  if (/GPU \d+ ms/.test(d) && /CPU \d+ ms/.test(d) && /GPU \d+ ms/.test(sg0) && /CPU \d+ ms/.test(sg0)) break; // both networks, both places
  await page.waitForTimeout(2000);
}
console.log(line);
const d = line.split('\n').find((l) => l.startsWith('depth:')) || '';
const g = Number((d.match(/GPU (\d+) ms/) || [])[1]);
const c = Number((d.match(/CPU (\d+) ms/) || [])[1]);
check(g > 0 && c > 0, `1. both places of the depth network measured by themselves in ${Math.round((Date.now() - t0) / 1000)} s (GPU ${g} ms, CPU ${c} ms)`);
const goes = (d.match(/goes to the (CPU|GPU)/) || [])[1];
const faster = c < g ? 'CPU' : 'GPU';
const sg = line.split('\n').find((l) => /^segmentation:/.test(l)) || '';
console.log(sg);
check(/GPU \d+ ms/.test(sg) && /CPU \d+ ms/.test(sg), '1b. the segmentation network is built and measured too');
check(goes === faster && Math.min(g, c) < 0.8 * Math.max(g, c), `2. with no training the network goes to the faster place (${goes}, faster = ${faster})`);

// training on the card
await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
await page.setInputFiles('#patches-file', process.env.PATCHES);
await page.waitForFunction(() => /Patch set loaded|not a patch set/.test(document.getElementById('pc-out').textContent), null, { timeout: 30000 });
const before = await page.evaluate(() => document.getElementById('train-out').textContent);
await page.dispatchEvent('#train-more', 'click');
let sawReserved = false;
for (let i = 0; i < 200 && !sawReserved; i++) {
  await page.waitForTimeout(300);
  sawReserved = /card reserved for training: CPU/.test(await where());
  const now = await page.evaluate(() => document.getElementById('train-out').textContent);
  if (now !== before && /this phase/.test(now)) break;
}
check(sawReserved, '3a. while a burst of training steps runs the line says the card is reserved and the CPU is used');
await page.waitForFunction((b) => { const t = document.getElementById('train-out').textContent; return t !== b && /this phase/.test(t); }, before, { timeout: 600000 });
await page.waitForTimeout(2500);
const after = await where();
check(!/reserved for training/.test(after), '3b. after the burst the card is free again');
const model = await page.evaluate(() => document.getElementById('train-out').textContent);
console.log(model.split('\n')[0]);
const modelLine = await page.evaluate(() => document.body.innerText.match(/Model: [^\n]*/)?.[0] || '');
console.log(modelLine);
check(/trains on the GPU/.test(modelLine), '4. the model line says the training runs on the GPU');
check(errs.length === 0, '5. no page errors' + (errs.length ? ': ' + errs.slice(0, 2).join(' | ') : ''));
await browser.close(); server.close();
console.log(fails ? fails + ' FAILURES' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
