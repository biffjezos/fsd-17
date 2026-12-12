// WebGPU: the depth network and the segmentation network are both started on the same GPU device in one page.
//   node tools/test_webgpu_twice.mjs <picture>
// Biff's laptop: "Failed: WebGPU could not start: ... A server is still registered for device ..." (the second network asked for the device again).
// Limits decided before the run: with WebGPU chosen, (1) depth runs (the network loads itself), (2) segmentation on a picture gives class shares (no "Failed"),
// (3) a second depth network (a changed size or scene does that) loads and runs; no page errors. SwiftShader (software) in the sandbox: slow.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [file] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.gz': 'application/octet-stream', '.onnx': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 700, height: 1200 }, serviceWorkers: 'block' });  // the single-thread build, the one with WebGPU
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
let fails = 0;
const check = (name, ok, info) => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (info ? ' (' + String(info).slice(0, 200) + ')' : '')); if (!ok) fails++; };
const out = () => page.textContent('#pc-out');
await tap('[data-group=compute][data-value=gpu]');
console.log('backend: ' + (await page.textContent('[data-group=compute].active')));
await page.setInputFiles('#pc-file', file);
const runDepth = async (label) => {
  await page.evaluate(() => { document.getElementById('pc-out').textContent = ''; });
  await tap('#pc-run');
  await page.waitForFunction(() => /nearest|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 900000 });
  const t = await out();
  check(label, /nearest/.test(t), t.replace(/\n/g, ' '));
};
await tap('[data-group=depthsize][data-value="0"]');
await runDepth('1 depth on WebGPU (the network loads itself)');
await tap('#pc-seg');
await page.waitForFunction(() => /road|Failed|could not/.test(document.getElementById('pc-segout').textContent + document.getElementById('pc-out').textContent), null, { timeout: 900000 });
const seg = await page.textContent('#pc-segout'); const o2 = await out();
check('2 segmentation on WebGPU after the depth network gives class shares', /road|vegetation|sky/.test(seg) && !/WebGPU could not start/.test(seg + o2), (seg + ' | ' + o2).replace(/\n/g, ' '));
await tap('[data-group=depthsize][data-value="1"]');
await runDepth('3 a second depth network (another size) loads and runs on the same device');
check('no page errors', logs.length === 0, logs.join(' | '));
console.log(fails ? fails + ' CHECKS FAILED' : 'all checks passed');
await browser.close(); server.close();
process.exit(fails ? 1 : 0);
