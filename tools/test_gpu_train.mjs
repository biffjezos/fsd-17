// The GPU trainer against the CPU reference (crates/core/src/convnet.rs): the same toy problem, the same start weights, STEPS Adam steps
// alternating L1 and L2 loss; the page's own WebGPU code (hand-written WGSL) runs on the graphics card (SwiftShader, software, in the sandbox).
//   [STEPS=40] [TOL=5e-3] [WIDTH=8] [EXTRA=0] node   (the trainer's sizes: Tiny 8/0, Small 16/0, Medium 96/3) tools/test_gpu_train.mjs
// Limits decided before the run: the loss falls, and every step's loss and the final weights agree with the CPU reference within TOL
// (relative for the loss, absolute for the weights).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const steps = Number(process.env.STEPS || 40);
const tol = Number(process.env.TOL || 5e-3);
const width = Number(process.env.WIDTH || 8);
const extra = Number(process.env.EXTRA || 0);
const unet = process.env.UNET === '1'; // the cleaning network's U-Net (scales, skip connections, depth output)
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ serviceWorkers: 'block' });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const t0 = Date.now();
const result = await page.evaluate(async ([n, t, w, x, u]) => {
  const m = await import('./pkg-perception/birdseye_perception.js');
  try { return { ok: true, text: await m.gpu_selftest(n, t, w, x, u) }; } catch (e) { return { ok: false, text: String(e) }; }
}, [steps, tol, width, extra, unet]);
console.log((result.ok ? 'PASS ' : 'FAIL ') + result.text + ' [' + Math.round((Date.now() - t0) / 1000) + ' s]');
if (errors.length) console.log('page errors: ' + errors.join(' | '));
await browser.close();
server.close();
process.exit(result.ok && !errors.length ? 0 : 1);
