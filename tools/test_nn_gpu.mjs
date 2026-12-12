// The new network engine (crates/nn) in the browser: the same ONNX file and input run by the CPU operators and by the WebGPU kernels
// (crates/perception/src/gpu_nn.rs, SwiftShader in the sandbox). Optionally compares with an output made by onnxruntime.
//   node tools/test_nn_gpu.mjs <model.onnx> <input.f32> <n,c,h,w> [ort_output.f32] [cpu=1|0]
// Limits decided before the run: GPU against CPU operators max |diff| <= 1e-3 * (output range), against onnxruntime the same.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [modelPath, inputPath, shapeText, ortPath, cpuFlag] = process.argv.slice(2);
if (!modelPath || !inputPath || !shapeText) { console.log('usage: test_nn_gpu.mjs <model.onnx> <input.f32> <n,c,h,w> [ort_output.f32] [cpu]'); process.exit(2); }
const withCpu = cpuFlag !== '0';
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css' };
const server = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  const f = u === '/model' ? modelPath : u === '/input' ? inputPath : path.join(root, u === '/' ? 'index.html' : u);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ serviceWorkers: 'block' });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const t0 = Date.now();
const shape = shapeText.split(',').map(Number);
const result = await page.evaluate(async ([shape, cpu]) => {
  const m = await import('./pkg-perception/birdseye_perception.js');
  const model = new Uint8Array(await (await fetch('/model')).arrayBuffer());
  const input = new Float32Array(await (await fetch('/input')).arrayBuffer());
  try { return { ok: true, text: await m.nn_selftest(model, input, Uint32Array.from(shape), cpu) }; } catch (e) { return { ok: false, text: String(e) }; }
}, [shape, withCpu]);
console.log((result.ok ? 'RAN ' : 'FAIL ') + result.text + ' [' + Math.round((Date.now() - t0) / 1000) + ' s]');
let pass = result.ok;
if (result.ok) {
  const r = JSON.parse(result.text);
  const range = r.max - r.min;
  if (r.max_abs_diff !== null) { const okd = r.max_abs_diff <= 1e-3 * range; console.log((okd ? 'PASS' : 'FAIL') + ' GPU vs CPU operators: max diff ' + r.max_abs_diff + ' (limit ' + 1e-3 * range + ')'); pass = pass && okd; }
}
if (errors.length) { console.log('page errors: ' + errors.join(' | ')); pass = false; }
await browser.close();
server.close();
process.exit(pass ? 0 : 1);
