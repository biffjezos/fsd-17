// Gap fill on the card path (Biff, 13 Dec 2026: "why isn't the card used ... I am using a remote gpu ... why isn't it using local webgpu for the render").
// Before: setting "Fill gaps with the cleaning network" forced the CPU rasteriser. Now the card draws into a texture, colours and depth are read back,
// the cleaning network fills the gaps on the CPU, the result goes on the 2D canvas.
//   node tools/test_render_fill.mjs <clip.mp4>
// Headless Chromium, the card is SwiftShader (software): NO speed claim, only "same picture, card used".
// Compute = WebGPU only (this sandbox has no threaded CPU worker build). Limits decided BEFORE the first run:
//   F1: with the setting on and Compute = WebGPU the Render view's statistics say "now on the card" (it was forced to the CPU before)
//   F2: render_pixels('gpu-fill') against render_pixels('cpu-fill') on the same memory: pixels lit on one side only <= 4 % of the lit pixels
//   F3 (changed 13 Dec 2026, Biff: no 2D fill, holes stay open until a trained network with depth exists): the shipped network has no depth output, so the
//       fill adds NO lit pixels: with the fill on at most 0.5 % more lit pixels than without, on both sides (card and CPU)
//   F4: mean absolute colour difference card-fill vs cpu-fill over pixels lit on both <= 14 (the age bias of the depth differs a little)
//   F5: Compute = CPU only still draws on the CPU with the fill on
//   F6: no page errors
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.onnx': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-dev': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'gpu', 'fsd-cleanfill': '1' })) localStorage.setItem(k, v); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS);
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') logs.push('[console] ' + m.text()); });
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
console.log('status: ' + await page.evaluate(() => document.getElementById('fsd-status-t').textContent));
const tap = (s) => page.dispatchEvent(s, 'click');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await page.waitForTimeout(1500);
await tap('#pc-live');
const grab = (place) => page.evaluate(async ([p, w, h]) => { const m = await import('./pkg-perception/birdseye_perception.js'); const px = await m.render_pixels(p, w, h); let s = ''; for (let i = 0; i < px.length; i += 8192) s += String.fromCharCode(...px.subarray(i, i + 8192)); return btoa(s); }, [place, 390, 844]);
const t0 = Date.now();
let have = false;
while (!have && Date.now() - t0 < 900000) {
  await page.waitForTimeout(5000);
  have = await page.evaluate(async () => { const m = await import('./pkg-perception/birdseye_perception.js'); try { await m.render_pixels('cpu', 8, 8); return true; } catch (e) { return false; } });
}
console.log('memory after ' + Math.round((Date.now() - t0) / 1000) + ' s: ' + have);
let ok = have;
if (have) {
  await page.waitForTimeout(3000);
  const px = {};
  for (const place of ['cpu', 'gpu', 'cpu-fill', 'gpu-fill']) {
    try { px[place] = Buffer.from(await grab(place), 'base64'); } catch (e) { console.log('FAIL ' + place + ': ' + e.message); ok = false; }
  }
  const lit = (b) => { let n = 0; for (let i = 3; i < b.length; i += 4) if (b[i] > 0) n++; return n; };
  if (px['cpu-fill'] && px['gpu-fill']) {
    const [a, b] = [px['cpu-fill'], px['gpu-fill']];
    let either = 0, only = 0, both = 0, sum = 0;
    for (let i = 0; i < a.length; i += 4) {
      const la = a[i + 3] > 0, lb = b[i + 3] > 0;
      if (la || lb) either++;
      if (la !== lb) only++;
      if (la && lb) { both++; sum += (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3; }
    }
    const mean = both ? sum / both : -1;
    const f2 = either > 0 && only / either <= 0.04, f4 = mean >= 0 && mean <= 14;
    console.log(`card-fill vs cpu-fill: lit ${either}, one side only ${only} (${(100 * only / Math.max(either, 1)).toFixed(1)} %) ${f2 ? 'PASS' : 'FAIL'} F2; mean colour difference ${mean.toFixed(2)} ${f4 ? 'PASS' : 'FAIL'} F4`);
    const gain = (k) => lit(px[k + '-fill']) / Math.max(lit(px[k]), 1) - 1;
    const f3 = gain('cpu') <= 0.005 && gain('gpu') <= 0.005;
    console.log(`fill gain: cpu ${(100 * gain('cpu')).toFixed(1)} %, card ${(100 * gain('gpu')).toFixed(1)} % ${f3 ? 'PASS' : 'FAIL'} F3`);
    ok = ok && f2 && f3 && f4;
  } else ok = false;
  // F1 / F5 through the statistics line after real drawings
  const stat = async () => { await page.mouse.move(195, 400); for (let i = 0; i < 4; i++) { await page.mouse.wheel(0, 20); await page.waitForTimeout(2500); } await page.dispatchEvent('#menu-btn', 'click'); await page.dispatchEvent('[data-pane=dev]', 'click'); await page.waitForTimeout(1500); const t = await page.evaluate(() => (document.getElementById('stats')?.textContent.match(/Render triangles[^\n]*/) || [''])[0]); await page.keyboard.press('Escape'); return t; };
  const l1 = await stat();
  console.log('Compute WebGPU: ' + l1);
  const f1 = /now on the card/.test(l1) && /cleaning network/.test(l1);
  console.log(f1 ? 'PASS F1' : 'FAIL F1'); ok = ok && f1;
  await page.evaluate(() => localStorage.setItem('fsd-compute', 'cpu'));
  await page.evaluate(async () => { const m = await import('./pkg-perception/birdseye_perception.js'); m.render_force && m.render_force('cpu'); });
  const l5 = await stat();
  console.log('Compute CPU (forced): ' + l5);
  const f5 = /now on the CPU/.test(l5);
  console.log(f5 ? 'PASS F5' : 'FAIL F5'); ok = ok && f5;
}
if (logs.length) { console.log(logs.slice(0, 6).join('\n')); ok = false; }
console.log(ok ? 'ALL PASSED' : 'SOME FAILED');
await browser.close(); server.close();
process.exit(ok ? 0 : 1);
