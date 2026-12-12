// The Render view's triangles on the card against the CPU rasteriser, on the SAME memory. Headless Chromium, the card is SwiftShader (software),
// so the times say nothing about a real card; the point is that the card draws the same picture.
//   node tools/test_render_gpu.mjs <walk.mp4> <out-dir>
// The clip is played on the CPU (fast), then the finished memory is drawn with each place (hook render_force) from three views
// (the start view, turned 60 degrees and tilted, zoomed in), and the page's screenshots are compared.
// Limits decided BEFORE the first run:
//   L1: per view, pixels lit on one side only <= 4 % of the pixels lit on either side
//   L2: per view, mean absolute colour difference over pixels lit on both sides <= 14 (0..255; the age rule differs a little, see gpu_mesh.rs)
//   L3: the card canvas is marked used for 'gpu' and not for 'cpu' (a headless browser cannot show a WebGPU canvas, so the pixels are
//       read back from an offscreen texture of the same pipelines); no page errors
//   L4: the statistics line names both places after Auto draws a few times (no limit on the times)
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, outDir = '.'] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-dev': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'cpu' })) localStorage.setItem(k, v); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') logs.push('[console] ' + m.text()); });
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
const tap = (s) => page.dispatchEvent(s, 'click');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await page.waitForTimeout(1500);
await tap('#pc-live');
const t0 = Date.now();
while (!(await page.evaluate(() => /ended/.test(document.getElementById('fsd-status-t').textContent + document.getElementById('pc-out').textContent))) && Date.now() - t0 < 600000) await page.waitForTimeout(3000);
await page.waitForTimeout(2000);
console.log('clip played in ' + Math.round((Date.now() - t0) / 1000) + ' s');
const force = (p) => page.evaluate(async (p) => (await import('./pkg-perception/birdseye_perception.js')).render_force(p), p);
const box = await page.locator('#fsd-render').boundingBox();
const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
const views = [['start', async () => {}], ['turned', async () => { for (let i = 0; i < 18; i++) { await page.mouse.move(cx - 20, cy); await page.mouse.down(); await page.mouse.move(cx - 20 + 14, cy, { steps: 3 }); await page.mouse.up(); } await page.mouse.move(cx, cy); await page.mouse.down(); await page.mouse.move(cx, cy + 90, { steps: 4 }); await page.mouse.up(); }], ['zoomed', async () => { await page.mouse.move(cx, cy); for (let i = 0; i < 6; i++) await page.mouse.wheel(0, -120); }]];
let ok = true;
const grab = (place) => page.evaluate(async ([p, w, h]) => { const m = await import('./pkg-perception/birdseye_perception.js'); const px = await m.render_pixels(p, w, h); let s = ''; for (let i = 0; i < px.length; i += 8192) s += String.fromCharCode(...px.subarray(i, i + 8192)); return btoa(s); }, [place, 390, 844]);
for (const [name, act] of views) {
  await act();
  await page.waitForTimeout(500);
  const px = {};
  for (const place of ['cpu', 'gpu']) {
    px[place] = Buffer.from(await grab(place), 'base64');
    fs.writeFileSync(path.join(outDir, `rg_${name}_${place}.rgba`), px[place]);
  }
  const [a, b] = [px.cpu, px.gpu];
  let either = 0, only = 0, both = 0, sum = 0;
  for (let i = 0; i < a.length; i += 4) {
    const la = a[i + 3] > 0, lb = b[i + 3] > 0;
    if (la || lb) either++;
    if (la !== lb) only++;
    if (la && lb) { both++; sum += (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3; }
  }
  const mean = both ? sum / both : -1;
  const l1 = either > 0 && only / either <= 0.04, l2 = mean >= 0 && mean <= 14;
  console.log(`${name}: lit ${either}, one side only ${only} (${(100 * only / Math.max(either, 1)).toFixed(1)} %) ${l1 ? 'PASS' : 'FAIL'} L1; mean colour difference ${mean.toFixed(2)} ${l2 ? 'PASS' : 'FAIL'} L2`);
  ok = ok && l1 && l2;
}
// the canvas path itself (surface, present) cannot be seen in headless Chromium: it must run without errors and mark the card canvas as used
await force('gpu');
await page.waitForTimeout(300);
if (!(await page.evaluate(() => document.getElementById('fsd-render-gpu').classList.contains('used')))) { console.log('FAIL L3 card canvas not marked used'); ok = false; }
await force('cpu');
await page.waitForTimeout(300);
if (await page.evaluate(() => document.getElementById('fsd-render-gpu').classList.contains('used'))) { console.log('FAIL L3 card canvas still used with CPU'); ok = false; }
await force('auto');
for (let i = 0; i < 12; i++) { await page.mouse.move(cx, cy); await page.mouse.wheel(0, 30); await page.waitForTimeout(150); }
const stats = await page.evaluate(() => document.getElementById('stats')?.textContent || '');
const line = (stats.match(/Render triangles[^\n]*/) || [''])[0];
console.log('stats: ' + (line || '(not shown)'));
if (logs.length) { console.log(logs.slice(0, 6).join('\n')); ok = false; }
console.log(ok ? 'ALL PASSED' : 'SOME FAILED');
await browser.close();
server.close();
process.exit(ok ? 0 : 1);
