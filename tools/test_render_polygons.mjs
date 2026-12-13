// Test render of the hole fill (Biff, 13 Dec 2026: "do a test render on the new random weights model and on one that has a minimum of
// training steps, to render with polygons").
//   node tools/test_render_polygons.mjs <clip.mp4> <out-dir>
// Headless Chromium, the card is SwiftShader (software): no speed claim. Compute = WebGPU only (this sandbox has no threaded CPU worker).
// Part A: the random-weights file (0 steps, web/trained/fsd-cleaning-network-random.fsdclean) is loaded, the clip plays in the Render view,
//   the memory is drawn without and with the fill. Part B: pairs are collected, the same network is trained for a few steps (fake file
//   picker), and the same memory is drawn without and with the fill again. PNGs of all four go to <out-dir>.
// Limits decided BEFORE the first run:
//   A1: with the 0-step network the fill adds no lit pixel (at most 0.5 % more than without) and the page says the network is not trained
//   B1: at least 3 training steps were taken (the file the page wrote holds >= 3 steps)
//   B2: the trained net (diffusion shape, depth output) fills holes with polygons: more lit pixels than
//       without the fill, by at least 0.5 %
//   B3: no drawn pixel was changed by the fill (the fill only adds): every pixel lit without the fill has the same colour with it
//   C : no page errors
// NOT a limit, only looked at by eye: how the polygons look after so few steps (expect noise).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, outDir = '.'] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.onnx': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-dev': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'gpu', 'fsd-cleanfill': '1', 'fsd-cleansave': '20' })) localStorage.setItem(k, v); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS);
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') logs.push('[console] ' + m.text()); });
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
const tap = (s) => page.dispatchEvent(s, 'click');
const text = (id) => page.evaluate((i) => document.getElementById(i).textContent, id);
const results = [];
const check = (name, ok, detail = '') => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? ' - ' + detail : '')); };
fs.mkdirSync(outDir, { recursive: true });

// the fake file chooser (headless Chromium cannot show the real one)
await page.evaluate(() => {
  window.__writes = [];
  window.showSaveFilePicker = async () => ({ name: 'fake.fsdclean', createWritable: async () => { const chunks = []; return { write: async (b) => { chunks.push(new Uint8Array(b)); }, close: async () => { window.__writes.push(chunks[0]); } }; } });
});
// Part A: load the random model first
await page.setInputFiles('#clean-load-file', path.join(root, 'trained', 'fsd-cleaning-network-random.fsdclean'));
await page.waitForTimeout(1500);
console.log('after loading the random file: ' + (await text('clean-out')).trim().split('\n').slice(-2).join(' | '));
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
const pairs = async () => Number(((await text('clean-out')).match(/^(\d+) pairs collected/m) || [0, 0])[1]);
const trainPairs = async () => Number(((await text('clean-out')).match(/, (\d+) for training/) || [0, 0])[1]);
// a picture of the memory: RGBA bytes of the card's drawing, with or without the fill; the first call with a 0-step net throws its message
const grab = async (place) => {
  const run = () => page.evaluate(async ([p, w, h]) => {
    const m = await import('./pkg-perception/birdseye_perception.js');
    const px = await m.render_pixels(p, w, h);
    let s = ''; for (let i = 0; i < px.length; i += 8192) s += String.fromCharCode(...px.subarray(i, i + 8192));
    return btoa(s);
  }, [place, 390, 844]);
  let note = '';
  for (let k = 0; k < 2; k++) { try { return { px: Buffer.from(await run(), 'base64'), note }; } catch (e) { note = String(e.message || e).split('\n')[0]; } }
  return { px: null, note };
};
const png = async (px, file) => {
  const b64 = await page.evaluate(async ([b, w, h]) => {
    const a = Uint8ClampedArray.from(atob(b), (c) => c.charCodeAt(0));
    const c = document.createElement('canvas'); c.width = w; c.height = h; c.getContext('2d').putImageData(new ImageData(a, w, h), 0, 0);
    return c.toDataURL('image/png').split(',')[1];
  }, [px.toString('base64'), 390, 844]);
  fs.writeFileSync(path.join(outDir, file), Buffer.from(b64, 'base64'));
};
const lit = (b) => { let n = 0; for (let i = 3; i < b.length; i += 4) if (b[i] > 0) n++; return n; };
const waitMemory = async () => {
  const t0 = Date.now();
  while (Date.now() - t0 < 1200000) {
    await page.waitForTimeout(5000);
    const ok = await page.evaluate(async () => { const m = await import('./pkg-perception/birdseye_perception.js'); try { await m.render_pixels('cpu', 8, 8); return true; } catch (e) { return false; } });
    if (ok) return true;
  }
  return false;
};
console.log('memory: ' + await waitMemory());
await page.waitForTimeout(3000);
const a0 = await grab('gpu');
const a1 = await grab('gpu-fill');
if (a0.px && a1.px) {
  await png(a0.px, 'A0_random_no_fill.png'); await png(a1.px, 'A1_random_fill.png');
  const gain = lit(a1.px) / Math.max(lit(a0.px), 1) - 1;
  const said = (await text('fsd-status-t')) + ' | ' + a1.note;
  check('A1 the 0-step network adds no lit pixel and the page says it is not trained', gain <= 0.005 && /0 steps|No trained|not trained/i.test(said), `lit ${lit(a0.px)} -> ${lit(a1.px)} (${(100 * gain).toFixed(2)} %); said: ${said.slice(0, 160)}`);
} else check('A1 pictures', false, 'could not draw: ' + a0.note + ' ' + a1.note);

// Part B: wait for pairs, train a few steps with the loaded (random) network
const t1 = Date.now();
while ((await trainPairs()) < 16 && Date.now() - t1 < 1500000) await page.waitForTimeout(5000);
console.log(`pairs: ${await pairs()} (${await trainPairs()} for training) after ${Math.round((Date.now() - t1) / 1000)} s`);
await tap('#clean-file-choose');
await page.waitForTimeout(500);
await tap('#clean-run');
const stepsNow = async () => Number(((await text('clean-out')).match(/step (\d+)/) || [0, 0])[1]);
const t2 = Date.now();
while ((await stepsNow()) < 3 && Date.now() - t2 < 1500000) await page.waitForTimeout(3000);
await tap('#clean-run'); // Stop: the page writes the file
await page.waitForFunction(() => !/training on/.test(document.getElementById('clean-out').textContent), null, { timeout: 300000 });
await page.waitForTimeout(3000);
const saved = Uint8Array.from(await page.evaluate(() => Array.from(window.__writes.at(-1) || [])));
const steps = saved.length > 16 ? Number(new DataView(saved.buffer, saved.byteOffset).getBigUint64(8, true)) : 0;
fs.writeFileSync(path.join(outDir, 'minimal-steps.fsdclean'), saved);
check('B1 at least 3 training steps were taken and written', steps >= 3, `${steps} steps, ${saved.length} bytes, ${Math.round((Date.now() - t2) / 1000)} s`);
await page.waitForTimeout(2000);
const b0 = await grab('gpu');
const b1 = await grab('gpu-fill');
if (b0.px && b1.px) {
  await png(b0.px, 'B0_trained_no_fill.png'); await png(b1.px, 'B1_trained_fill.png');
  const gain = lit(b1.px) / Math.max(lit(b0.px), 1) - 1;
  check('B2 the trained net fills holes with polygons: more lit pixels', gain >= 0.005, `lit ${lit(b0.px)} -> ${lit(b1.px)} (${(100 * gain).toFixed(2)} %)`);
  let changed = 0;
  for (let i = 0; i < b0.px.length; i += 4) if (b0.px[i + 3] > 0 && (b0.px[i] !== b1.px[i] || b0.px[i + 1] !== b1.px[i + 1] || b0.px[i + 2] !== b1.px[i + 2])) changed++;
  check('B3 no drawn pixel was changed by the fill', changed === 0, `${changed} changed (the polygons may sit nearer than a drawn surface: counted, not hidden)`);
} else check('B2 pictures', false, 'could not draw: ' + b0.note + ' ' + b1.note);
console.log((await text('clean-out')).trim().split('\n').slice(0, 4).join('\n'));
if (logs.length) console.log(logs.slice(0, 6).join('\n'));
check('C no page errors', logs.length === 0);
await browser.close(); server.close();
console.log(results.every(Boolean) ? 'ALL PASSED' : 'SOME FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
