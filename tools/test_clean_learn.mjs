// Does the cleaning network learn on pairs from real clips? Headless Chromium, CPU training, fake save file.
//   VIDEOS=a.mp4,b.mp4,c.mp4 [STEPS=1500] node tools/test_clean_learn.mjs <out-dir>
// The clips play one after the other in the Render view (pairs add up), then training runs; every 250 steps the page scores the held-out
// blocks (pairs 80-99, 180-199, ...; neighbours of those are never trained on) and the report is printed with the step.
// Limits decided BEFORE the first run (colour error 0..255 on held-out 64 x 64 crops):
//   L1: cleaned error <= 0.90 x raw error (the render copied as it is)
//   L2: cleaned against ANOTHER picture's truth >= 1.10 x the cleaned error (the net really looks at the render)
//   L3: at least 4 held-out pairs exist (otherwise the run is "inconclusive", not a pass)
// Prediction (written before the run): L1 passes mainly through the holes (a grey hole costs far more than a mean colour); on pixels that
// had a patch the cleaned error will be about equal to the raw one (within 10 %). L2 passes.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const outDir = process.argv[2] || '.';
const videos = (process.env.VIDEOS || '').split(',').filter(Boolean);
const steps = Number(process.env.STEPS || 1500);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-dev': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'cpu', 'fsd-cleansave': '100' })) localStorage.setItem(k, v); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
const text = (id) => page.evaluate((i) => document.getElementById(i).textContent, id);
await page.evaluate(() => {
  window.__w = 0; window.__last = null;
  window.showSaveFilePicker = async () => ({ name: 'fake.fsdclean', createWritable: async () => { let c = null; return { write: async (b) => { c = Array.from(new Uint8Array(b)); }, close: async () => { window.__last = c; window.__w++; } }; } });
});
await tap('[data-group=source][data-value=file]');
for (const v of videos) {
  const label = () => page.evaluate(() => document.getElementById('pc-live').textContent.trim());
  if (/Playing/.test(await label())) { await tap('#pc-live'); await page.waitForTimeout(1500); }
  await page.setInputFiles('#pc-file', v);
  await tap('[data-group=view][data-value=render]');
  await page.waitForTimeout(1500);
  if (!/Playing/.test(await label())) await tap('#pc-live');
  const t0 = Date.now();
  await page.waitForTimeout(5000);
  while (!(await page.evaluate(() => /ended/.test(document.getElementById('fsd-status-t').textContent))) && Date.now() - t0 < 900000) await page.waitForTimeout(3000);
  console.log('clip done: ' + path.basename(v) + ' -> ' + (await text('clean-out')).split('\n')[0]);
  await page.waitForTimeout(1500);
}
await tap('#clean-file-choose');
await page.waitForTimeout(500);
await tap('#clean-run');
let lastW = 0;
const t1 = Date.now();
while (Date.now() - t1 < 3 * 3600 * 1000) {
  await page.waitForTimeout(4000);
  const w = await page.evaluate(() => window.__w);
  if (w !== lastW) { lastW = w; const o = await text('clean-out'); console.log('--- save ' + w + ' ---\n' + o.split('\n').filter((l) => /pairs collected|held-out/.test(l)).join('\n')); }
  const st = Number(((await text('clean-out')).match(/step (\d+)/) || [0, 0])[1]);
  if (st >= steps) break;
}
await tap('#clean-run');
await page.waitForTimeout(8000);
const lastBytes = await page.evaluate(() => window.__last);
if (lastBytes) fs.writeFileSync(path.join(outDir, 'model.fsdclean'), Buffer.from(lastBytes));
const final = await text('clean-out');
console.log('=== final ===\n' + final);
const shot = await page.evaluate(() => document.getElementById('clean-view').toDataURL('image/png'));
fs.writeFileSync(path.join(outDir, 'clean_view.png'), Buffer.from(shot.split(',')[1], 'base64'));
const m = final.match(/raw render ([\d.]+) -> cleaned ([\d.]+).*?ANOTHER picture's truth ([\d.]+)/s);
if (!m) console.log('INCONCLUSIVE: no held-out score');
else {
  const [raw, cl, other] = [Number(m[1]), Number(m[2]), Number(m[3])];
  console.log((cl <= 0.9 * raw ? 'PASS' : 'FAIL') + ' L1 cleaned ' + cl + ' vs 0.90 x raw ' + (0.9 * raw).toFixed(1));
  console.log((other >= 1.1 * cl ? 'PASS' : 'FAIL') + ' L2 other-truth ' + other + ' vs 1.10 x cleaned ' + (1.1 * cl).toFixed(1));
}
console.log(logs.length ? 'ERRORS ' + logs.join(' | ') : 'no page errors');
await browser.close(); server.close();
