// Memory of the download of a big network (Biff, 13 Dec 2026: "download of the indoor base model crashed the page (Chrome)").
//   node tools/test_download_memory.mjs <fake.safetensors> <sha256 of it>
// A 390 MB stand-in file is served from a second origin (the manifest of the page is replaced for the indoor Base entry: url = the stand-in,
// sha256 = the stand-in's), the page is told to use the indoor Base depth network and the dialog's "Download" is pressed. What is measured is
// the resident memory of ALL Chromium processes (sum of RSS, sampled every 100 ms), the wasm memory of the page and the end state.
// Limits decided BEFORE the first run (file size F = 390 MB):
//   1 the download completes and the page keeps the file (the sha256 check passes, no error text in the dialog)
//   2 the peak of the summed RSS over the start of the test is at most 3.0 x F (1.17 GB): the file is not held in more than about two copies
//   3 the peak of the renderer (the tab) alone is at most 2.2 x F
//   4 no page errors, the tab does not crash
// Prediction: the present code FAILS 2 and 3 (several full copies: the wasm Vec, a JS copy for the hash, a JS copy for the cache).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [fake, sha] = process.argv.slice(2);
const F = fs.statSync(fake).size;
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };
const cors = { 'access-control-allow-origin': '*', 'access-control-allow-headers': 'range', 'access-control-expose-headers': 'content-range, content-length, accept-ranges' };
// the stand-in's own origin
const bigServer = http.createServer((q, r) => {
  if (q.method === 'OPTIONS') { r.writeHead(204, cors); r.end(); return; }
  const m = /bytes=(\d+)-(\d*)/.exec(q.headers.range || '');
  if (m) {
    const a = Number(m[1]), b = m[2] ? Number(m[2]) : F - 1;
    r.writeHead(206, { ...cors, 'content-type': 'application/octet-stream', 'content-range': `bytes ${a}-${b}/${F}`, 'content-length': b - a + 1 });
    fs.createReadStream(fake, { start: a, end: b }).pipe(r);
    return;
  }
  r.writeHead(200, { ...cors, 'content-type': 'application/octet-stream', 'content-length': F, 'accept-ranges': 'bytes' });
  fs.createReadStream(fake).pipe(r);
});
await new Promise((ok) => bigServer.listen(0, ok));
const bigUrl = 'http://localhost:' + bigServer.address().port + '/fake.safetensors';
const server = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  if (u === '/pkg-perception/weights.json') {
    const m = JSON.parse(fs.readFileSync(path.join(web, 'pkg-perception/weights.json'), 'utf8'));
    m['depth_anything_v2_metric_indoor_base.safetensors'] = { sha256: sha, url: bigUrl };
    r.setHeader('content-type', 'application/json'); r.end(JSON.stringify(m)); return;
  }
  const f = path.join(web, u === '/' ? 'index.html' : u);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-compute': 'gpu', 'fsd-scene': 'indoor', 'fsd-depthsize': '3', 'fsd-offers-no': 'd1 d2 d3 s1' })) if (!localStorage.getItem(k)) localStorage.setItem(k, v); });
const page = await ctx.newPage();
const errors = [];
let crashed = false;
page.on('pageerror', (e) => errors.push(e.message));
page.on('crash', () => { crashed = true; });
page.on('console', (m) => { if (/not kept|could not/i.test(m.text())) console.log('console:', m.text().slice(0, 200)); });
// resident memory of every Chromium process on this machine (nothing else runs one while this test does), in bytes
const rss = () => {
  const lines = execSync('ps -eo rss=,args=', { maxBuffer: 1 << 24 }).toString().trim().split('\n');
  let total = 0, renderer = 0;
  for (const l of lines) {
    const m = /^\s*(\d+)\s+(.*)$/.exec(l);
    if (!m || !/chrom/i.test(m[2])) continue;
    const bytes = Number(m[1]) * 1024;
    total += bytes;
    if (/--type=renderer/.test(m[2])) renderer = Math.max(renderer, bytes);
  }
  return { total, renderer };
};
let base = null, peakT = 0, peakR = 0;
const sampler = setInterval(() => { try { const m = rss(); if (!base) base = m; peakT = Math.max(peakT, m.total); peakR = Math.max(peakR, m.renderer); } catch (e) { /* ps raced a process exit */ } }, 100);
const results = [];
const check = (name, ok, detail = '') => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? ' - ' + detail : '')); };
const mb = (x) => Math.round(x / 1048576) + ' MB';
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 180000 });
const title = await page.textContent('#md-title');
console.log('dialog: ' + title);
const t0 = Date.now();
await page.dispatchEvent('#md-auto', 'click');
// until the dialog closes (kept) or shows an error
let msg = '';
for (let i = 0; i < 1200 && !crashed; i++) {
  await page.waitForTimeout(500);
  const st = await page.evaluate(() => ({ shown: document.getElementById('model-dlg').classList.contains('show'), msg: document.getElementById('md-msg').textContent, title: document.getElementById('md-title').textContent })).catch(() => null);
  if (!st) break;
  msg = st.msg;
  if (!st.shown || /sha256|not saved|could not|failed/i.test(st.msg)) break;
  if (st.title !== title) break;
}
await page.waitForTimeout(3000);
clearInterval(sampler);
const kept = await page.evaluate(async () => { try { const c = await caches.open('fsd-weights'); let best = -2; for (const rq of await c.keys()) { const r = await c.match(rq); const l = Number(r.headers.get('x-len') || 0); best = Math.max(best, l || (await r.blob()).size); } return best; } catch (e) { return -3; } }).catch(() => -4);
console.log(`download took ${Math.round((Date.now() - t0) / 1000)} s; message: ${msg.slice(0, 160)}; kept length ${kept}`);
console.log(`resident memory: start ${mb(base?.total ?? 0)} (tab ${mb(base?.renderer ?? 0)}), peak all ${mb(peakT)} (${(peakT / F).toFixed(2)} x F), peak tab ${mb(peakR)} (${(peakR / F).toFixed(2)} x F)`);
check('1 the download completed and was kept', !crashed && !/sha256|could not|failed/i.test(msg) && kept === Number(process.env.FSIZE || 408944640), `crashed ${crashed}, kept ${kept}`);
check('2 peak of all processes <= 3.0 x F', peakT - (base?.total ?? 0) <= 3.0 * F, `${((peakT - (base?.total ?? 0)) / F).toFixed(2)} x F over the start`);
check('3 peak of the tab <= 2.2 x F', peakR <= 2.2 * F, `${(peakR / F).toFixed(2)} x F`);
check('4 no page errors and no crash', errors.length === 0 && !crashed, errors.join(' | '));
await browser.close(); server.close(); bigServer.close();
console.log(results.every(Boolean) ? 'ALL PASSED' : 'SOME FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
