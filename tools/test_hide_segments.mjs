// Segments can be hidden in the Render view (Views, colours of one segment, "Hidden"), headless Chromium, a walk clip played in the Render view.
//   node tools/test_hide_segments.mjs <walk.mp4> [seconds]
// Limits set BEFORE the first run:
//  1. a segment that has cells in the picture (the clip is read as car 51 %, fence 10 %, so Vehicles and Houses) loses at least 5 % of the
//     lit (non-background) pixels when it is hidden, and the picture differs from before in at least 200 pixels;
//  2. setting it back to Classes restores the picture (the pixels that differ stay within twice the redraw noise + 100);
//  3. all six segments hidden: under 3 % of the pixels are lit (only the rider's arrow is left);
//  4. the Hidden button shows active for the segment, the setting is stored as "hidden" and survives a reload;
//  5. no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, secs = '30'] = process.argv.slice(2);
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
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => {
  if (!sessionStorage.getItem('fsd-hide-init')) {
    sessionStorage.setItem('fsd-hide-init', '1');
    for (const [k, v] of Object.entries({ depthsize: '0', segsize: '0', compute: 'cpu', dev: '1', 'colour-vehicles': 'camera', 'colour-houses': 'camera', 'colour-ground': 'camera', 'colour-green': 'camera' })) localStorage.setItem('fsd-' + k, v);
  }
});
const page = await ctx.newPage();
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const tap = (sel) => page.dispatchEvent(sel, 'click');
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed|cannot start/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
await page.waitForFunction(() => /video has ended/i.test(document.getElementById('fsd-status-t').textContent), null, { timeout: Number(secs) * 6000 });
const snap = () => page.evaluate(() => { const cv = document.getElementById('fsd-render'); return Array.from(cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data); });
const lit = (a) => { let n = 0, t = 0; for (let i = 0; i < a.length; i += 16) { t++; if (a[i] > 40 || a[i + 1] > 40 || a[i + 2] > 40) n++; } return n / t; };
const diff = (a, b) => { let n = 0; for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) > 30 || Math.abs(a[i + 1] - b[i + 1]) > 30 || Math.abs(a[i + 2] - b[i + 2]) > 30) n++; return n; };
const mode = async (seg, m) => { await tap('[data-group=colseg][data-value=' + seg + ']'); await tap('[data-group=gview][data-value=' + m + ']'); await page.waitForTimeout(1200); };
await mode('ground', 'camera');
const base = await snap();
await page.waitForTimeout(1200);
const noise = diff(base, await snap());
console.log('lit pixels in the full picture: ' + (100 * lit(base)).toFixed(1) + ' %, redraw noise ' + noise + ' pixels');
for (const seg of ['vehicles', 'houses']) {
  await mode(seg, 'camera');
  const before = await snap();
  await mode(seg, 'hidden');
  const hidden = await snap();
  const drop = (lit(before) - lit(hidden)) / lit(before);
  check(drop >= 0.05 && diff(before, hidden) >= 200, `1. hiding ${seg} removes ${(100 * drop).toFixed(1)} % of the lit pixels (${diff(before, hidden)} pixels differ)`);
  await mode(seg, 'camera');
  const back = await snap();
  check(diff(before, back) <= noise * 2 + 100, `2. ${seg} shown again restores the picture (${diff(before, back)} pixels differ, noise ${noise})`);
}
for (const seg of ['ground', 'houses', 'signs', 'green', 'vehicles', 'people']) await mode(seg, 'hidden');
const none = await snap();
check(lit(none) < 0.03, `3. all six hidden: ${(100 * lit(none)).toFixed(2)} % of the pixels lit`);
await tap('[data-group=colseg][data-value=green]');
const act = await page.evaluate(() => [...document.querySelectorAll('[data-group=gview].active')].map((e) => e.dataset.value).join(','));
const stored = await page.evaluate(() => localStorage.getItem('fsd-colour-green'));
await page.reload();
await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
const after = await page.evaluate(() => localStorage.getItem('fsd-colour-green'));
check(act === 'hidden' && stored === 'hidden' && after === 'hidden', `4. Hidden shows active (${act}), is stored (${stored}) and survives a reload (${after})`);
check(errs.length === 0, '5. no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
await browser.close(); server.close();
console.log(fails ? fails + ' CHECK(S) FAILED' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
