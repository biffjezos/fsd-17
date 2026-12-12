// Renders-only media for the README: plays a video in the Render view, then orbits the camera around the finished render and
// saves the canvas (never the source picture) as frames.   node tools/make_render_media.mjs <video> <out-dir>
// Writes frame_000.png ... (the Render canvas only) and still_1.png, still_2.png.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, outDir = '.'] = process.argv.slice(2);
const root = process.env.WEBROOT || path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
// the settings are made here: the init script runs in the page, where `process` does not exist
const initial = { 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'cpu', 'fsd-dev': '1', ...JSON.parse(process.env.SETTINGS || '{}') };
await ctx.addInitScript((o) => { for (const [k, v] of Object.entries(o)) localStorage.setItem(k, v); }, initial);
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await page.waitForTimeout(1500);
await tap('#pc-live');
const t0 = Date.now();
await page.waitForTimeout(5000);
while (!(await page.evaluate(() => /ended/.test(document.getElementById('pc-out').textContent))) && Date.now() - t0 < 900000) await page.waitForTimeout(3000);
await page.waitForTimeout(3000);
const box = await page.locator('#fsd-render').boundingBox();
const snap = async (name) => {
  const url = await page.evaluate(() => document.getElementById('fsd-render').toDataURL('image/png'));
  fs.writeFileSync(path.join(outDir, name), Buffer.from(url.split(',')[1], 'base64'));
};
await snap('still_1.png');
const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
// a full turn around the rider in 48 steps, a little tilt and zoom on the way
let n = 0;
const STEP = Number(process.env.STEP || 14);
for (let i = 0; i < 48; i++) {
  await page.mouse.move(cx - 20, cy);
  await page.mouse.down();
  await page.mouse.move(cx - 20 + STEP, cy, { steps: 3 });
  await page.mouse.up();
  await page.waitForTimeout(250);
  await snap('frame_' + String(n++).padStart(3, '0') + '.png');
  if (i === 24) await snap('still_2.png');
}
if (process.env.DEV) console.log((await page.evaluate(() => document.getElementById('pc-out').textContent)).split('\n').find((l) => /drawing/.test(l)));
await browser.close(); server.close();
console.log('frames: ' + n);
