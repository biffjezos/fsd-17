// Training pairs (development pane) on a video FILE in headless Chromium: the earlier pictures as patches seen from the camera's new place, next to the real picture.
//   node tools/test_pairs.mjs <video> [seconds] [out-dir]
// Writes pairs.png (left: patches, right: the camera's picture; the last three pairs) and render.png.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, secs = '40', outDir = '.'] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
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
await ctx.addInitScript(() => { Object.defineProperty(window, 'DeviceOrientationEvent', { value: window.DeviceOrientationEvent }); });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
// LS='key=value,key=value': stored settings (without the fsd- prefix) set before the page starts
if (process.env.LS) await page.addInitScript((kv) => { for (const p of kv.split(',')) { const [k, v] = p.split('='); localStorage.setItem('fsd-' + k, v); } }, process.env.LS);
if (process.env.SCENE) await page.addInitScript((v) => localStorage.setItem('fsd-scene', v), process.env.SCENE);
if (process.env.DEV) await page.addInitScript(() => localStorage.setItem('fsd-dev', '1'));
if (process.env.FOV) await page.addInitScript((v) => localStorage.setItem('fsd-fov-long', v), process.env.FOV);
if (!process.env.NODEV) await page.addInitScript(() => localStorage.setItem('fsd-dev', '1'));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const tap = (sel) => page.dispatchEvent(sel, 'click');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
if (process.env.GRAV) {
  // a phone held upright in portrait: beta 90, gamma 0 (up = camera y)
  await page.evaluate(() => { const fire = () => { const e = new Event('deviceorientationabsolute'); Object.assign(e, { alpha: 0, beta: 90, gamma: 0, absolute: true }); window.dispatchEvent(e); }; setInterval(fire, 50); });
}
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
const t0 = Date.now();
let shot = 0;
while ((Date.now() - t0) / 1000 < Number(secs)) {
  await page.waitForTimeout(2000);
  const t = (Date.now() - t0) / 1000;
  if (t > shot * 25 + 25) { shot++; await page.screenshot({ path: path.join(outDir, 'render_' + String(shot).padStart(2, '0') + '.png') }); }
  if (await page.evaluate(() => /ended/.test(document.getElementById('fsd-status-t').textContent))) break;
}
await page.screenshot({ path: path.join(outDir, 'render.png') });
const url = await page.evaluate(() => document.getElementById('pairs-view').toDataURL('image/png'));
const info = await page.evaluate(() => { const c = document.getElementById('pairs-view'); return c.width + 'x' + c.height; });
fs.writeFileSync(path.join(outDir, 'pairs.png'), Buffer.from(url.split(',')[1], 'base64'));
console.log('pairs canvas ' + info + ' written to ' + path.join(outDir, 'pairs.png'));
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
await browser.close(); server.close();
