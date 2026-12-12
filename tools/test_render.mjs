// The Render view (top-down memory) on a video FILE in headless Chromium: Live with the Render view, depth + segmentation + the Motion tracker feed the memory.
//   node tools/test_render.mjs <video.webm|mp4> [seconds] [out-dir]
// Prints the status line and how much of the render canvas is not background every 5 s, saves a screenshot at the end.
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
while ((Date.now() - t0) / 1000 < Number(secs)) {
  await page.waitForTimeout(5000);
  const r = await page.evaluate(() => {
    const cv = document.getElementById('fsd-render');
    const g = cv.getContext('2d');
    const d = g.getImageData(0, 0, cv.width, cv.height).data;
    let lit = 0, tot = 0;
    for (let i = 0; i < d.length; i += 64) { tot++; if (d[i] > 40 || d[i + 1] > 40 || d[i + 2] > 40) lit++; }
    return { status: document.getElementById('fsd-status-t')?.textContent + ' || ' + document.getElementById('pc-out').textContent.replace(/\n/g, ' / '), lit: Math.round(100 * lit / tot), size: cv.width + 'x' + cv.height };
  });
  console.log(Math.round((Date.now() - t0) / 1000) + ' s | status: ' + r.status + ' | non-dark pixels ' + r.lit + ' % of ' + r.size);
}
await page.screenshot({ path: path.join(outDir, 'render.png') });
// The user's camera: drag sideways turns the view around the rider, drag up/down tilts, wheel zooms, a double tap resets.
const fingerprint = () => page.evaluate(() => {
  const cv = document.getElementById('fsd-render');
  const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
  let h = 0;
  for (let i = 0; i < d.length; i += 97) h = (h * 31 + d[i] + 3 * d[i + 1] + 7 * d[i + 2]) >>> 0;
  return h;
});
const stats = () => page.evaluate(() => document.getElementById('pc-out').textContent.split('\n').find((l) => l.startsWith('memory')) || '');
const f0 = await fingerprint();
console.log('draw stats before gestures: ' + (await stats()));
const [vw, vh] = [390, 844];
const mouse = page.mouse;
await mouse.move(vw / 2, vh / 2); await mouse.down(); await mouse.move(vw / 2 + 150, vh / 2, { steps: 8 }); await mouse.up();
await page.waitForTimeout(700);
const f1 = await fingerprint();
await page.screenshot({ path: path.join(outDir, 'render_rotated.png') });
await mouse.move(vw / 2, vh / 2); await mouse.down(); await mouse.move(vw / 2, vh / 2 + 120, { steps: 8 }); await mouse.up();
await page.waitForTimeout(700);
const f2 = await fingerprint();
await page.screenshot({ path: path.join(outDir, 'render_tilted.png') });
await mouse.wheel(0, -500);
await page.waitForTimeout(700);
const f3 = await fingerprint();
await page.screenshot({ path: path.join(outDir, 'render_zoomed.png') });
await mouse.click(vw / 2, vh / 2); await mouse.click(vw / 2, vh / 2, { delay: 20 });
await page.waitForTimeout(700);
const f4 = await fingerprint();
await page.screenshot({ path: path.join(outDir, 'render_reset.png') });
console.log('picture changes: rotate ' + (f1 !== f0) + ', tilt ' + (f2 !== f1) + ', zoom ' + (f3 !== f2) + ', double tap ' + (f4 !== f3));
console.log('draw stats after gestures: ' + (await stats()));
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
if (process.env.LOGS) console.log(logs.slice(-15).join('\n'));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
await browser.close(); server.close();
