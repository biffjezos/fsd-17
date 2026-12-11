// Colour modes of the Render view (Classes / Camera colours / Learned) after a clip: distinct colours and screenshots per mode.
//   DEV=1 node tools/test_colours.mjs <video> [seconds] [out-dir]
// (based on test_render.mjs) The Render view on a video FILE in headless Chromium: Live with the Render view, depth + segmentation + the Motion tracker feed the memory.
//   node tools/test_render.mjs <video.webm|mp4> [seconds] [out-dir]
// Prints the status line and how much of the render canvas is not background every 5 s, saves a screenshot at the end.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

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
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
if (process.env.SCENE) await page.addInitScript((v) => localStorage.setItem('fsd-scene', v), process.env.SCENE);
if (process.env.DEV) await page.addInitScript(() => localStorage.setItem('fsd-dev', '1'));
if (process.env.MAP) await page.addInitScript((v) => localStorage.setItem('fsd-mapsize', v), process.env.MAP);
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

const distinct = () => page.evaluate(() => {
  const cv = document.getElementById('fsd-render');
  const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
  const set = new Set();
  for (let i = 0; i < d.length; i += 4) set.add(((d[i] >> 4) << 8) | ((d[i + 1] >> 4) << 4) | (d[i + 2] >> 4));
  return set.size;
});
const res = {};
for (const mode of ['classes', 'camera', 'learned']) {
  await tap('[data-group=gview][data-value=' + mode + ']');
  await page.waitForTimeout(1500);
  res[mode] = await distinct();
  await page.screenshot({ path: path.join(outDir, 'colours_' + mode + '.png') });
}
console.log('distinct colours (16-level quantised): ' + JSON.stringify(res));
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
await browser.close(); server.close();
