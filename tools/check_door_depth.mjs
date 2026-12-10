// Door at three A4 pages (10 Dec 2026): runs all four depth networks (indoor/outdoor x 196/266) on 1280x720 PNG frames and prints the median depth of the door panel.
//   node tools/check_door_depth.mjs <dir with the PNG frames> fr3,fr8,...   (the door region is hard-coded for that clip)
import { createRequire } from 'node:module';
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';
const require = createRequire(import.meta.url);
const { chromium } = require('/opt/node22/lib/node_modules/playwright');
const dir = process.argv[2]; const frames = process.argv[3].split(',');
const root = '/home/user/fsd-17/web';
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.png': 'image/png' };
const server = http.createServer((q, r) => { const u = q.url.split('?')[0]; const f = u.startsWith('/clips/') ? path.join(dir, u.slice(7)) : path.join(root, u === '/' ? 'index.html' : u); fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); }); });
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
for (const scene of ['indoor', 'outdoor']) for (const size of [0, 1]) {
  const ctx = await browser.newContext(); const page = await ctx.newPage();
  await page.addInitScript((s) => localStorage.setItem('fsd-scene', s), scene);
  await page.goto('http://localhost:' + server.address().port + '/');
  await page.waitForFunction(() => crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
  await page.waitForFunction(() => document.getElementById('pc-out')?.textContent.startsWith('WebGPU in this browser'), null, { timeout: 60000 });
  await page.waitForTimeout(1000);
  if (size === 1) await page.dispatchEvent('[data-group="depthsize"][data-value="1"]', 'click');
  await page.dispatchEvent('#pc-load', 'click');
  await page.waitForFunction(() => /Network loaded|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
  const res = await page.evaluate(async (frames) => {
    const mod = await import(self.crossOriginIsolated ? './pkg-mt/birdseye_perception.js' : './pkg-perception/birdseye_perception.js');
    const out = [];
    for (const f of frames) {
      const bmp = await createImageBitmap(await (await fetch('/clips/' + f + '.png')).blob());
      const c = new OffscreenCanvas(bmp.width, bmp.height); const g = c.getContext('2d'); g.drawImage(bmp, 0, 0);
      const px = g.getImageData(0, 0, bmp.width, bmp.height).data;
      const d = await mod.depth_dump(new Uint8Array(px.buffer), bmp.width, bmp.height);
      out.push({ f, n: d.length, d: Array.from(d) });
    }
    return out;
  }, frames);
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
  const rows = [];
  for (const r of res) {
    const N = Math.round(Math.sqrt(r.n));
    const pick = (x0, x1, y0, y1) => { const v = []; for (let y = Math.floor(y0 / 720 * N); y < Math.ceil(y1 / 720 * N); y++) for (let x = Math.floor(x0 / 1280 * N); x < Math.ceil(x1 / 1280 * N); x++) v.push(r.d[y * N + x]); return v; };
    rows.push({ f: r.f, door: med(pick(300, 950, 40, 400)), doorLow: med(pick(300, 950, 300, 440)), floorNear: med(pick(300, 950, 620, 720)) });
  }
  console.log(scene, size ? '266' : '196', 'door median per frame:', rows.map((r) => r.door.toFixed(2)).join(' '), '| door low part:', rows.map((r) => r.doorLow.toFixed(2)).join(' '), '| nearest paper:', rows.map((r) => r.floorNear.toFixed(2)).join(' '));
  await ctx.close();
}
await browser.close(); server.close();
