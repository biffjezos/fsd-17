// Map view and video source in headless Chromium (no real tiles: the OSM host is answered with generated tiles).
//   node tools/test_map_video.mjs <video.mp4> [outdir]
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import zlib from 'node:zlib';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const video = process.argv[2];
const out = process.argv[3] || '.';
fs.mkdirSync(out, { recursive: true });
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

// a 256x256 PNG whose colour depends on the tile, with a one pixel grid line so panning is visible
const crcT = new Int32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c; });
const crc = (b) => { let c = -1; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
const chunk = (t, d) => { const l = Buffer.alloc(4); l.writeUInt32BE(d.length); const td = Buffer.concat([Buffer.from(t), d]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
function tile(z, x, y) {
  const w = 256, raw = Buffer.alloc((w * 3 + 1) * w);
  const base = [(x * 53 + 90) & 255, (y * 91 + 120) & 255, (z * 40 + 100) & 255];
  for (let j = 0; j < w; j++) { raw[j * (w * 3 + 1)] = 0; for (let i = 0; i < w; i++) { const g = i === 0 || j === 0; for (let k = 0; k < 3; k++) raw[j * (w * 3 + 1) + 1 + i * 3 + k] = g ? 255 : base[k] >> 1; } }
  const ih = Buffer.alloc(13); ih.writeUInt32BE(w, 0); ih.writeUInt32BE(w, 4); ih[8] = 8; ih[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ih), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, hasTouch: true, serviceWorkers: 'block', geolocation: { latitude: 47.3769, longitude: 8.5417, accuracy: 12 }, permissions: ['geolocation'] });
await ctx.route('**://tile.openstreetmap.org/**', (r) => r.abort()); // the proxy resolves host names itself: the resolver rule alone does not keep a test off this host
await ctx.addInitScript(() => localStorage.setItem('fsd-dev', '1')); // the Depth and Segmentation views exist only in development mode
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const reqs = [];
await page.route('https://tile.openstreetmap.org/**', (route) => {
  const m = route.request().url().match(/\/(\d+)\/(\d+)\/(\d+)\.png/);
  reqs.push(m ? { z: +m[1], x: +m[2], y: +m[3] } : null);
  route.fulfill({ status: 200, contentType: 'image/png', body: tile(+m[1], +m[2], +m[3]) });
});
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
// with service workers blocked the loading screen stays up until its 10 s fallback (the page waits for a reload that never comes)
await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 40000 });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const click = (sel) => page.dispatchEvent(sel, 'click');

// ---- map ----
check(await page.evaluate(() => document.getElementById('centerbtn').disabled), 'centre button disabled in the camera view');
await click('[data-group=view][data-value=map]');
await page.waitForTimeout(1500);
check(await page.evaluate(() => document.getElementById('stage').classList.contains('map-on')), 'map view on');
check(!(await page.evaluate(() => document.getElementById('centerbtn').disabled)), 'centre button enabled in the map view');
check(!(await page.evaluate(() => document.getElementById('map-attr').classList.contains('d-none'))), 'OpenStreetMap attribution visible');
const maxZ = () => Math.max(...reqs.filter(Boolean).map((r) => r.z));
console.log('tile requests', reqs.length, 'max zoom', maxZ());
check(reqs.length > 0 && maxZ() === 16, 'tiles of zoom 16 requested around the emulated position');
// the device dot: bright blue pixels, find their centroid
const reader = await ctx.newPage();
const dot = async () => {
  const png = await page.screenshot();
  return reader.evaluate(async (b64) => {
    const img = new Image(); img.src = 'data:image/png;base64,' + b64; await img.decode();
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const g = c.getContext('2d'); g.drawImage(img, 0, 0);
    const w = c.width, h = c.height, d = g.getImageData(0, 0, w, h).data; let sx = 0, sy = 0, n = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (y * w + x) * 4; if (d[i + 2] > 200 && d[i] < 90 && d[i + 1] > 90 && d[i + 1] < 170) { sx += x; sy += y; n++; } }
    return { n, x: n ? sx / n / w : -1, y: n ? sy / n / h : -1, w, h };
  }, png.toString('base64'));
};
let d0 = await dot(); console.log('device dot', JSON.stringify(d0));
check(d0.n > 20 && Math.abs(d0.x - 0.5) < 0.05 && Math.abs(d0.y - 0.5) < 0.1, 'device dot is in the middle of the screen');
await page.screenshot({ path: path.join(out, 'map-1-centred.png') });
// one finger drag (touch via CDP) 120 px left, 150 px down
const cdp = await ctx.newCDPSession(page);
const touch = async (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map((p, i) => ({ x: p[0], y: p[1], id: i })) });
await touch('touchStart', [[250, 300]]); for (let i = 1; i <= 8; i++) await touch('touchMove', [[250 - 15 * i, 300 + 19 * i]]); await touch('touchEnd', []);
await page.waitForTimeout(500);
let d1 = await dot(); console.log('after drag', JSON.stringify(d1));
check(Math.abs((d1.x - d0.x) * 390 + 120) < 12 && Math.abs((d1.y - d0.y) * 844 - 152) < 14, 'one finger drag moves the map with the finger (dot moved about -120, +150 px)');
await page.screenshot({ path: path.join(out, 'map-2-dragged.png') });
// pinch out: two fingers from 60 px apart to 180 px apart
reqs.length = 0;
await touch('touchStart', [[165, 400], [225, 400]]);
for (let i = 1; i <= 10; i++) await touch('touchMove', [[165 - 6 * i, 400], [225 + 6 * i, 400]]);
await touch('touchEnd', []);
await page.waitForTimeout(800);
console.log('after pinch out: max zoom requested', reqs.length ? maxZ() : 'none');
check(reqs.length > 0 && maxZ() >= 17, 'pinch out zooms in (tiles of zoom >= 17 requested)');
await page.screenshot({ path: path.join(out, 'map-3-zoomed.png') });
// pinch in strongly
reqs.length = 0;
await touch('touchStart', [[75, 400], [315, 400]]);
for (let i = 1; i <= 12; i++) await touch('touchMove', [[75 + 9 * i, 400], [315 - 9 * i, 400]]);
await touch('touchEnd', []);
await page.waitForTimeout(800);
console.log('after pinch in: max zoom requested', reqs.length ? maxZ() : 'none');
check(reqs.length > 0 && maxZ() <= 16, 'pinch in zooms out');
// wheel zoom
reqs.length = 0;
await page.mouse.move(195, 420); await page.mouse.wheel(0, 2400); await page.waitForTimeout(600);
check(reqs.length > 0 && maxZ() < 13, 'mouse wheel out changes the zoom (max zoom requested ' + (reqs.length ? maxZ() : '-') + ')');
// centre
await click('#centerbtn'); await page.waitForTimeout(500);
let d2 = await dot(); console.log('after centre', JSON.stringify(d2));
check(d2.n > 5 && Math.abs(d2.x - 0.5) < 0.05 && Math.abs(d2.y - 0.5) < 0.1, 'centre button brings the device back to the middle');
await page.screenshot({ path: path.join(out, 'map-4-recentred.png') });
// a new fix while following moves the map; after a manual pan it must not
await ctx.setGeolocation({ latitude: 47.3779, longitude: 8.5417, accuracy: 10 });
await page.waitForTimeout(1500);
let d3 = await dot(); console.log('after a fix 110 m north', JSON.stringify(d3));
check(Math.abs(d3.y - 0.5) < 0.1, 'while following, the map stays centred on the moving device');
await touch('touchStart', [[250, 300]]); for (let i = 1; i <= 6; i++) await touch('touchMove', [[250, 300 + 20 * i]]); await touch('touchEnd', []);
await ctx.setGeolocation({ latitude: 47.3789, longitude: 8.5417, accuracy: 10 });
await page.waitForTimeout(1500);
let d4 = await dot(); console.log('after pan then a fix', JSON.stringify(d4));
check(d4.n === 0 || Math.abs(d4.y - 0.5) > 0.03, 'after panning by hand the map does not jump back on a new fix');
await click('[data-group=view][data-value=camera]'); await page.waitForTimeout(300);
check(await page.evaluate(() => document.getElementById('centerbtn').disabled), 'centre button disabled again outside the map view');
check(await page.evaluate(() => document.getElementById('map-attr').classList.contains('d-none')), 'attribution hidden outside the map view');

// ---- video source ----
await click('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await page.waitForTimeout(500);
console.log('label after picking a video:', await page.textContent('#pc-live'));
check(/Video paused/.test(await page.textContent('#pc-live')), 'label says "Video paused" after picking a file');
await click('[data-group=view][data-value=seg]');
await click('#pc-live');
await page.waitForFunction(() => /Playing/.test(document.getElementById('pc-live').textContent), null, { timeout: 60000 });
await page.waitForFunction(() => /frames in/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });
await page.waitForTimeout(6000);
const t1 = await page.evaluate(() => document.getElementById('pc-video').currentTime);
console.log('video time while playing', t1.toFixed(2), '|', (await page.textContent('#pc-out')).split('\n').slice(0, 3).join(' / '));
check(t1 > 0.5, 'the video plays while the segmentation runs on it');
await page.screenshot({ path: path.join(out, 'video-playing.png') });
await click('#pc-live');
await page.waitForFunction(() => /Video paused/.test(document.getElementById('pc-live').textContent), null, { timeout: 60000 });
const t2 = await page.evaluate(() => document.getElementById('pc-video').currentTime);
await page.waitForTimeout(1500);
const t3 = await page.evaluate(() => document.getElementById('pc-video').currentTime);
check(Math.abs(t3 - t2) < 0.05, 'after the second tap the video is paused (' + t2.toFixed(2) + ' -> ' + t3.toFixed(2) + ')');
check(errs.length === 0, 'no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
await browser.close(); server.close();
console.log(fails ? fails + ' FAILURES' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
