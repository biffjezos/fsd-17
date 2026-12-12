// Map tiles in a cross-origin isolated page (service worker + COEP credentialless): the tile host answers with Access-Control-Allow-Origin: * only
// (TILE_CORS=0: with no header at all, which a threaded page cannot show). Needs a self-signed certificate: node tools/test_map_isolated.mjs <cert.pem> <key.pem>
import { createRequire } from 'node:module';
import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import zlib from 'node:zlib';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [cert, key] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2' };
const app = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => app.listen(0, ok));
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


let served = 0;
const tiles = https.createServer({ cert: fs.readFileSync(cert), key: fs.readFileSync(key) }, (q, r) => {
  const m = q.url.match(/\/(\d+)\/(\d+)\/(\d+)\.png/);
  if (!m) { r.statusCode = 404; r.end(); return; }
  served++; r.setHeader('content-type', 'image/png');
  if (process.env.TILE_CORS !== '0') r.setHeader('access-control-allow-origin', '*');   // what tile.openstreetmap.org sends (as far as known)
  r.end(tile(+m[1], +m[2], +m[3]));
});
await new Promise((ok) => tiles.listen(0, ok));
const noProxyEnv = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/proxy/i.test(k)));
const browser = await chromium.launch({ env: noProxyEnv, args: ['--ignore-certificate-errors', '--host-resolver-rules=MAP tile.openstreetmap.org 127.0.0.1:' + tiles.address().port, '--test-type', '--no-proxy-server'] });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, geolocation: { latitude: 47.3769, longitude: 8.5417, accuracy: 12 }, permissions: ['geolocation'] });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
await page.addInitScript(() => localStorage.setItem('fsd-dev', '1')); // the Map view exists only in development mode
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
await page.goto('http://localhost:' + app.address().port + '/');
await page.waitForFunction(() => crossOriginIsolated, null, { timeout: 60000 });
await page.waitForFunction(() => document.getElementById('pc-out')?.textContent.startsWith('WebGPU in this browser'), null, { timeout: 60000 });
check(await page.evaluate(() => crossOriginIsolated), 'page is cross-origin isolated');
await page.dispatchEvent('[data-group=view][data-value=map]', 'click');
await page.waitForTimeout(3000);
console.log('tiles served by the fake host:', served, '| errors:', errs.slice(0, 3).join(' | ') || 'none');
await page.screenshot({ path: path.join(process.argv[4] || '.', 'map-isolated.png') });
const png = await page.screenshot();
const reader = await ctx.newPage();
const stats = await reader.evaluate(async (b64) => {
  const img = new Image(); img.src = 'data:image/png;base64,' + b64; await img.decode();
  const c = document.createElement('canvas'); c.width = img.width; c.height = img.height; const g = c.getContext('2d'); g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data; let bright = 0;
  for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 150) bright++;
  return { bright, total: d.length / 4 };
}, png.toString('base64'));
check(served > 0, 'the tile host was asked for tiles through the service worker');
check(stats.bright > 20000, 'tiles are drawn in the isolated page (' + stats.bright + ' bright pixels)');
await browser.close(); app.close(); tiles.close();
console.log(fails ? fails + ' FAILURES' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
