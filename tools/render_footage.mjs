// Headless end-to-end run: video file -> the real app (depth + segmentation + SfM + fusion) -> screenshots.
//
//   node tools/render_footage.mjs <video.mp4> <outDir> [--ort <dir with onnxruntime-web dist>] [--timeout <s>] [--dump <dir>] [--set key=value ...]
//
// The app loads onnxruntime-web from jsDelivr; offline (CI / sandbox) pass --ort with the `dist/` folder of the
// same version (`npm pack onnxruntime-web@<ORT_VERSION>`), requests to the CDN are answered from it.
// Writes <outDir>/{scene,points,splats}-{top,orbit}.png, stats.json and console.log, and exits non-zero when the
// reconstruction places fewer than --min-placed frames (default 8), so it can serve as a regression check.
import { createRequire } from 'node:module';
import http from 'node:http';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright')); } catch { ({ chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'))); }

const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args.splice(i, 2)[1] : def; };
const ortDir = opt('ort', null);
const timeoutS = +opt('timeout', 1500);
const minPlaced = +opt('min-placed', 8);
const sets = [];
for (let i; (i = args.indexOf('--set')) >= 0;) sets.push(args.splice(i, 2)[1]);   // --set detail=266 : app settings (localStorage)
const dumpDir = opt('dump', null);   // keyframes in the format of `SFM_DUMP=dir cargo test --release real_dump -- --ignored --nocapture`
const [video, outDir] = args;
if (!video || !outDir) { console.error('usage: render_footage.mjs <video> <outDir> [--ort dir] [--timeout s] [--min-placed n]'); process.exit(2); }
fs.mkdirSync(outDir, { recursive: true });
execFileSync(new URL('./stamp.sh', import.meta.url).pathname); // web/version.js = current commit id (the app has no fallback)

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../web');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.json': 'application/json', '.css': 'text/css' };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (p.endsWith('/')) p += 'index.html';
  const f = path.join(root, p);
  if (!f.startsWith(root) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404).end(); return; }
  res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}/`;

const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, serviceWorkers: 'block' });
if (ortDir) {
  await ctx.route('https://cdn.jsdelivr.net/**', (route) => {
    const f = path.join(ortDir, new URL(route.request().url()).pathname.split('/dist/')[1]);
    if (!fs.existsSync(f)) return route.fulfill({ status: 404 });
    route.fulfill({ body: fs.readFileSync(f), headers: { 'content-type': MIME[path.extname(f)] || 'application/octet-stream', 'access-control-allow-origin': '*' } });
  });
}
if (sets.length) await ctx.addInitScript((kv) => { for (const p of kv) { const i = p.indexOf('='); localStorage.setItem(p.slice(0, i), p.slice(i + 1)); } }, sets);
// responsiveness: the longest stretch the page's main thread was blocked (the solve must not freeze the UI)
await ctx.addInitScript(() => { window.__long = 0; try { new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__long = Math.max(window.__long, e.duration); }).observe({ entryTypes: ['longtask'] }); } catch { /* no longtask support */ } });
const page = await ctx.newPage();
page.setDefaultTimeout(900000);   // a solve blocks the page's main thread for a while
const log = fs.createWriteStream(path.join(outDir, 'console.log'));
page.on('console', (m) => log.write(`[${m.type()}] ${m.text()}\n`));
page.on('pageerror', (e) => log.write(`[pageerror] ${e.message}\n`));

await page.goto(base, { waitUntil: 'load' });
await page.waitForFunction(() => window.birdseye, null, { timeout: 60000 });
if ((await page.textContent('#btnSource')).includes('camera')) await page.click('#btnSource');
const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.click('#btnLive')]);
await chooser.setFiles(video);

const t0 = Date.now();
let last = '';
for (;;) {
  const s = await page.textContent('#status');
  if (s !== last) { console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s] ${s}`); last = s; }
  if (/Footage finished|Too few usable/.test(s)) break;
  if (Date.now() - t0 > timeoutS * 1000) { console.error('timeout'); break; }
  await page.waitForTimeout(2000);
}
await page.waitForTimeout(1500);

const stats = await page.evaluate(() => ({
  status: document.getElementById('status').textContent,
  stats: document.getElementById('stats').textContent,
  keyframes: window.birdseye.kfs?.length ?? 0,
  placed: window.birdseye.solved?.length ?? (window.birdseye.solved ? Object.keys(window.birdseye.solved).length : 0),
  picks: window.birdseye.picks,
  fovDeg: window.birdseye.state.fov,
  longestBlockMs: Math.round(window.__long),
}));
fs.writeFileSync(path.join(outDir, 'stats.json'), JSON.stringify(stats, null, 1));

if (dumpDir) {
  fs.mkdirSync(dumpDir, { recursive: true });
  const n = await page.evaluate(() => window.birdseye.kfs.length);
  let meta = null, written = 0;
  for (let i = 0; i < n; i++) {
    const f = await page.evaluate((i) => {
      const k = window.birdseye.kfs[i];
      if (!k.big) return null;
      const b64 = (u8) => { let s = ''; for (let o = 0; o < u8.length; o += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(o, o + 0x8000)); return btoa(s); };
      return { w: k.big.w, h: k.big.h, dw: k.dw, dh: k.dh, rgba: b64(k.big.rgba), depth: b64(new Uint8Array(new Float32Array(k.depth).buffer)) };
    }, i);
    if (!f) continue;
    meta ??= `${f.w} ${f.h} ${f.dw} ${f.dh}`;
    const name = `k${String(written).padStart(3, '0')}`;
    fs.writeFileSync(path.join(dumpDir, name + '.rgba'), Buffer.from(f.rgba, 'base64'));
    fs.writeFileSync(path.join(dumpDir, name + '.f32'), Buffer.from(f.depth, 'base64'));
    written++;
  }
  fs.writeFileSync(path.join(dumpDir, 'meta.txt'), meta + '\n');
  console.log(`dumped ${written} of ${n} keyframes to ${dumpDir}`);
}
const shot = async (show, cam, name, yaw = 0.6, pitch = 0.7) => {
  await page.evaluate(([show, cam, yaw, pitch]) => {
    const b = window.birdseye;
    if (b.state.show !== show) { while (b.state.show !== show) document.getElementById('btnShow').click(); }
    b.drone.mode = cam; b.drone.yaw = yaw; b.drone.pitch = pitch; b.drone.setFocus('scene');
    b.state.dirty = true;
  }, [show, cam, yaw, pitch]);
  await page.waitForTimeout(2500);
  await page.screenshot({ path: path.join(outDir, `${name}.png`) });
};
await page.addStyleTag({ content: '#info{display:none!important}' });   // the solve log is in stats.json; keep it out of the shots
await shot('scene', 'top', 'scene-top');
await shot('scene', 'orbit', 'scene-orbit', 0.6, 0.7);
await shot('scene', 'orbit', 'scene-orbit2', 2.4, 0.5);
await shot('points', 'top', 'points-top');
await shot('points', 'orbit', 'points-orbit', 0.6, 0.6);
await shot('splats', 'orbit', 'splats-orbit', 0.6, 0.6);

await browser.close(); server.close(); log.end();
console.log(JSON.stringify(stats));
process.exit(stats.placed >= minPlaced ? 0 : 1);
