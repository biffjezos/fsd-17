// Compute = Remote end to end: the real page in headless Chromium against the real server process (own engine, CPU), nothing faked on the
// server side. Needs the page built (tools/build_perception.sh), the server built (cd crates/server && cargo build --release) and a model
// folder (FSD_MODELS: depth_outdoor_small_196.onnx, the Small outdoor checkpoint, segformer_cityscapes_b0.onnx).
//   FSD_MODELS=<dir> node tools/test_remote.mjs <camera.y4m> <picture.png>
// Limits written BEFORE the first run:
//  1. no address / a plain-http address that is not localhost / a wrong token: each shows its OWN reason in the status line (the words
//     "no server address", "https://", "401"), the networks icon is red, NO request goes to the server for a wrong address, and in none of the
//     three does anything run locally: no .onnx / .safetensors request and no huggingface request at all;
//  2. with the right address and token the networks "load" without any weight request and the message names the server;
//  3. depth of one picture through the server against the same picture through the page's own CPU worker: median relative difference at
//     most 0.5 % and the 95th percentile at most 4 % (the picture is sent as 8-bit bytes: round 3 of crates/server/tests/frame.rs measured
//     0.1-0.46 % median and 0.3-2.6 % p95);
//  4. live Depth on the fake camera: at least 5 requests to /v1/frame?depth= in 20 s, every one answered 200, and after switching to the
//     Segmentation view at least 3 requests to /v1/frame?seg= in 20 s (the segmentation pass is slower), and the statistics say "remote server"
//     and kilobytes sent;
//  5. Auto never picks Remote: with Compute = Auto and an address and token set, no request goes to the server;
//  6. the server stopped while live: the page shows the error text (the words "No answer from") and no pass runs locally (no .onnx request);
//  7. no page error in any of this.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [cam, pic] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.png': 'image/png' };
const freePort = () => new Promise((ok) => { const s = net.createServer(); s.listen(0, () => { const p = s.address().port; s.close(() => ok(p)); }); });

// the page's own server
const page_server = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  const f = u === '/pic.png' ? path.resolve(pic) : path.join(root, u === '/' ? 'index.html' : u);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => page_server.listen(0, ok));
const pageOrigin = 'http://localhost:' + page_server.address().port;

// the compute server, a real process
const TOKEN = 'remote-test-token-0123456789abcdef0123';
const sport = await freePort();
let srv = null;
const startServer = () => new Promise((ok, fail) => {
  srv = spawn(path.join(here, '..', 'crates', 'server', 'target', 'release', 'fsd-server'), [], {
    env: { PATH: process.env.PATH, FSD_TOKEN: TOKEN, FSD_ORIGIN: pageOrigin, FSD_BACKEND: 'own', FSD_MODELS: process.env.FSD_MODELS, FSD_ADDR: '127.0.0.1:' + sport },
  });
  let log = '';
  srv.stdout.on('data', (d) => (log += d)); srv.stderr.on('data', (d) => (log += d));
  const t = setInterval(() => { if (/listening/i.test(log)) { clearInterval(t); ok(); } }, 100);
  srv.on('exit', (c) => { clearInterval(t); fail(new Error('server exited ' + c + ': ' + log)); });
  setTimeout(() => fail(new Error('server did not start: ' + log)), 15000);
});
await startServer();
const SERVER = 'http://127.0.0.1:' + sport;

const browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const errs = [];
// a fresh browser context per scenario, settings given as stored values
async function open(settings) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, permissions: ['camera'] });
  await ctx.addInitScript((s) => { for (const [k, v] of Object.entries(s)) if (!localStorage.getItem('fsd-' + k)) localStorage.setItem('fsd-' + k, v); }, { dev: '1', depthsize: '0', segsize: '0', ...settings });
  const page = await ctx.newPage();
  await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network (only the local run of check 3 needs it)
  const seen = { frame: [], weights: [], server: [], statuses: [] };
  page.on('pageerror', (e) => errs.push(e.message));
  page.on('request', (r) => {
    const u = r.url();
    if (/\.(onnx|safetensors)(\?|$)/.test(u) || /huggingface/.test(u)) seen.weights.push(u);
    if (u.startsWith(SERVER)) seen.server.push(u);
    if (u.startsWith(SERVER + '/v1/frame')) seen.frame.push(u);
  });
  page.on('response', (r) => { if (r.url().startsWith(SERVER + '/v1/frame')) seen.statuses.push(r.status()); });
  await page.goto(pageOrigin + '/');
  await page.waitForFunction(() => self.crossOriginIsolated || !navigator.serviceWorker, null, { timeout: 60000 });
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  return { ctx, page, seen };
}
const status = (p) => p.textContent('#fsd-status-t');
const settled = (p) => p.waitForFunction(() => /Networks loaded|failed|not allowed|no server address|no token|cancelled|answered|No answer from|refused/i.test(document.getElementById('fsd-status-t').textContent + document.getElementById('pc-out').textContent), null, { timeout: 120000 });
const netIcon = (p) => p.getAttribute('#sb-net', 'class');

// 1a. no address
{
  const { ctx, page, seen } = await open({ compute: 'remote' });
  await settled(page); await page.waitForTimeout(500);
  const s = await status(page);
  check(/no server address/i.test(s), '1a no address says so: ' + s.slice(0, 120));
  check(/bad|red|danger/.test(await netIcon(page) || '') || /not loaded|failed/i.test(await page.getAttribute('#sb-net', 'title') || ''), '1a networks icon shows the failure: ' + await page.getAttribute('#sb-net', 'title'));
  check(seen.server.length === 0, '1a no request to the server (' + seen.server.length + ')');
  check(seen.weights.length === 0, '1a nothing downloaded or run locally instead (' + seen.weights.length + ' weight requests)');
  await ctx.close();
}
// 1b. plain http that is not localhost
{
  const { ctx, page, seen } = await open({ compute: 'remote', 'remote-url': 'http://compute.example.com:8080', 'remote-token': TOKEN });
  await settled(page); await page.waitForTimeout(500);
  const s = await status(page);
  check(/https:\/\//.test(s) && /not allowed/i.test(s), '1b plain http is refused with the reason: ' + s.slice(0, 140));
  check(seen.server.length === 0 && seen.weights.length === 0, '1b no request leaves for it and nothing runs locally (' + seen.weights.length + ')');
  await ctx.close();
}
// 1c. wrong token
{
  const { ctx, page, seen } = await open({ compute: 'remote', 'remote-url': SERVER, 'remote-token': 'wrong-token-wrong-token-wrong-token-x' });
  await settled(page); await page.waitForTimeout(500);
  const s = await status(page);
  check(/401/.test(s) && /token/i.test(s), '1c wrong token shows the server\'s refusal: ' + s.slice(0, 160));
  check(seen.weights.length === 0, '1c nothing runs locally (' + seen.weights.length + ')');
  await ctx.close();
}
// 5. Auto never picks Remote
{
  const { ctx, page, seen } = await open({ compute: 'auto', 'remote-url': SERVER, 'remote-token': TOKEN });
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  check(seen.server.length === 0, '5 Auto with an address set sends nothing to the server (' + seen.server.length + ' requests)');
  await ctx.close();
}

// 2, 3, 4, 6: the right settings
const good = { compute: 'remote', 'remote-url': SERVER, 'remote-token': TOKEN };
let viaServer = null;
{
  const { ctx, page, seen } = await open(good);
  await page.waitForFunction(() => /Networks loaded|failed|not allowed|answered/i.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 120000 });
  const s = await status(page);
  check(/Networks loaded/.test(s), '2 networks load from the settings: ' + s);
  const out = await page.textContent('#pc-out');
  check(/compute server/i.test(out) && /fsd-server/.test(out), '2 the message names the server: ' + out.split('\n')[0].slice(0, 160));
  check(seen.weights.length === 0, '2 no weight file was requested (' + seen.weights.length + ')');
  // 3. one picture through the server
  viaServer = await page.evaluate(async () => {
    const mod = await import('./pkg-perception/birdseye_perception.js');
    const img = new Image(); img.src = '/pic.png'; await img.decode();
    const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight;
    const g = c.getContext('2d'); g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    const depth = await mod.depth_dump(new Uint8Array(d.buffer.slice(0)), c.width, c.height);
    return { n: depth.length, depth: Array.from(depth) };
  });
  check(viaServer.n === 196 * 196, '3 depth map of 196 x 196 from the server (' + viaServer.n + ')');
  check(seen.frame.length >= 1 && seen.statuses.every((c) => c === 200), '3 the picture went as /v1/frame requests, all 200 (' + seen.statuses.join(',') + ')');
  // 4. live depth
  const before = seen.frame.length;
  await page.dispatchEvent('[data-group=view][data-value=depth]', 'click');
  await page.dispatchEvent('#pc-live', 'click');
  await page.waitForTimeout(20000);
  const live = seen.frame.length - before;
  check(live >= 5, '4 live depth: ' + live + ' requests in 20 s (limit 5)');
  check(seen.statuses.every((c) => c === 200), '4 every answer was 200 (' + [...new Set(seen.statuses)].join(',') + ')');
  const d0 = seen.frame.filter((u) => u.includes('?depth=')).length;
  await page.dispatchEvent('[data-group=view][data-value=seg]', 'click');
  await page.waitForTimeout(20000);
  const segs = seen.frame.filter((u) => u.includes('?seg=')).length;
  check(segs >= 3, '4 live segmentation: ' + segs + ' requests in 20 s (limit 3), asking for ' + (seen.frame.find((u) => u.includes('?seg=')) || '').split('?')[1]);
  check(seen.frame.filter((u) => u.includes('?depth=')).length - d0 <= 2, '4 the depth network is not asked while the segmentation view is shown');
  check(seen.weights.length === 0, '4 still no weight request (' + seen.weights.length + ')');
  await page.click('#menu-btn'); await page.click('.fsd-nav[data-pane=dev]');
  await page.waitForTimeout(1500);
  const stats = await page.evaluate(() => document.getElementById('stats').innerText);
  check(/remote server/.test(stats) && /KB sent/.test(stats), '4 statistics say remote server and KB sent: ' + (stats.match(/remote server[^\n]*/) || [''])[0].slice(0, 200));
  await page.keyboard.press('Escape');
  // 6. the server stops while live
  srv.kill('SIGKILL'); await new Promise((r) => srv.once('exit', r));
  const w0 = seen.weights.length;
  await page.waitForFunction(() => /No answer from/.test(document.getElementById('fsd-status-t').textContent + document.getElementById('pc-out').textContent), null, { timeout: 60000 }).catch(() => {});
  const s6 = (await status(page)) + ' | ' + (await page.textContent('#pc-out'));
  check(/No answer from/.test(s6), '6 a stopped server is an error: ' + s6.slice(0, 200));
  check(seen.weights.length === w0, '6 nothing ran locally instead (' + (seen.weights.length - w0) + ' weight requests after the stop)');
  await ctx.close();
}
// 3 (continued): the same picture on the page's own CPU worker
{
  await startServer(); // not needed by this scenario, keeps the process list the same for the next run
  const { ctx, page } = await open({ compute: 'cpu' });
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  const local = await page.evaluate(async () => {
    const mod = await import('./pkg-perception/birdseye_perception.js');
    const img = new Image(); img.src = '/pic.png'; await img.decode();
    const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight;
    const g = c.getContext('2d'); g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    return Array.from(await mod.depth_dump(new Uint8Array(d.buffer.slice(0)), c.width, c.height));
  });
  const rel = local.map((m, i) => Math.abs(m - viaServer.depth[i]) / Math.max(m, 0.05)).sort((a, b) => a - b);
  const med = rel[Math.floor(rel.length * 0.5)], p95 = rel[Math.floor(rel.length * 0.95)];
  check(med <= 0.005 && p95 <= 0.04, `3 server depth against the page's CPU worker: median ${(med * 100).toFixed(3)} %, p95 ${(p95 * 100).toFixed(2)} % (limits 0.5 % / 4 %)`);
  await ctx.close();
}
check(errs.length === 0, '7 no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
console.log(fails ? fails + ' CHECKS FAILED' : 'ALL PASSED');
srv?.kill('SIGKILL');
await browser.close(); page_server.close();
process.exit(fails ? 1 : 0);
