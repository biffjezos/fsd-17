// Big networks never go into the browser, and the remote server says what it has. The real page in headless Chromium against the real
// server process (own engine, an EMPTY model folder, so every network is "missing").
//   node tools/test_big_models.mjs <camera.y4m>      (needs tools/build_perception.sh and `cd crates/server && cargo build --release`)
// Limits written BEFORE the first run:
//  1. Compute = Remote, depth size Large, server without it: no weight file and no huggingface request leaves the page, the status names
//     the network and its state ("outdoor-large" and "missing"), the networks icon shows the failure;
//  2. Compute = Graphics card only (the sandbox has no CPU worker build), depth size Large: the page refuses before any weight byte is requested (no .safetensors, no huggingface
//     request), the message has the file size "1341 MB" and says "Remote";
//  3. Compute = Remote, depth size 196, server without it: the same kind of message for outdoor-small (state "missing"), nothing downloaded;
//  4. "Server networks" lists the seven networks of the server with their states, Large with 1341 MB;
//  5. a file sent with "Send ONNX file" is kept by the server under the id made from its name (checked on disk, byte for byte) and listed as
//     custom; with the own depth name `custom-<id>-196` set, the networks load (Large size is not needed) and the message names the server;
//     an own name the server does not have ends as "Server lacks custom-nope-196";
//  6. no page error in any of this.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [cam] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const freePort = () => new Promise((ok) => { const s = net.createServer(); s.listen(0, () => { const p = s.address().port; s.close(() => ok(p)); }); });
const page_server = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  const f = path.join(root, u === '/' ? 'index.html' : u);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => page_server.listen(0, ok));
const pageOrigin = 'http://localhost:' + page_server.address().port;
const TOKEN = 'bigmodel-test-token-0123456789abcdef0123';
const models = fs.mkdtempSync(path.join(os.tmpdir(), 'fsd-big-'));
const sport = await freePort();
const srv = spawn(path.join(here, '..', 'crates', 'server', 'target', 'release', 'fsd-server'), [], {
  env: { PATH: process.env.PATH, FSD_TOKEN: TOKEN, FSD_ORIGIN: pageOrigin, FSD_BACKEND: 'own', FSD_MODELS: models, FSD_GRAPHS: path.join(root, 'models'), FSD_ADDR: '127.0.0.1:' + sport },
});
await new Promise((ok, fail) => { let log = ''; const f = (d) => { log += d; if (/listening/i.test(log)) ok(); }; srv.stdout.on('data', f); srv.stderr.on('data', f); srv.on('exit', (c) => fail(new Error('server exited ' + c + ': ' + log))); setTimeout(() => fail(new Error('no start: ' + log)), 15000); });
const SERVER = 'http://127.0.0.1:' + sport;

const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const errs = [];
async function open(settings) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, permissions: ['camera'] });
  await ctx.addInitScript((s) => { for (const [k, v] of Object.entries(s)) if (!localStorage.getItem('fsd-' + k)) localStorage.setItem('fsd-' + k, v); }, { dev: '1', segsize: '0', ...settings });
  const page = await ctx.newPage();
  const seen = { weights: [] };
  page.on('pageerror', (e) => errs.push(e.message));
  page.on('request', (r) => { const u = r.url(); if (/\.safetensors(\?|$)/.test(u) || /huggingface/.test(u)) seen.weights.push(u); });
  await page.goto(pageOrigin + '/');
  await page.waitForFunction(() => self.crossOriginIsolated || !navigator.serviceWorker, null, { timeout: 60000 });
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  return { ctx, page, seen };
}
const text = (p) => p.evaluate(() => document.getElementById('fsd-status-t').textContent + '\n' + document.getElementById('pc-out').textContent);
const settled = (p, re) => p.waitForFunction((s) => new RegExp(s, 'i').test(document.getElementById('fsd-status-t').textContent + document.getElementById('pc-out').textContent), re, { timeout: 120000 });
const click = (p, id) => p.evaluate((i) => document.getElementById(i).click(), id);
const remote = { 'remote-url': SERVER, 'remote-token': TOKEN };

{ // 1
  const { ctx, page, seen } = await open({ compute: 'remote', depthsize: '4', ...remote });
  await settled(page, 'outdoor-large'); await page.waitForTimeout(500);
  const t = await text(page);
  check(/outdoor-large/.test(t) && /missing/.test(t), '1 the status names the network and its state: ' + t.split('\n')[0].slice(0, 120));
  check(seen.weights.length === 0, '1 no weight file requested (' + seen.weights.length + ')');
  check(/fail|not loaded|cancel/i.test(await page.getAttribute('#sb-net', 'title') || ''), '1 networks icon shows the failure: ' + await page.getAttribute('#sb-net', 'title'));
  // 4
  await click(page, 'remote-models');
  await page.waitForFunction(() => document.getElementById('remote-list').children.length >= 7, null, { timeout: 20000 });
  const list = await page.textContent('#remote-list');
  for (const id of ['outdoor-small', 'indoor-small', 'outdoor-base', 'indoor-base', 'outdoor-large', 'indoor-large', 'segformer']) check(list.includes(id), '4 the list has ' + id);
  check(/outdoor-large · missing · 1341 MB/.test(list), '4 Large says missing and 1341 MB: ' + list.slice(0, 200));
  await ctx.close();
}
{ // 2
  const { ctx, page, seen } = await open({ compute: 'gpu', depthsize: '4', ...remote });
  await settled(page, '1341 MB|failed'); await page.waitForTimeout(500);
  const t = await text(page);
  check(/1341 MB/.test(t) && /Remote/.test(t), '2 refused with the size and the way out: ' + t.split('\n')[0].slice(0, 160));
  check(seen.weights.length === 0, '2 no weight byte requested (' + seen.weights.length + ')');
  await ctx.close();
}
{ // 3
  const { ctx, page, seen } = await open({ compute: 'remote', depthsize: '0', ...remote });
  await settled(page, 'outdoor-small'); await page.waitForTimeout(500);
  const t = await text(page);
  check(/outdoor-small/.test(t) && /missing/.test(t), '3 outdoor-small is missing on the server: ' + t.split('\n')[0].slice(0, 120));
  check(seen.weights.length === 0, '3 nothing downloaded (' + seen.weights.length + ')');
  await ctx.close();
}
{ // 5
  // the segmentation network must be there too for the page to call the networks loaded: a stand-in of the right size (nothing runs on it)
  fs.closeSync(fs.openSync(path.join(models, 'segformer_cityscapes_b0.onnx'), 'w')); fs.truncateSync(path.join(models, 'segformer_cityscapes_b0.onnx'), 15200774);
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'fsd-onnx-')), 'My Net.onnx');
  const bytes = Buffer.alloc(3_000_000); for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 31 + 7) & 255;
  fs.writeFileSync(file, bytes);
  const { ctx, page, seen } = await open({ compute: 'remote', depthsize: '0', ...remote });
  await settled(page, 'outdoor-small'); // the default network is missing: the page says so, and stays usable for this
  await page.setInputFiles('#remote-onnx', file);
  await page.waitForFunction(() => /custom-my_net/.test(document.getElementById('remote-list').textContent), null, { timeout: 30000 });
  const onDisk = path.join(models, 'custom_my_net.onnx');
  check(fs.existsSync(onDisk) && fs.readFileSync(onDisk).equals(bytes), '5 the server kept the file byte for byte');
  check(!fs.readdirSync(models).some((f) => f.endsWith('.part')), '5 no .part file left');
  await page.evaluate(() => { const i = document.getElementById('remote-depth'); i.value = 'custom-my_net-196'; i.dispatchEvent(new Event('input', { bubbles: true })); i.dispatchEvent(new Event('change', { bubbles: true })); });
  await settled(page, 'Networks loaded');
  const t = await text(page);
  check(/Networks loaded/.test(t) && /server/i.test(t), '5 the own name loads from the server: ' + t.split('\n')[0].slice(0, 140));
  await page.evaluate(() => { const i = document.getElementById('remote-depth'); i.value = 'custom-nope-196'; i.dispatchEvent(new Event('input', { bubbles: true })); i.dispatchEvent(new Event('change', { bubbles: true })); });
  await settled(page, 'Server lacks custom-nope-196');
  check(true, '5 an unknown own name ends as "Server lacks custom-nope-196"');
  check(seen.weights.length === 0, '5 nothing downloaded to the browser (' + seen.weights.length + ')');
  await ctx.close();
}
check(errs.length === 0, '6 no page errors' + (errs.length ? ': ' + errs[0] : ''));
await browser.close(); srv.kill(); page_server.close();
console.log(fails ? fails + ' FAILED' : 'ALL PASSED');
process.exit(fails ? 1 : 0);
