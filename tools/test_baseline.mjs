// "Learned by: Baseline" in the Render view (the gain+offset baseline painted like the learned nets), in headless Chromium, CPU only.
//   node tools/test_baseline.mjs <patches.fsp> <walk.mp4> [seconds]
// Limits set BEFORE the first run:
//  1. with a patch set loaded and Baseline chosen, the model line says it is the baseline, no network, fitted on at least 1 patch, and
//     shows the gain and offset per channel;
//  2. "Train more" with Baseline chosen trains nothing (steps unchanged) and says why;
//  3. in the Render view on a walk clip with the ground colours set to Learned, the picture is painted (not the class colours): at least
//     300 pixels differ from Classes by more than 30 per channel, and the picture differs from Camera colours too (the far-only cells
//     are mapped by the fit, so the two cannot be identical when the fit is not the identity);
//  4. switching Learned by to Regression changes the model line back to a network (parameters) and no page errors happen anywhere.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [patches, video, secs = '45'] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.onnx': 'application/octet-stream' };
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
await ctx.addInitScript(() => {
  localStorage.setItem('fsd-depthsize', '0');
  localStorage.setItem('fsd-segsize', '0');
  localStorage.setItem('fsd-dev', '1');
  localStorage.setItem('fsd-compute', 'cpu');
  localStorage.setItem('fsd-train', '1');
  localStorage.setItem('fsd-trainarch', 'baseline');
  localStorage.setItem('fsd-colour-ground', 'learned');
  localStorage.setItem('fsd-power', 'full');
});
const page = await ctx.newPage();
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const tap = (sel) => page.dispatchEvent(sel, 'click');
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed|cannot start/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
await tap('#menu-btn');
await tap('.fsd-nav[data-pane=dev]');
await page.setInputFiles('#patches-file', patches);
await page.waitForFunction(() => /Patch set loaded|not a patch set/.test(document.getElementById('pc-out').textContent), null, { timeout: 30000 });
const model = () => page.evaluate(() => document.getElementById('train-model').textContent);
let line = await model();
console.log(line);
const n = Number((line.match(/fitted on (\d+) patches/) || [])[1]);
check(/^Baseline \(no network, nothing to train\)/.test(line) && n >= 1 && /gain [\d.]+ [\d.]+ [\d.]+ · offset/.test(line), `1. the model line is the baseline, fitted on ${n} patches`);

const stepsOf = (t) => Number((t.match(/(\d+) training steps/) || [])[1] || 0);
await tap('#train-more');
await page.waitForTimeout(3000);
const msg = await page.evaluate(() => document.getElementById('pc-out').textContent);
console.log(msg.split('\n')[0]);
check(/nothing to train/.test(msg) && stepsOf(await model()) === 0, '2. "Train more" trains nothing and says why');

// the Render view on a walk clip
await tap('#menu-btn');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
await page.waitForTimeout(Number(secs) * 1000);
const grab = () => page.evaluate(() => { const c = document.getElementById('fsd-render'); return Array.from(c.getContext('2d').getImageData(0, 0, c.width, c.height).data); });
const diff = (a, b) => { let k = 0; for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) > 30 || Math.abs(a[i + 1] - b[i + 1]) > 30 || Math.abs(a[i + 2] - b[i + 2]) > 30) k++; return k; };
// the clip may still be playing and the view fades with time: pause the run first so the three pictures come from the same memory
await tap('#pc-live');
await page.waitForFunction(() => /Live stopped|ended|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 }).catch(() => {});
const shot = async (mode) => { await tap('[data-group=gview][data-value=' + mode + ']'); await page.waitForTimeout(1200); return grab(); };
const classes = await shot('classes');
const learned = await shot('learned');
const camera = await shot('camera');
const dClasses = diff(classes, learned), dCamera = diff(camera, learned);
console.log('pixels differing by more than 30: baseline vs classes', dClasses, '| baseline vs camera colours', dCamera);
check(dClasses >= 300, '3a. the Baseline-painted ground differs from the class colours');
check(dCamera >= 1, '3b. the Baseline picture is not the Camera colours picture (the far-only cells are mapped)');
if (dCamera < 1) console.log('   (if the fit is close to the identity, or no cell was seen only far away, this limit cannot be met by this clip)');

// back to a network
await tap('#menu-btn');
await tap('.fsd-nav[data-pane=dev]');
await tap('[data-group=trainarch][data-value=regression]');
await page.waitForTimeout(500);
line = await model();
console.log(line);
check(/parameters/.test(line) && !/^Baseline/.test(line), '4a. Regression gives the network model line again');
check(errs.length === 0, '4b. no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
await browser.close(); server.close();
console.log(fails ? fails + ' FAILURES' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
