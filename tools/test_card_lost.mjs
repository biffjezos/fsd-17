// The browser takes the graphics card away while the app runs (Biff's phone: "graphics device lost (Unknown) ... BufferAsyncError").
// The test destroys the page's WebGPU device from outside (`GPUDevice.destroy()`, which sends the same device-lost callback; the reason
// is "Destroyed" here, "Unknown" on the phone). Headless Chromium has only the software adapter (SwiftShader).
//   node tools/test_card_lost.mjs <camera.y4m>
// Limits set BEFORE the first run:
//  1. Compute Auto, networks loaded on "card and CPU worker": after the device is destroyed the Compute icon on the status bar turns bad
//     (red) within 5 s, its title says the card was lost, and the status line says so (no page error);
//  2. live in the Depth view afterwards: pictures keep coming (depth time shown, no "Failed"), and the passes counted on the card do not
//     grow while the passes on the CPU do (Auto leaves the lost card out, visibly);
//  3. changing a network size starts the card again: the icon is no longer bad, the networks load, "places: card and CPU worker" again;
//  4. no page errors during all this.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const cam = process.argv[2];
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
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, permissions: ['camera'] });
await ctx.addInitScript(() => {
  localStorage.setItem('fsd-dev', '1');
  localStorage.setItem('fsd-power', 'full');
  if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0');
  if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0');
  // keep a handle on every device the page makes, so that the test can take it away
  window.__devs = [];
  const orig = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...a) { const d = await orig.apply(this, a); window.__devs.push(d); return d; };
});
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS);
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errs.push('console: ' + m.text()); });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const tap = (sel) => page.dispatchEvent(sel, 'click');
const text = (id) => page.evaluate((i) => document.getElementById(i)?.textContent || '', id);
const icon = () => page.evaluate(() => { const e = document.getElementById('sb-comp'); return { cls: e.className, title: e.title }; });
const where = async () => {
  if (!(await page.evaluate(() => document.getElementById('settings').classList.contains('show')))) await tap('#menu-btn');
  await tap('.fsd-nav[data-pane=about]');
  await tap('.fsd-nav[data-pane=dev]');
  return page.evaluate(() => {
    const dt = [...document.querySelectorAll('#stats dt')].find((d) => d.textContent === 'Where the networks run');
    return dt ? dt.nextElementSibling.innerText : '';
  });
};
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
const loaded = () => page.waitForFunction(() => /Networks loaded|failed|cancel/i.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 600000 });
await loaded();
let line = await where();
check(/places: card and CPU worker/.test(line), '0. Auto: card and CPU worker');
check(!/bad/.test((await icon()).cls), '0b. the Compute icon is not bad before');
await tap('#settings-close');

// 1
const n = await page.evaluate(() => { window.__devs.forEach((d) => d.destroy()); return window.__devs.length; });
console.log('devices destroyed:', n);
await page.waitForFunction(() => /\bbad\b/.test(document.getElementById('sb-comp').className), null, { timeout: 5000 }).catch(() => {});
const ic = await icon();
console.log('icon:', ic.cls, '|', ic.title.slice(0, 200));
check(/\bbad\b/.test(ic.cls) && /lost/.test(ic.title), '1. the Compute icon turns bad and says the card was lost');
const st = await text('fsd-status-t');
console.log('status line:', st.slice(0, 220));
check(/graphics card was lost/.test(st), '1b. the status line says the card was lost');

// 2
await tap('[data-group=view][data-value=depth]');
const before = await where();
const gpuBefore = Number((before.match(/passes: (\d+) on the GPU/) || [])[1] || 0);
const cpuBefore = Number((before.match(/on the GPU, (\d+) on the CPU/) || [])[1] || 0);
await tap('#pc-live');
await page.waitForFunction(() => /depth \d+ ms|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 300000 });
await page.waitForTimeout(15000);
const live = await text('pc-out');
console.log(live.split('\n').slice(0, 3).join(' | ').slice(0, 250));
check(/depth \d+ ms/.test(live) && !/Failed/.test(live), '2. live depth keeps producing pictures after the loss');
await tap('#pc-live');
await page.waitForFunction(() => /Live stopped|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });
const after = await where();
const gpuAfter = Number((after.match(/passes: (\d+) on the GPU/) || [])[1] || 0);
const cpuAfter = Number((after.match(/on the GPU, (\d+) on the CPU/) || [])[1] || 0);
console.log(`passes on the GPU ${gpuBefore} -> ${gpuAfter}, on the CPU ${cpuBefore} -> ${cpuAfter}`);
check(cpuAfter > cpuBefore && gpuAfter === gpuBefore, '2b. the new passes ran on the CPU, none on the lost card');

// 3: a change of a network size starts the card again
await tap('[data-group=depthsize][data-value="1"]');
await page.waitForTimeout(500);
await page.waitForFunction(() => /Networks loaded|failed|cancel/i.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
const ic3 = await icon();
const l3 = await where();
console.log('after the size change:', ic3.cls, '|', l3.split('\n')[0]);
check(!/\bbad\b/.test(ic3.cls) && /places: card and CPU worker/.test(l3), '3. a new network size starts the card again (icon normal, card and CPU worker)');
check(errs.length === 0, `4. no page errors (${errs.length}) ${errs.slice(0, 3).join(' | ')}`);
console.log(fails ? `${fails} CHECK(S) FAILED` : 'ALL PASSED');
await browser.close();
server.close();
process.exit(fails ? 1 : 0);
