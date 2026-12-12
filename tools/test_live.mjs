// Live camera on the perception page in headless Chromium with a fake camera that plays a video file (y4m or mjpeg).
//   node tools/test_live.mjs <camera.y4m> [depth|seg|both|camera] [seconds]
// Loads the depth network, starts Live camera for some seconds, presses Stop, prints the page text and a screenshot path.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [cam, mode = 'depth', secs = '25'] = process.argv.slice(2);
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
const browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
const ctx = await browser.newContext({ serviceWorkers: process.env.BUILD === 'single' ? 'block' : 'allow', viewport: { width: Number(process.env.W || 390), height: Number(process.env.H || 844) }, deviceScaleFactor: 2, permissions: ['camera'] });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
await ctx.addInitScript(() => { localStorage.setItem('fsd-compute', 'cpu'); localStorage.setItem('fsd-dev', '1'); }); // headless Chromium has navigator.gpu but no adapter: Auto would report that error
await ctx.addInitScript(() => localStorage.setItem('fsd-dev', '1')); // the Depth and Segmentation views exist only in development mode
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
if (process.env.FOV) await page.addInitScript((v) => localStorage.setItem('fsd-fov-long', v), process.env.FOV); // calibration of the motion field of view (long side, degrees)
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {}); // the page reloads once when the service worker takes over
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const text = (id) => page.textContent('#' + id);
const tap = (sel) => page.dispatchEvent(sel, 'click');
// the networks load themselves when the live loop needs them
if (process.env.MOTION) await tap('[data-group=motion][data-value=on]'); // MOTION=1: the experimental motion tracker
if (mode === 'both') await tap('[data-group=view][data-value=render]'); // the Render view runs both networks
else await tap('[data-group=view][data-value=' + (mode === 'seg' ? 'seg' : mode === 'camera' ? 'camera' : 'depth') + ']');
console.log('view:', await page.textContent('[data-group=view].active'));
if (process.env.GAPS) {
  // main-thread responsiveness: a 10 ms timer; its largest and 95th percentile gaps show how long the page was blocked
  await page.evaluate(() => { window.__gaps = []; let last = performance.now(); setInterval(() => { const n = performance.now(); window.__gaps.push(n - last); last = n; }, 10); });
}
await tap('#pc-live');
await page.waitForFunction(() => /frames in|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
await page.waitForTimeout(Number(secs) * 1000);
if (process.env.GAPS) {
  const g = await page.evaluate(() => { const a = window.__gaps.slice().sort((x, y) => x - y); return { n: a.length, p50: a[Math.floor(a.length / 2)], p95: a[Math.floor(a.length * 0.95)], max: a[a.length - 1], threaded: self.crossOriginIsolated && localStorage.getItem('fsd-compute') !== 'gpu' }; });
  console.log('timer gaps (ms) with a 10 ms timer:', JSON.stringify(g));
}
console.log('--- while running');
console.log(await text('pc-out'));
await page.screenshot({ path: path.join(path.dirname(path.resolve(cam)), 'live-' + mode + (process.env.W ? '-' + process.env.W : '') + '.png') });
if (process.env.MOTION) { await page.click('#menu-btn'); await page.click('.fsd-nav[data-pane=about]'); await page.waitForTimeout(2500); }
if (process.env.MOTION) console.log('--- motion\n' + await page.evaluate(() => document.getElementById('stats').innerText));
await tap('#pc-live');
await page.waitForFunction(() => /Live stopped|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });
console.log('--- after stop');
console.log(await text('pc-out'));
if (process.env.SETTINGS_SHOTS) {
  // the settings dialog, every pane
  await page.click('#menu-btn');
  console.log(await page.evaluate(() => { const r = document.querySelector('.fsd-nav').getBoundingClientRect(); const e = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2); const m = document.getElementById('settings'); return JSON.stringify(r) + ' -> ' + e.tagName + '#' + e.id + ' | modal ' + getComputedStyle(m).display + ' ' + m.className + ' | backdrop ' + getComputedStyle(document.getElementById('backdrop')).display; }));
  await page.screenshot({ path: path.join(path.dirname(path.resolve(cam)), 'settings-open.png') });
  for (const pane of ['view', 'dev', 'about']) {
    await page.dispatchEvent('.fsd-nav[data-pane=' + pane + ']', 'click');
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(path.dirname(path.resolve(cam)), 'settings-' + pane + (process.env.W ? '-' + process.env.W : '') + '.png') });
  }
}
await browser.close();
server.close();
if (logs.some((l) => l.includes('pageerror'))) console.log(logs.join('\n'));
