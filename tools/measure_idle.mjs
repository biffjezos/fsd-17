// How much CPU the page uses while nothing is being trained, state by state.
//   node tools/measure_idle.mjs <camera.y4m>
// Measure: CPU seconds of all browser processes (CDP SystemInfo.getProcessInfo) per wall second, over 12 s, i.e. "cores busy".
// Question to answer (Biff: "my laptop runs at full power although I am not even training"): which state uses the cores?
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const cam = process.argv[2];
const browser = await chromium.launch({ args: ['--host-resolver-rules=MAP tile.openstreetmap.org ~NOTFOUND', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(cam)] });
const cdp = await browser.newBrowserCDPSession();
const cpu = async () => (await cdp.send('SystemInfo.getProcessInfo')).processInfo.reduce((a, p) => a + p.cpuTime, 0);
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.route('**://tile.openstreetmap.org/**', (r) => r.abort()); // the proxy resolves host names itself: the resolver rule alone does not keep a test off this host
if (process.env.POWER) await ctx.addInitScript((v) => localStorage.setItem('fsd-power', v), process.env.POWER);
if (process.env.PHONE) await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
await ctx.addInitScript(() => localStorage.setItem('fsd-dev', '1')); // the Depth and Segmentation views exist only in development mode
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
page.on('pageerror', (e) => console.log('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 30000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
const cores = (await page.evaluate(() => navigator.hardwareConcurrency));
async function measure(name, secs = 12) {
  await page.waitForTimeout(1500);
  const c0 = await cpu(); const t0 = Date.now();
  await page.waitForTimeout(secs * 1000);
  const c1 = await cpu(); const t1 = Date.now();
  console.log(name.padEnd(58) + ((c1 - c0) / ((t1 - t0) / 1000)).toFixed(2) + ' cores busy (of ' + cores + ')');
}
await measure('loaded, camera view, camera off');
for (const v of ['depth', 'seg', 'map', 'render', 'quiet', 'camera']) {
  await tap('[data-group=view][data-value=' + v + ']');
  await measure('view ' + v + ', camera off');
}
await tap('[data-group=view][data-value=camera]');
await tap('#pc-live');
await page.waitForFunction(() => /frames in|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });
await measure('LIVE, camera view (no network)');
await tap('#pc-live');
await page.waitForTimeout(2000);
for (const v of ['depth', 'render']) {
  await tap('[data-group=view][data-value=' + v + ']');
  await tap('#pc-live');
  await page.waitForFunction(() => /frames in|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
  await measure('LIVE, ' + v + ' view (networks run)');
  await tap('#pc-live');
  await page.waitForFunction(() => /Live stopped|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 120000 });
  await measure('stopped again, ' + v + ' view');
}
await browser.close();
server.close();
