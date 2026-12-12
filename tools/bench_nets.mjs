// Speed of the depth and segmentation passes in the page (CPU worker), same clip, view by view, for A/B comparisons of the engine.
//   node tools/bench_nets.mjs <video> [seconds-per-view=45] [depthsize=0|1] [segsize=0|1]
// Prints the average pass times the page itself reports (Development > Latest message) and writes the depth/class numbers so two builds
// can be compared for identical output: nearest / median distance and the class shares.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, secs = '45', ds = '0', ss = '0'] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(([d, s]) => { for (const [k, v] of Object.entries({ 'fsd-depthsize': d, 'fsd-segsize': s, 'fsd-compute': 'cpu', 'fsd-dev': '1', 'fsd-power': 'full' })) localStorage.setItem(k, v); }, [ds, ss]);
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('pageerror', (e) => logs.push(e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
const tap = (s) => page.dispatchEvent(s, 'click');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
for (const view of ['depth', 'seg']) {
  await tap('[data-group=view][data-value=' + view + ']');
  await page.waitForTimeout(1000);
  await tap('#pc-live');
  await page.waitForTimeout(Number(secs) * 1000);
  const out = await page.evaluate(() => document.getElementById('pc-out').textContent);
  console.log(view + ': ' + out.split('\n').filter((l) => /^(depth|segmentation)/.test(l)).join(' | '));
  await tap('#pc-live');
  await page.waitForTimeout(3000);
}
console.log(logs.length ? 'ERRORS ' + logs.join(' | ') : 'no page errors');
await browser.close(); server.close();
