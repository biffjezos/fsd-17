// Replay page in headless Chromium.   node tools/test_replay.mjs <video> [<ride.jsonl>] [expectedNetYawDeg tolerance]
// Prints the page's result and writes a screenshot next to the video (replay.png). With an expected net yaw (a video
// whose pan is known exactly) it fails when the measured net yaw is further off than the tolerance.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, log, expect, tol, expectPitch] = process.argv.slice(2).map((a) => (a === '-' ? undefined : a));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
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
const page = await (await browser.newContext({ viewport: { width: 700, height: 1100 } })).newPage();
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/replay.html');
await page.waitForFunction(() => document.getElementById('rv-out').textContent.startsWith('Pick a video'), null, { timeout: 15000 });
await page.setInputFiles('#rv-video-file', video);
if (log) await page.setInputFiles('#rv-log-file', log);
for (let i = 0; i < Number(process.env.FOV_CLICKS || 0); i++) await page.click('#rv-fov'); // 70 -> 80 -> 90 -> 60 -> 70
await page.click('#rv-go');
await page.waitForFunction(() => /yaw from video|no motion could|Failed/.test(document.getElementById('rv-out').textContent), null, { timeout: 280000 });
const text = await page.textContent('#rv-out');
await page.screenshot({ path: path.join(path.dirname(path.resolve(video)), 'replay.png'), fullPage: true });
await browser.close();
server.close();
console.log(text);
if (logs.some((l) => l.includes('pageerror'))) { console.log(logs.join('\n')); process.exit(1); }
if (/^Failed/m.test(text)) process.exit(1);
if (expect !== undefined) {
  const m = text.match(/net ([+-]\d+)°, total path/);
  const net = m ? Number(m[1]) : NaN;
  const ok = Math.abs(net - Number(expect)) <= Number(tol ?? 5);
  console.log((ok ? 'PASS' : 'FAIL') + ' measured net yaw ' + net + ' vs expected ' + expect + ' +/- ' + (tol ?? 5));
  let okp = true;
  if (expectPitch !== undefined) {
    const mp = text.match(/pitch from video: net ([+-]\d+)°/);
    const np = mp ? Number(mp[1]) : NaN;
    okp = Math.abs(np - Number(expectPitch)) <= Number(tol ?? 5);
    console.log((okp ? 'PASS' : 'FAIL') + ' measured net pitch ' + np + ' vs expected ' + expectPitch + ' +/- ' + (tol ?? 5));
  }
  if (!ok || !okp) process.exit(1);
}
