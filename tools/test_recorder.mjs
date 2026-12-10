// End-to-end test of the recorder in headless Chromium.
//   node tools/test_recorder.mjs <fake-camera.y4m> <outDir> [seconds]
// A fake camera plays the y4m; this script (test code, not part of the app) injects DeviceMotion / DeviceOrientation
// events with known values at ~60 Hz and moves the emulated GPS once a second. It clicks the page's own buttons,
// saves both files through the page's own links, and writes what it injected next to them (injected.json) so
// tools/check_recording.py can compare the two.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = require('playwright'));
} catch {
  ({ chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright')));
}

const [y4m, outDir, secArg] = process.argv.slice(2);
if (!y4m || !outDir) {
  console.error('usage: test_recorder.mjs <fake-camera.y4m> <outDir> [seconds]');
  process.exit(2);
}
const seconds = +(secArg || 7);
fs.mkdirSync(outDir, { recursive: true });

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../web');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (p.endsWith('/')) p += 'recorder.html';
  const f = path.join(root, p);
  if (!f.startsWith(root) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = 'http://127.0.0.1:' + server.address().port + '/';

const browser = await chromium.launch({
  args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(y4m)],
});
const ctx = await browser.newContext({
  viewport: { width: 412, height: 915 },
  permissions: ['camera', 'geolocation'],
  geolocation: { latitude: 48.137, longitude: 11.575, accuracy: 5 },
  acceptDownloads: true,
});
const page = await ctx.newPage();
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto(base, { waitUntil: 'load' });
await page.waitForFunction(() => document.getElementById('status').textContent.startsWith('Ready'), null, { timeout: 15000 });

// A first, short recording in the same page: a second recording must not log frames twice (real-phone bug, 9 Dec).
await page.click('#start');
await page.waitForFunction(() => document.getElementById('status').textContent.startsWith('● REC'), null, { timeout: 20000 });
await page.waitForTimeout(1500);
await page.click('#stop');
await page.waitForFunction(() => document.querySelectorAll('#links a').length === 2, null, { timeout: 30000 });

await page.click('#start');
await page.waitForFunction(() => document.getElementById('status').textContent.startsWith('● REC'), null, { timeout: 20000 });

// Known sensor values (test code only): gyro alpha is a 0.5 Hz sine of 40 deg/s, 60 Hz; orientation at 30 Hz.
if (!process.env.NOSENSORS) await page.evaluate(() => {
  window.__inj = { motion: [], ori: [] };
  let k = 0;
  window.__timer = setInterval(() => {
    const t = k++ / 60;
    const rot = { alpha: 40 * Math.sin(2 * Math.PI * 0.5 * t), beta: 5 * Math.cos(2 * Math.PI * t), gamma: -3 };
    const ev = new DeviceMotionEvent('devicemotion', {
      acceleration: { x: 0.1, y: 0.2, z: 0.3 },
      accelerationIncludingGravity: { x: 0.1, y: 9.9, z: 0.3 },
      rotationRate: rot,
      interval: 16.7,
    });
    window.dispatchEvent(ev);
    window.__inj.motion.push({ t: ev.timeStamp, alpha: rot.alpha, beta: rot.beta, gamma: rot.gamma });
    if (k % 2 === 0) {
      const a = (t * 20) % 360;
      const oe = new DeviceOrientationEvent('deviceorientationabsolute', { alpha: a, beta: 10, gamma: -5, absolute: true });
      window.dispatchEvent(oe);
      window.__inj.ori.push({ t: oe.timeStamp, a });
    }
  }, 1000 / 60);
});

const gpsTruth = [];
const t0 = Date.now();
let marked = false;
for (let i = 0; Date.now() - t0 < seconds * 1000; i++) {
  const g = { latitude: 48.137 + i * 1e-5, longitude: 11.575 + i * 2e-5, accuracy: 5 };
  await ctx.setGeolocation(g);
  gpsTruth.push(g);
  if (!marked && Date.now() - t0 > seconds * 450) {
    await page.click('#mark');
    marked = true;
  }
  await page.waitForTimeout(1000);
}
const midStatus = await page.textContent('#status');
if (process.env.NOSENSORS) console.log('status while recording without sensors:\n' + midStatus);
const injected = await page.evaluate(() => {
  clearInterval(window.__timer);
  return window.__inj || { motion: [], ori: [] };
});
await page.screenshot({ path: path.join(outDir, 'recording.png') });
await page.click('#stop');
await page.waitForFunction(() => document.querySelectorAll('#links a').length === 2, null, { timeout: 30000 });
const status = await page.textContent('#status');
const reportAfterStop = await page.textContent('#report');
if (!/imu\s+\d+/.test(reportAfterStop) || !/frames\s+\d+/.test(reportAfterStop)) throw new Error('no report on the page after Stop:\n' + reportAfterStop);
const files = [];
for (const a of await page.$$('#links a')) {
  const [dl] = await Promise.all([page.waitForEvent('download'), a.click()]);
  const dest = path.join(outDir, dl.suggestedFilename());
  await dl.saveAs(dest);
  files.push(dest);
}
// the file picker must give the same report for the saved log
await page.evaluate(() => { document.getElementById('report').textContent = ''; });
await page.setInputFiles('#open', files.find((f) => f.endsWith('.jsonl')));
await page.waitForFunction(() => document.getElementById('report').textContent.includes('log v1'), null, { timeout: 10000 });
const reportFromFile = await page.textContent('#report');
const body = (t) => t.split('\n').filter((l) => /^(imu|orientation|frames|gps)\s/.test(l)).join('\n');
if (body(reportFromFile) !== body(reportAfterStop)) throw new Error('report from the picked file differs:\n' + reportFromFile + '\n---\n' + reportAfterStop);
fs.writeFileSync(path.join(outDir, 'report.txt'), reportFromFile);
fs.writeFileSync(path.join(outDir, 'injected.json'), JSON.stringify({ injected, gpsTruth }));
fs.writeFileSync(path.join(outDir, 'console.log'), logs.join('\n'));
await page.screenshot({ path: path.join(outDir, 'stopped.png'), fullPage: true });
await browser.close();
server.close();
console.log(status);
console.log(files.join('\n'));
