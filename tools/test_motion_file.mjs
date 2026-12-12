// The experimental Motion setting on a video FILE in headless Chromium (the file plays at its own size, so nothing is cropped like with a fake camera).
//   FOV=<degrees of the long side> node tools/test_motion_file.mjs <video.webm> [seconds] [out-dir]
// Presses Live on the video with Motion on and the depth network, and prints the Motion statistics every 4 s (yaw/pitch/roll since Live began).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, secs = '34'] = process.argv.slice(2);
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
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
await ctx.addInitScript(() => localStorage.setItem('fsd-dev', '1')); // the Depth and Segmentation views exist only in development mode
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
if (process.env.FOV) await page.addInitScript((v) => localStorage.setItem('fsd-fov-long', v), process.env.FOV);
if (process.env.THREADS) await page.addInitScript((v) => localStorage.setItem('fsd-threads', v), process.env.THREADS); // all | half
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const tap = (sel) => page.dispatchEvent(sel, 'click');
await tap('[data-group=motion][data-value=on]');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=depth]');
await tap('#pc-live');
await page.waitForFunction(() => /frames in|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
await page.click('#menu-btn');
await page.click('.fsd-nav[data-pane=about]');
if (process.env.VQ) {
  const q = () => page.evaluate(() => { const v = document.getElementById('pc-video'); const x = v.getVideoPlaybackQuality(); return { t: v.currentTime, total: x.totalVideoFrames, dropped: x.droppedVideoFrames, rate: v.playbackRate, w: v.videoWidth, vis: getComputedStyle(v).display }; });
  const a = await q(); await page.waitForTimeout(4000); const b = await q();
  console.log('video: frames/s', ((b.total - a.total) / 4).toFixed(1), 'dropped', b.dropped - a.dropped, 'play position moved', (b.t - a.t).toFixed(2), 's in 4 s', JSON.stringify(b));
}
if (process.env.POLL) {
  // how often a 5 ms poll of the page sees a new video picture while Live and Motion run (to separate "no pictures" from "slow loop")
  await page.evaluate(() => { const v = document.getElementById('pc-video'); window.__seen = 0; let last = -1; let gapMax = 0; let lastT = performance.now(); const tick = () => { const n = performance.now(); gapMax = Math.max(gapMax, n - lastT); lastT = n; const t = v.getVideoPlaybackQuality().totalVideoFrames; if (t !== last) { window.__seen++; last = t; } window.__gapMax = gapMax; setTimeout(tick, 5); }; tick(); });
}
const t0 = Date.now();
const read = () => page.evaluate(() => {
  const t = document.getElementById('stats').innerText;
  const i = t.indexOf('Motion');
  return t.slice(i, t.indexOf('GPS'));
});
let prev = null;
let unwrapped = 0;
let n = 0;
while ((Date.now() - t0) / 1000 < Number(secs)) {
  await page.waitForTimeout(500);
  const m = (await read()).split('\n').filter((l) => /steps|turned/.test(l)).join(' | ');
  const yaw = Number((/yaw ([+-]\d+)/.exec(m) || [])[1]);
  const sec = (Date.now() - t0) / 1000;
  if (prev !== null && Number.isFinite(yaw)) {
    let d = yaw - prev;
    if (d > 180) d -= 360;
    if (d < -180) d += 360;
    unwrapped += d;
  }
  if (Number.isFinite(yaw)) prev = yaw;
  // the pan ends facing the start again (closure), so the video loops almost seamlessly: yaw keeps adding up past 360
  if (++n % 4 === 0) console.log(sec.toFixed(0) + ' s: yaw since Live ' + unwrapped.toFixed(0) + ' deg | ' + m);
}
if (process.env.POLL) console.log('pictures seen by a 5 ms poll in ' + secs + ' s:', await page.evaluate(() => window.__seen), 'largest gap between polls', (await page.evaluate(() => window.__gapMax)).toFixed(0), 'ms');
await browser.close();
server.close();
if (logs.some((l) => l.includes('pageerror'))) console.log(logs.join('\n'));
