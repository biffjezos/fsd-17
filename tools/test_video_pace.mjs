// A video FILE in the Render view with the CPU slowed down like a phone (default 6x): the clip must play ONCE, wait while the
// networks load, and run slowly enough that the memory gets about one picture per clip second or better.
//   node tools/test_video_pace.mjs <video.mp4> [cpu-throttle=6] [min-pictures-per-clip-second=1.0]
// Limits decided BEFORE the first run (10-11 Dec 2026): (1) the page ends the live run by itself when the clip has ended,
// (2) the clip did not advance while the networks were loading (video time <= 1 s when the first picture arrived),
// (3) pictures in the memory >= clip seconds x limit, (4) the playback rate was below 1 while the networks ran.
// The old behaviour (loop, real time, running while loading) fails (1)-(3): that is the Biff phone case (6.7 s per picture).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, throttle = '6', limit = '1.0'] = process.argv.slice(2);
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
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => document.getElementById('pc-out').textContent.startsWith('WebGPU in this browser'), null, { timeout: 30000 });
const cdp = await ctx.newCDPSession(page);
await cdp.send('Emulation.setCPUThrottlingRate', { rate: Number(throttle) });
const tap = (sel) => page.dispatchEvent(sel, 'click');
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
const probe = () => page.evaluate(() => {
  const v = document.getElementById('pc-video');
  const t = document.getElementById('pc-out').textContent;
  const m = t.match(/memory (\d+) pictures/);
  return { time: v.currentTime, rate: v.playbackRate, paused: v.paused, ended: v.ended, dur: v.duration, pictures: m ? Number(m[1]) : 0, head: t.split('\n').slice(0, 1)[0], end: /The video has ended/.test(t) };
});
const t0 = Date.now();
let firstPicture = null, minRate = 1, last = null, prev = null, passPictures = null, dur = 0;
while ((Date.now() - t0) / 1000 < Number(process.env.MAXWALL || 900)) {
  await page.waitForTimeout(1000);
  last = await probe();
  if (last.dur > 0) dur = last.dur; // the page clears the video when the run ends
  if (!firstPicture && last.pictures >= 1) firstPicture = { ...last, wall: (Date.now() - t0) / 1000 };
  if (last.pictures >= 1 && !last.ended) minRate = Math.min(minRate, last.rate);
  // pictures taken during the FIRST pass of the clip (a looping clip would count the same street again and again)
  if (passPictures === null && prev && (last.time < prev.time - 1 || last.ended)) passPictures = prev.pictures;
  prev = last;
  if (Math.round((Date.now() - t0) / 1000) % 15 === 0) console.log(Math.round((Date.now() - t0) / 1000) + ' s | video ' + last.time.toFixed(1) + '/' + (last.dur || 0).toFixed(1) + ' s rate ' + last.rate.toFixed(3) + (last.paused ? ' paused' : '') + ' | pictures ' + last.pictures);
  if (last.end) break;
}
console.log('video duration ' + dur.toFixed(1) + ' s, ran ' + Math.round((Date.now() - t0) / 1000) + ' s wall (CPU x' + throttle + ')');
console.log('first picture at wall ' + (firstPicture?.wall ?? NaN) + ' s, video time then ' + (firstPicture ? firstPicture.time.toFixed(2) : NaN) + ' s');
if (passPictures === null) passPictures = last.pictures;
console.log('pictures in the memory ' + last.pictures + ', during the first pass of the clip ' + passPictures + ' = ' + (passPictures / dur).toFixed(2) + ' per clip second, lowest playback rate seen ' + minRate.toFixed(3));
const checks = [
  ['(1) ended by itself', last.end],
  ['(2) clip waited while loading', !!firstPicture && firstPicture.time <= 1.0],
  ['(3) pictures per clip second in the first pass >= ' + limit, passPictures >= dur * Number(limit)],
  ['(4) playback slowed below 1 while the networks ran', minRate < 1],
];
let fails = 0;
for (const [n, ok] of checks) { console.log((ok ? 'PASS ' : 'FAIL ') + n); if (!ok) fails++; }
if (logs.length) console.log(logs.join('\n'));
await browser.close();
server.close();
process.exit(fails ? 1 : 0);
