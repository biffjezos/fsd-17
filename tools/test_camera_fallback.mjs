// A phone that cannot start 1080p ("Could not start video source", seen on a real phone): the recorder must fall back
// and say so in the log.   node tools/test_camera_fallback.mjs <fake-camera.y4m>
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'recorder.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({
  args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.resolve(process.argv[2])],
});
const ctx = await browser.newContext({ permissions: ['camera', 'geolocation'] });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
await page.addInitScript(() => {
  const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  navigator.mediaDevices.getUserMedia = (c) => {
    const w = c && c.video && c.video.width && c.video.width.ideal;
    if (w === 1920) return Promise.reject(new DOMException('Could not start video source', 'NotReadableError'));
    return real(c);
  };
});
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => document.getElementById('status').textContent.startsWith('Ready'));
await page.click('#cam'); // 720p -> 1080p
const label = await page.textContent('#cam');
if (!label.includes('1080p')) throw new Error('camera button label: ' + label);
await page.click('#fps');
if (!(await page.textContent('#fps')).includes('30 required')) throw new Error('fps button label');
await page.click('#start');
await page.waitForFunction(() => document.getElementById('status').textContent.startsWith('● REC'), null, { timeout: 20000 });
await page.waitForTimeout(1500);
await page.click('#stop');
await page.waitForFunction(() => document.getElementById('report').textContent.length > 0, null, { timeout: 20000 });
const report = await page.textContent('#report');
await browser.close();
server.close();
if (!report.includes("camera request '1080p with 30 fps required' failed: NotReadableError")) throw new Error('no failure note:\n' + report);
if (!/camera asked for .*\(the earlier requests failed\)/.test(report)) throw new Error('no fallback note:\n' + report);
console.log('PASS 1080p refused, recording started on a fallback, log says so');
console.log(report.split('\n').filter((l) => /^(note|- camera)/.test(l)).join('\n'));
