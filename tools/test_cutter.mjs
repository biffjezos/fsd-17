// The video cutter page in headless Chromium: cuts a piece out of a video and checks the saved file.
//   node tools/test_cutter.mjs <video> <start s> <end s> <out.mp4|webm>
// Needs ffprobe to read the duration of the result.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, start, end, outFile] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required'] });
const page = await (await browser.newContext({ viewport: { width: 390, height: 844 } })).newPage();
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
await page.goto('http://localhost:' + server.address().port + '/cutter.html');
await page.waitForFunction(() => document.getElementById('ct-out').textContent.startsWith('Pick a video'), null, { timeout: 20000 });
await page.setInputFiles('#ct-file', video);
await page.waitForFunction(() => document.getElementById('ct-out').textContent.includes('Move the picture'), null, { timeout: 20000 });
console.log(await page.textContent('#ct-out'));
await page.fill('#ct-start', start);
await page.fill('#ct-end', end);
await page.click('#ct-cut');
await page.waitForFunction(() => document.querySelector('#ct-links a') || /Failed/.test(document.getElementById('ct-out').textContent), null, { timeout: (Number(end) - Number(start)) * 3000 + 30000 });
console.log(await page.textContent('#ct-out'));
const href = await page.getAttribute('#ct-links a', 'href').catch(() => null);
if (href) {
  const b64 = await page.evaluate(async (h) => { const buf = new Uint8Array(await (await fetch(h)).arrayBuffer()); let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000)); return btoa(s); }, href);
  fs.writeFileSync(outFile, Buffer.from(b64, 'base64'));
  const dur = execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', outFile]).toString().trim();
  console.log('saved', outFile, fs.statSync(outFile).size, 'bytes, duration', dur, 's, wanted', (Number(end) - Number(start)).toFixed(1));
}
console.log(errs.length ? 'page errors: ' + errs.join(' | ') : 'no page errors');
await browser.close(); server.close();
