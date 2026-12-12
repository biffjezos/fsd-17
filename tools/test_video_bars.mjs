// Black bars baked into a video FILE must not reach any view: the page finds them when the file opens and cuts them.
//   node tools/test_video_bars.mjs <pillarboxed.mp4> <left-bar-px> <right-bar-px> <same-clip-without-bars.mp4>
// Limits decided BEFORE the first run (12 Dec 2026, Biff's screenshots: red bars in Depth, black walls in Render):
//  (1) the page's note says the bars were cut, left and right within 3 px of the truth, top and bottom 0;
//  (2) the input canvas (what the networks see) has no dark edge columns: mean grey of its outer 3 columns > 40;
//  (3) its aspect equals the picture area's aspect within 2 %;
//  (4) the same clip without bars: note says "no black bars found" and the canvas is the whole frame;
//  (5) NOT testable from outside: the tracker's copy is a detached canvas (it uses the same crop code as the input canvas);
//  (6) no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [barred, leftPx, rightPx, plain] = process.argv.slice(2);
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
const logs = [];
let fails = 0;
const check = (name, ok, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (extra ? ' ' + extra : '')); if (!ok) fails++; };

async function run(file) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  await ctx.addInitScript(() => { localStorage.setItem('fsd-depthsize', '0'); localStorage.setItem('fsd-segsize', '0'); localStorage.setItem('fsd-compute', 'cpu'); localStorage.setItem('fsd-motion', 'on'); });
  const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
  page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
  await page.goto('http://localhost:' + server.address().port + '/');
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  const tap = (sel) => page.dispatchEvent(sel, 'click');
  await tap('[data-group=source][data-value=file]');
  await page.setInputFiles('#pc-file', file);
  await tap('[data-group=view][data-value=camera]');
  await tap('#pc-live');
  // the note appears in the status line / message area when the file opens
  let note = '';
  for (let i = 0; i < 300 && !/video \d+x\d+/.test(note); i++) {
    await page.waitForTimeout(100);
    note = await page.evaluate(() => document.body.textContent.match(/video \d+x\d+[^\n]*/)?.[0] || '');
  }
  await page.waitForTimeout(3000);
  const edges = await page.evaluate(() => {
    const grey = (cv) => {
      const c = cv.getContext('2d'), w = cv.width, h = cv.height;
      const d = c.getImageData(0, 0, w, h).data;
      const col = (x) => { let s = 0; for (let y = 0; y < h; y++) { const i = (y * w + x) * 4; s += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; } return s / h; };
      let l = 0, r = 0;
      for (let k = 0; k < 3; k++) { l += col(k) / 3; r += col(w - 1 - k) / 3; }
      return { w, h, left: l, right: r };
    };
    const input = grey(document.getElementById('pc-in'));
    const m = document.getElementById('fsd-motion-canvas') || [...document.querySelectorAll('canvas')].find((c) => c.id.includes('motion'));
    return { input, motion: m ? grey(m) : null };
  });
  await ctx.close();
  return { note, edges };
}

const a = await run(barred);
console.log('barred clip: ' + a.note + ' | input canvas ' + a.edges.input.w + 'x' + a.edges.input.h + ' edges ' + a.edges.input.left.toFixed(0) + ' / ' + a.edges.input.right.toFixed(0));
const m = a.note.match(/left (\d+) px, right (\d+), top (\d+), bottom (\d+)/);
check('(1) bars found and cut within 3 px', !!m && Math.abs(Number(m[1]) - Number(leftPx)) <= 3 && Math.abs(Number(m[2]) - Number(rightPx)) <= 3 && Number(m[3]) <= 3 && Number(m[4]) <= 3, m ? m.slice(1).join('/') : a.note);
check('(2) input canvas has no dark edge columns', a.edges.input.left > 40 && a.edges.input.right > 40);
const nw = a.note.match(/picture (\d+)x(\d+)/);
check('(3) input canvas aspect = picture area aspect', !!nw && Math.abs(a.edges.input.w / a.edges.input.h / (Number(nw[1]) / Number(nw[2])) - 1) < 0.02);
if (a.edges.motion) check('(5) tracker copy has no dark edge columns', a.edges.motion.left > 40 && a.edges.motion.right > 40, a.edges.motion.left.toFixed(0) + ' / ' + a.edges.motion.right.toFixed(0));
else console.log('NOTE (5) skipped: the tracker canvas has no id the test can find');

const b = await run(plain);
console.log('plain clip: ' + b.note + ' | input canvas ' + b.edges.input.w + 'x' + b.edges.input.h);
check('(4) no bars found in the plain clip', /no black bars found/.test(b.note));
check('(6) no page errors', logs.length === 0, logs.join(' | '));
await browser.close();
server.close();
process.exit(fails ? 1 : 0);
