// The download dialog shows how far a download is, and continues after a broken connection (Biff, 12 Dec 2026: "the download could be a bit
// more verbose, we know the size, a % indicator in the pop-up", "the connectivity could be unreliable").
//   node tools/test_download_progress.mjs        (needs web/pkg-perception and web/pkg-sw built, headless Chromium)
// The weights file is served by the test itself (a 24 MB random blob, throttled, with the CORS headers of a file host: Range allowed,
// content-range exposed), through a weights.json that the test server rewrites so that the first network file the page asks for lives
// there. The page then cannot make a network of it: the test ends at the sha256 check / the parse error, which is not what is measured.
// Limits, written BEFORE the first run:
//  1 while the file comes the dialog shows a bar and text with "%", "MB" and "/s" and "left"; the bar width only grows; at least 5 different
//    readings are seen; the buttons are switched off while it runs
//  2 the server cuts the first answer after about 40 %: the dialog says the download failed AND how far it got, the bar stays, and the button
//    now says "Continue the download (from ... MB)"
//  3 pressing it sends `Range: bytes=<n>-` with n equal to the bytes the first answer delivered (within one chunk), the server sends only the
//    rest: the bytes the server wrote over both answers are at most 1.02 x the file
//  4 the pieces make the file: the sha256 check passes (the dialog closes, no message about a wrong sha256)
//  5 pressing the X during a download stops it (the server sees the connection close before the end), the dialog closes, a new dialog
//    for the same file offers a plain "Download" (nothing kept)
//  6 the dialog with the bar stays inside the screen at 390x844 and at 820x280
//  no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };

const SIZE = 24 * 1024 * 1024, CHUNK = 256 * 1024, DELAY = 60;
const blob = crypto.randomBytes(SIZE);
const sha = crypto.createHash('sha256').update(blob).digest('hex');

// file host: Range, CORS, throttled; behaviour is steered by `mode`
let mode = 'cut'; // 'cut' (first answer breaks at 40 %), 'slow' (never ends fast), 'ok'
const asked = []; // {range, start, wrote, closedEarly}
const host = http.createServer((q, r) => {
  const cors = { 'access-control-allow-origin': '*', 'access-control-allow-headers': 'range', 'access-control-expose-headers': 'content-range, content-length', 'access-control-allow-methods': 'GET, HEAD, OPTIONS' };
  if (q.method === 'OPTIONS') { r.writeHead(204, cors); r.end(); return; }
  const m = /bytes=(\d+)-(\d*)/.exec(q.headers.range || '');
  const start = m ? Number(m[1]) : 0, end = m && m[2] ? Number(m[2]) : SIZE - 1;
  if (m && start === 0 && end === 0) { r.writeHead(206, { ...cors, 'content-range': `bytes 0-0/${SIZE}`, 'content-length': 1 }); r.end(blob.subarray(0, 1)); return; } // the size probe
  const rec = { range: q.headers.range || null, start, wrote: 0, closedEarly: false, done: false };
  asked.push(rec);
  r.writeHead(m ? 206 : 200, { ...cors, 'content-type': 'application/octet-stream', 'content-length': end - start + 1, ...(m ? { 'content-range': `bytes ${start}-${end}/${SIZE}` } : {}) });
  let pos = start;
  const limit = mode === 'cut' && start === 0 ? Math.floor(SIZE * 0.4 / CHUNK) * CHUNK : end + 1;
  r.on('close', () => { if (!rec.done) rec.closedEarly = true; });
  const tick = () => {
    if (r.destroyed) return;
    if (pos >= limit) { rec.done = true; if (limit < end + 1) { q.socket.destroy(); } else { r.end(); } return; }
    const to = Math.min(pos + CHUNK, limit);
    r.write(blob.subarray(pos, to)); rec.wrote += to - pos; pos = to;
    setTimeout(tick, mode === 'slow' ? 400 : DELAY);
  };
  tick();
});
await new Promise((ok) => host.listen(0, ok));
const hostUrl = `http://localhost:${host.address().port}/weights.bin`;

// app server: the page's own files, with the first weights entry pointing at the file host
const manifest0 = JSON.parse(fs.readFileSync(path.join(web, 'pkg-perception/weights.json'), 'utf8'));
const target = Object.keys(manifest0).find((k) => /safetensors$/.test(k) && /outdoor/.test(k) && /small/.test(k)) || Object.keys(manifest0).find((k) => /safetensors$/.test(k));
const manifest = { ...manifest0, [target]: { sha256: sha, url: hostUrl } };
const app = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  if (u.endsWith('/weights.json')) { r.setHeader('content-type', 'application/json'); r.end(JSON.stringify(manifest)); return; }
  const f = path.join(web, u === '/' ? 'index.html' : u);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => app.listen(0, ok));
const base = `http://localhost:${app.address().port}/`;

let failed = 0;
const check = (ok, what, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + what + (extra ? ' | ' + extra : '')); if (!ok) failed++; };
const browser = await chromium.launch();
const errors = [];
async function open(viewport = { width: 390, height: 844 }) {
  const ctx = await browser.newContext({ viewport });
  await ctx.addInitScript(() => { localStorage.setItem('fsd-compute', 'cpu'); localStorage.setItem('fsd-dev', '1'); delete window.showSaveFilePicker; });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(base);
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
  await page.waitForFunction(() => document.getElementById('model-dlg')?.classList.contains('show'), null, { timeout: 60000 });
  return { ctx, page };
}
const dlg = (page) => page.evaluate(() => ({
  title: document.getElementById('md-title').textContent,
  msg: document.getElementById('md-msg').textContent,
  msgHidden: document.getElementById('md-msg').classList.contains('d-none'),
  progHidden: document.getElementById('md-prog').classList.contains('d-none'),
  prog: document.getElementById('md-prog-t').textContent,
  bar: parseFloat(document.getElementById('md-bar').style.width) || 0,
  auto: document.getElementById('md-auto-t').textContent,
  disabled: ['md-auto', 'md-save', 'md-file'].map((i) => document.getElementById(i).disabled),
  open: document.getElementById('model-dlg').classList.contains('show'),
}));
const fits = (page) => page.evaluate(() => {
  const w = innerWidth, h = innerHeight;
  return ['model-dlg', 'md-close', 'md-prog', 'md-auto', 'md-save', 'md-file'].every((i) => { const b = document.getElementById(i).getBoundingClientRect(); return b.width > 0 && b.left >= -1 && b.right <= w + 1 && b.top >= -1 && b.bottom <= h + 1; });
});

// --- 1 to 4: a download that breaks and continues
let { ctx, page } = await open();
let d = await dlg(page);
check(d.title === target, 'the dialog is about the file served by the test', d.title);
check(d.progHidden, 'no bar before a button is pressed');
mode = 'cut';
await page.dispatchEvent('#md-auto', 'click');
const readings = new Set(); let lastBar = -1, monotonic = true, sawText = false, sawDisabled = false;
const t0 = Date.now();
while (Date.now() - t0 < 60000) {
  d = await dlg(page);
  if (!d.msgHidden && /failed/.test(d.msg)) break;
  if (d.prog) { readings.add(d.prog); if (d.bar < lastBar - 0.01) monotonic = false; lastBar = d.bar; if (/%/.test(d.prog) && /MB/.test(d.prog) && /\/s/.test(d.prog) && /left/.test(d.prog)) sawText = true; if (d.disabled.every(Boolean)) sawDisabled = true; }
  await page.waitForTimeout(80);
}
console.log('last reading:', d.prog, '| bar', d.bar, '| button:', d.auto);
console.log('message:', d.msg.slice(0, 220));
check(sawText, '1a the text has %, MB, /s and "left"');
check(monotonic && readings.size >= 5, `1b the bar only grows, ${readings.size} different readings`);
check(sawDisabled, '1c the three buttons are switched off while it runs');
check(/failed/.test(d.msg) && /stopped after/.test(d.msg), '2a the dialog says it failed and how far it got');
check(d.bar > 30 && d.bar < 60, '2b the bar stays where it got to', `${d.bar.toFixed(1)} %`);
check(/^Continue the download \(from/.test(d.auto), '2c the button offers to continue', d.auto);
check(d.disabled.every((x) => !x), '2d the buttons are on again');
const first = asked[asked.length - 1];
await page.dispatchEvent('#md-auto', 'click');
const t1 = Date.now();
while (Date.now() - t1 < 90000 && (await dlg(page)).open) await page.waitForTimeout(100);
await page.waitForTimeout(500);
const second = asked[asked.length - 1];
const delivered = first.wrote;
console.log('first answer wrote', first.wrote, '| second range', second.range, 'wrote', second.wrote);
const wantStart = Math.floor(SIZE * 0.4 / CHUNK) * CHUNK;
check(second !== first && second.range === `bytes=${second.start}-` && Math.abs(second.start - delivered) <= CHUNK, '3a the second request asks for the rest with Range', `range ${second.range}, first delivered ${delivered}`);
check(Math.abs(second.start - wantStart) <= CHUNK, '3b it asks from where the first answer broke', `${second.start} vs ${wantStart}`);
const total = asked.reduce((a, x) => a + x.wrote, 0);
check(total <= SIZE * 1.02, '3c the server wrote the file once', `${(total / SIZE).toFixed(3)} x`);
d = await dlg(page);
const status = await page.evaluate(() => document.getElementById('fsd-status-t').textContent + ' | ' + document.getElementById('pc-out').textContent);
console.log('after:', status.replace(/\s+/g, ' ').slice(0, 200));
check(!/sha256/.test(d.msg), '4 the pieces make the file (no sha256 complaint)', d.msg.slice(0, 100));
await ctx.close();

// --- 5: the X during a download
asked.length = 0; mode = 'slow';
({ ctx, page } = await open());
await page.dispatchEvent('#md-auto', 'click');
await page.waitForFunction(() => /MB/.test(document.getElementById('md-prog-t').textContent), null, { timeout: 30000 });
await page.waitForTimeout(1500);
await page.dispatchEvent('#md-close', 'click');
await page.waitForTimeout(1500);
const x = asked[asked.length - 1];
check(x && x.closedEarly, '5a the server sees the connection closed before the end', `wrote ${x?.wrote}`);
d = await dlg(page);
check(!d.open, '5b the dialog closed after the X', `open ${d.open}`);
// another size of the same scene needs the same weights file: its dialog must offer a plain Download, nothing of the first part is kept
await page.dispatchEvent('[data-group=depthsize][data-value="1"]', 'click');
await page.waitForFunction(() => document.getElementById('model-dlg')?.classList.contains('show'), null, { timeout: 30000 });
d = await dlg(page);
check(d.title === target && d.auto === 'Download', '5c a new dialog for the same file offers a plain Download', `${d.title} / ${d.auto}`);
await ctx.close();

// --- 6: the layout
for (const vp of [{ width: 390, height: 844 }, { width: 820, height: 280 }]) {
  asked.length = 0; mode = 'slow';
  ({ ctx, page } = await open(vp));
  await page.dispatchEvent('#md-auto', 'click');
  await page.waitForFunction(() => /MB/.test(document.getElementById('md-prog-t').textContent), null, { timeout: 30000 });
  check(await fits(page), `6 dialog with the bar inside the screen at ${vp.width}x${vp.height}`);
  await page.screenshot({ path: path.join(process.env.OUT || '/tmp', `download_progress_${vp.width}x${vp.height}.png`) });
  await ctx.close();
}
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
console.log(failed ? `${failed} CHECK(S) FAILED` : 'ALL PASSED');
await browser.close(); app.close(); host.close();
process.exit(failed ? 1 : 0);
