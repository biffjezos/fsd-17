// The speed test and the offer of a bigger network (Biff, 12 Dec 2026: start with the smallest, time it in the background, offer a bigger one
// by a pop-up only when this machine runs it near real time).      SAFETENSORS=<outdoor small model.safetensors> node tools/test_offer.mjs
// Limits, written BEFORE the first run (sandbox: 4 cores, CPU worker):
//   1 a fresh browser starts with the smallest sizes (depth 196 px, segmentation 192x384) and does not offer anything before the networks are loaded
//   2 when the page predicts a bigger size to take at most 500 ms (the page says its numbers in the dialog text) a pop-up opens, inside the screen at
//     390x844 and 820x280; when no size qualifies, no pop-up opens and the page says why in its latest message (the measured time)
//   3 "Not now" is stored (fsd-offers-no names the size) and the pop-up does not come back after a reload
//   4 "Use it" sets the depth size, the network loads without a new question (the small weights are shared by the sizes), "Networks loaded"
//   5 prediction accuracy (development mode, sizes chosen by hand): the time predicted from 196 px for 266 px and 518 px is within 30 % of the time
//     measured there (the page prints "Speed test: one <size> depth pass takes N ms")
//   6 no page errors
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const SAFE = process.env.SAFETENSORS || '/tmp/claude-0/s/466049834454/scratchpad/big/Small/hf/model.safetensors';
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };
const server = http.createServer((q, r) => {
  const f = path.join(web, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    if (f.endsWith('.onnx') && q.headers.range) { r.statusCode = 206; r.setHeader('content-range', `bytes 0-0/${d.length}`); r.end(d.subarray(0, 1)); return; }
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const base = 'http://localhost:' + server.address().port + '/';
let failed = 0;
const check = (ok, what, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + what + (extra ? ' | ' + extra : '')); if (!ok) failed++; };
const browser = await chromium.launch();
const errors = [];

async function start(settings, viewport = { width: 390, height: 844 }) {
  const ctx = await browser.newContext({ viewport, acceptDownloads: true });
  await ctx.addInitScript((s) => { for (const [k, v] of Object.entries(s)) if (!localStorage.getItem(k)) localStorage.setItem(k, v); }, { 'fsd-compute': 'cpu', ...settings });
  const page = await ctx.newPage();
  await page.addInitScript(ACCEPT_DOWNLOADS);
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(base);
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  return { ctx, page };
}
// answers the file dialog of the depth weights from the local copy (the real source is Hugging Face; the sandbox test must not depend on it)
async function feedDepth(page) {
  for (let i = 0; i < 40; i++) {
    const n = await page.evaluate(() => (document.getElementById('model-dlg').classList.contains('show') ? document.getElementById('md-title').textContent : ''));
    if (/safetensors/.test(n)) { await page.setInputFiles('#md-input', SAFE); return true; }
    if (/Networks loaded/.test(await page.textContent('#fsd-status-t'))) return false;
    await page.waitForTimeout(500);
  }
  return false;
}
const offerOpen = (page) => page.evaluate(() => document.getElementById('offer-dlg').classList.contains('show'));
const loaded = (page, t = 300000) => page.waitForFunction(() => /Networks loaded|failed|cancelled/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: t });
const latest = (page) => page.evaluate(() => document.getElementById('pc-out').textContent);

// ---- 1-3
let offered = false, offerText = '';
{
  const { ctx, page } = await start({});
  const st = await page.evaluate(() => [localStorage.getItem('fsd-depthsize'), localStorage.getItem('fsd-segsize')]);
  const act = await page.evaluate(() => [document.querySelector('[data-group=depthsize].active')?.dataset.value, document.querySelector('[data-group=segsize].active')?.dataset.value]);
  check(act[0] === '0' && act[1] === '0', '1 the default sizes are the smallest', JSON.stringify({ stored: st, active: act }));
  await feedDepth(page);
  await loaded(page);
  check(!(await offerOpen(page)), '1 no offer before the networks are loaded');
  // the speed test starts 3 s after the load and times two passes of each network
  for (let i = 0; i < 240 && !(await offerOpen(page)); i++) {
    if (/Speed test: one segmentation/.test(await latest(page))) break;
    await page.waitForTimeout(500);
  }
  await page.waitForTimeout(1500);
  offered = await offerOpen(page);
  const msg = await latest(page);
  console.log('latest message: ' + msg.split('\n').filter((l) => /Speed test/.test(l)).join(' | '));
  if (offered) {
    offerText = await page.textContent('#of-text');
    console.log('offer: ' + (await page.textContent('#of-title')) + ' | ' + offerText);
    for (const [w, h] of [[390, 844], [820, 280]]) {
      await page.setViewportSize({ width: w, height: h });
      await page.waitForTimeout(300);
      const g = await page.evaluate(() => { const r = (id) => { const b = document.getElementById(id).getBoundingClientRect(); return [b.x, b.y, b.right, b.bottom]; }; return { vw: innerWidth, vh: innerHeight, c: r('of-close'), y: r('of-yes'), n: r('of-no') }; });
      const inside = (b) => b[0] >= -1 && b[1] >= -1 && b[2] <= g.vw + 1 && b[3] <= g.vh + 1;
      check(inside(g.c) && inside(g.y) && inside(g.n), `2 pop-up buttons inside ${w}x${h}`, JSON.stringify([g.c, g.y, g.n].map((b) => b.map(Math.round))));
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.dispatchEvent('#of-no', 'click');
    await page.waitForTimeout(500);
    const no = await page.evaluate(() => localStorage.getItem('fsd-offers-no'));
    check((!(await offerOpen(page)) || /segmentation/.test(await page.textContent('#of-title'))) && /d\d/.test(no || ''), '3 "Not now" closes the depth pop-up (the segmentation one may follow) and is stored', 'offers-no = ' + no + ', open: ' + (await page.textContent('#of-title')));
    await page.reload();
    await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
    await loaded(page);
    await page.waitForTimeout(30000);
    check(!(await offerOpen(page)) || !/depth/.test(await page.textContent('#of-title')) , '3 after a reload the declined size is not offered again', await page.textContent('#of-title'));
  } else {
    check(/Speed test: one 196 px depth pass takes \d+ ms/.test(msg), '2 no size qualifies and the page says the measured time', msg.split('\n').filter((l) => /Speed test/.test(l)).join(' | '));
  }
  await ctx.close();
}

// ---- 4 (only when something was offered)
if (offered) {
  const { ctx, page } = await start({});
  await feedDepth(page);
  await loaded(page);
  for (let i = 0; i < 240 && !(await offerOpen(page)); i++) await page.waitForTimeout(500);
  const title = await page.textContent('#of-title');
  await page.evaluate(() => { document.getElementById('fsd-status-t').textContent = ''; });
  await page.dispatchEvent('#of-yes', 'click');
  await page.waitForTimeout(500);
  const sz = await page.evaluate(() => localStorage.getItem('fsd-depthsize'));
  await loaded(page, 120000);
  const dlg = await page.evaluate(() => document.getElementById('model-dlg').classList.contains('show'));
  check(/depth/.test(title) ? sz !== '0' : true, '4 "Use it" sets the size', title + ' -> depthsize ' + sz);
  check(/Networks loaded/.test(await page.textContent('#fsd-status-t')) && !dlg, '4 the new network loads without a new question', await page.textContent('#fsd-status-t'));
  await ctx.close();
}

// ---- 5 prediction accuracy
{
  const { ctx, page } = await start({ 'fsd-dev': '1', 'fsd-segsize': '0' });
  await feedDepth(page);
  await loaded(page);
  const speed = async (size) => {   // the page's own speed test of the network that is chosen: "Speed test: one <size> depth pass takes N ms" + the predictions
    const want = ['196 px', '266 px', '518 px'][size];
    for (let i = 0; i < 360; i++) {
      const m = (await latest(page)).match(new RegExp('one ' + want + ' depth pass takes (\\d+) ms[^\\n]*\\s+Predicted from that: 266 px (\\d+) ms, 518 px (\\d+) ms'));
      if (m) return { ms: +m[1], p266: +m[2], p518: +m[3] };
      await page.waitForTimeout(500);
    }
    return null;
  };
  const s0 = await speed(0);
  console.log('196 px: ' + JSON.stringify(s0));
  const real = {};
  for (const size of [1, 2]) {
    await page.evaluate(() => { document.getElementById('pc-out').textContent = ''; document.getElementById('fsd-status-t').textContent = ''; });
    await page.dispatchEvent('[data-group=depthsize][data-value="' + size + '"]', 'click');
    await page.waitForTimeout(500);
    await loaded(page);
    real[size] = await speed(size);
    console.log(['', '266 px', '518 px'][size] + ': ' + JSON.stringify(real[size]));
  }
  if (s0 && real[1] && real[2]) {
    const e1 = s0.p266 / real[1].ms - 1, e2 = s0.p518 / real[2].ms - 1;
    check(Math.abs(e1) <= 0.3 && Math.abs(e2) <= 0.3, '5 predicted time within 30 % of the measured time (266 px, 518 px)', `266: predicted ${s0.p266} vs ${real[1].ms} ms (${(e1 * 100).toFixed(0)} %), 518: predicted ${s0.p518} vs ${real[2].ms} ms (${(e2 * 100).toFixed(0)} %)`);
  } else check(false, '5 the speed test of every size produced a number', JSON.stringify({ s0, real }));
  await ctx.close();
}
check(errors.length === 0, '6 no page errors', errors.slice(0, 3).join(' | '));
await browser.close();
server.close();
console.log(failed ? failed + ' CHECK(S) FAILED' : 'ALL PASSED');
process.exit(failed ? 1 : 0);
