// Which parts of the main screen each view shows: the table `PARTS` in crates/perception/src/lib.rs is the only place that says so; the page
// writes it to every part as `data-views="depth,map"`. This test reads that table from the page and checks the screen against it.
//   node tools/test_view_parts.mjs
// Limits set before the first run (Biff: "the centre icon reappeared on all views, it has no function"):
//  1. at least 16 parts carry `data-views`; the centre button's is exactly "map", the legend's "depth", the map attribution's "map";
//  2. in each of the six views every part whose `data-views` does not name the view is not displayed (computed display none, no box), and
//     every part that names it does not have the class `view-off`;
//  3. the centre button is displayed and enabled in the map view and in no other; the legend in the depth view and in no other;
//  4. the user's own switch is separate: with the centre button switched off in Settings it is hidden in the map view too, and shown again
//     when switched on;
//  5. no page errors.
// Service workers are blocked and the map and video hosts are refused by the test itself: it never asks for them.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block' });
await ctx.route('**://tile.openstreetmap.org/**', (r) => r.abort()); // the proxy resolves host names itself: the resolver rule alone does not keep a test off this host
await ctx.addInitScript(() => { localStorage.setItem('fsd-dev', '1'); });
const page = await ctx.newPage();
await page.route(/tile\.openstreetmap\.org|youtube/, (r) => r.abort());
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });

const parts = await page.evaluate(() => [...document.querySelectorAll('[data-views]')].map((e) => ({ id: e.id, views: e.dataset.views })));
console.log(parts.map((p) => `${p.id}:${p.views === 'camera,seg,depth,map,render,quiet' ? 'all' : p.views}`).join('  '));
const of = (id) => parts.find((p) => p.id === id)?.views;
check(parts.length >= 16, `1. ${parts.length} parts carry data-views`);
check(of('centerbtn') === 'map' && of('legend') === 'depth' && of('map-attr') === 'map', `1b. centre button "${of('centerbtn')}", legend "${of('legend')}", map attribution "${of('map-attr')}"`);

const probe = () => page.evaluate(() => {
  const out = {};
  for (const e of document.querySelectorAll('[data-views]')) {
    const r = e.getBoundingClientRect();
    out[e.id] = { off: e.classList.contains('view-off'), display: getComputedStyle(e).display, box: r.width > 0 && r.height > 0, disabled: !!e.disabled };
  }
  return out;
});
const views = ['camera', 'seg', 'depth', 'map', 'render', 'quiet'];
for (const v of views) {
  await page.dispatchEvent(`[data-group=view][data-value="${v}"]`, 'click');
  await page.waitForTimeout(400);
  const now = await probe();
  const bad = [];
  for (const p of parts) {
    const needed = p.views.split(',').includes(v);
    const s = now[p.id];
    if (needed && s.off) bad.push(`${p.id} needed but view-off`);
    if (!needed && (s.display !== 'none' || s.box || !s.off)) bad.push(`${p.id} not needed but shown (display ${s.display}, box ${s.box})`);
  }
  check(bad.length === 0, `2. ${v}: every part follows the table ${bad.join('; ')}`);
  const c = now.centerbtn, l = now.legend;
  check(v === 'map' ? c.box && !c.disabled && c.display !== 'none' : c.display === 'none' && !c.box, `3. ${v}: centre button ${v === 'map' ? 'shown and enabled' : 'not shown'}`);
  check(v === 'depth' ? l.box && l.display !== 'none' : l.display === 'none' && !l.box, `3b. ${v}: legend ${v === 'depth' ? 'shown' : 'not shown'}`);
}

// 4: the user's switch is separate
await page.dispatchEvent('[data-group=view][data-value="map"]', 'click');
await page.evaluate(() => { const i = document.getElementById('sw-ui-centre'); i.checked = false; i.dispatchEvent(new Event('change')); });
let s = await probe();
check(s.centerbtn.display === 'none' && !s.centerbtn.off, '4. map view, centre button switched off in Settings: hidden by the switch (ui-off), not by the view');
await page.evaluate(() => { const i = document.getElementById('sw-ui-centre'); i.checked = true; i.dispatchEvent(new Event('change')); });
s = await probe();
check(s.centerbtn.box && s.centerbtn.display !== 'none', '4b. switched on again: shown');
check(errs.length === 0, `5. no page errors (${errs.length}) ${errs.slice(0, 2).join(' | ')}`);
console.log(fails ? `${fails} CHECK(S) FAILED` : 'ALL PASSED');
await browser.close(); server.close();
process.exit(fails ? 1 : 0);
