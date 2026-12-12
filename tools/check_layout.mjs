// Layout check of the app page in headless Chromium at several screen sizes and states.
//   node tools/check_layout.mjs [outdir]
// Asserts: no document scrollbars, every visible element of the main screen lies inside the viewport,
// the opened view selector grows to the right in landscape and upwards in portrait and overlaps no other control,
// the settings dialog fits (panes may scroll by swipe, but show no scrollbar). Writes a screenshot per case.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const out = process.argv[2] || '.';
fs.mkdirSync(out, { recursive: true });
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
// the Map view asks for tiles from the OpenStreetMap host: a test must not, the name is made unresolvable inside the browser
const browser = await chromium.launch({ args: ['--host-resolver-rules=MAP tile.openstreetmap.org ~NOTFOUND'] });
const sizes = [[390, 844], [360, 680], [820, 360], [820, 280], [1640, 720]];
const MAIN = ['#speed', '#sbar', '#menu-btn', '#fs-btn', '#sb-gps', '#sb-src', '#sb-comp', '#sb-net', '#sb-train', '#viewcol', '#fsd-status', '#legend', '#map-attr', '#centerbtn', '#viewbar', '#build'];
let fails = 0;
const fail = (m) => { fails++; console.log('  FAIL', m); };

async function boxes(page) {
  return page.evaluate((sels) => {
    const r = {};
    for (const s of sels) {
      const e = document.querySelector(s);
      if (!e) continue;
      const cs = getComputedStyle(e);
      const b = e.getBoundingClientRect();
      if (cs.display === 'none' || cs.visibility === 'hidden' || b.width === 0) continue;
      r[s] = { x: b.x, y: b.y, w: b.width, h: b.height, r: b.right, b: b.bottom, sw: e.scrollWidth, cw: e.clientWidth };
    }
    return { r, vw: innerWidth, vh: innerHeight, dw: document.documentElement.scrollWidth, dh: document.documentElement.scrollHeight, bw: document.body.scrollWidth, bh: document.body.scrollHeight };
  }, MAIN);
}
function inside(label, d) {
  if (d.dw > d.vw || d.dh > d.vh || d.bw > d.vw || d.bh > d.vh) fail(label + ': document scrolls ' + d.dw + 'x' + d.dh + ' > ' + d.vw + 'x' + d.vh);
  for (const [s, b] of Object.entries(d.r)) {
    if (b.x < -0.5 || b.y < -0.5 || b.r > d.vw + 0.5 || b.b > d.vh + 0.5) fail(label + ': ' + s + ' outside screen ' + JSON.stringify([b.x, b.y, b.r, b.b].map(Math.round)) + ' of ' + d.vw + 'x' + d.vh);
    if (s === '#fsd-status' && b.h > 70) fail(label + ': status taller than two lines ' + Math.round(b.h));
  }
}
const overlap = (a, b) => a.x < b.r - 1 && b.x < a.r - 1 && a.y < b.b - 1 && b.y < a.b - 1;

for (const [W, H] of sizes) {
  const land = W > H;
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2, hasTouch: true });
  await ctx.route('**://tile.openstreetmap.org/**', (r) => r.abort()); // the proxy resolves host names itself: the resolver rule alone does not keep a test off this host
  await ctx.addInitScript(() => localStorage.setItem('fsd-dev', '1')); // the full selector of six views is a development-mode layout
  const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
  const logs = [];
  page.on('pageerror', (e) => logs.push(e.message));
  await page.goto('http://localhost:' + server.address().port + '/');
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {}); // the page reloads once when the service worker takes over
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
  // the networks load at start-up and block the page for a while (one thread): measure the layout after that
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  const tag = W + 'x' + H;
  const noGlyph = await page.evaluate(() => [...document.querySelectorAll('#sbar .sb, #sbar button i')].filter((e) => { const c = getComputedStyle(e, '::before').content; return !c || c === 'none' || c === 'normal' || c === '""'; }).map((e) => e.id || e.className));
  if (noGlyph.length) fail(tag + ': status bar icons without a glyph in icons.css: ' + noGlyph.join(', '));
  console.log('== ' + tag);
  const shot = (n) => page.screenshot({ path: path.join(out, 'layout-' + tag + '-' + n + '.png') });

  // 1. home, with a very long status message and the depth legend
  await page.evaluate(() => {
    document.getElementById('fsd-status-t').textContent = 'Loading the depth network (57 MB the first time, then it is kept in the browser cache) and building it…';
    document.getElementById('legend').classList.remove('d-none');
    document.getElementById('legend').style.display = 'block';
  });
  let d = await boxes(page); inside('home', d); await shot('home');

  // 2. view selector held open
  const vb = await page.evaluate(() => { const b = document.querySelector('#viewbar button.active').getBoundingClientRect(); return { x: b.x + b.width / 2, y: b.y + b.height / 2 }; });
  await page.mouse.move(vb.x, vb.y); await page.mouse.down(); await page.waitForTimeout(600);
  const opened = await page.evaluate(() => document.getElementById('viewbar').classList.contains('open'));
  if (!opened) fail('selector did not open on long press');
  d = await boxes(page); inside('bar-open', d); await shot('bar-open');
  const vbar = d.r['#viewbar'];
  if (vbar) {
    if (land && !(vbar.w > vbar.h)) fail('landscape: opened selector is not a row ' + vbar.w + 'x' + vbar.h);
    if (!land && !(vbar.h > vbar.w)) fail('portrait: opened selector is not a column ' + vbar.w + 'x' + vbar.h);
    const btn = await page.evaluate(() => [...document.querySelectorAll('#viewbar button')].filter((b) => getComputedStyle(b).display !== 'none').map((b) => { const r = b.getBoundingClientRect(); return { x: r.x, y: r.y }; }));
    if (btn.length !== 6) fail('opened selector shows ' + btn.length + ' items, expected 6');
    else if (land) { if (!(btn[4].x > btn[0].x + 20)) fail('landscape: items do not grow to the right'); }
    else if (!(btn[4].y < btn[0].y - 20) && !(btn[0].y < btn[4].y)) fail('portrait: items not stacked');
    // portrait: the bar must grow upwards, i.e. its bottom edge stays where the collapsed bar's bottom was
    if (!land) {
      const closedBottom = vb.y; // centre of the collapsed button
      if (!(vbar.b >= closedBottom && vbar.y < closedBottom - 20)) fail('portrait: selector does not expand upwards ' + JSON.stringify(vbar) + ' from y ' + Math.round(closedBottom));
    } else if (!(vbar.r > vb.x + 20)) fail('landscape: selector does not expand to the right');
  }
  for (const o of ['#speed', '#legend', '#menu-btn']) if (d.r[o] && vbar && overlap(d.r[o], vbar)) fail('bar-open: selector overlaps ' + o);
  await page.mouse.up(); await page.waitForTimeout(100);
  // pick Map by tapping its item (bar is open), then check the centre button
  await page.evaluate(() => document.querySelector('#viewbar button[data-value=map]').dispatchEvent(new MouseEvent('click', { bubbles: true })));
  await page.waitForTimeout(300);
  const mapOn = await page.evaluate(() => document.getElementById('stage').classList.contains('map-on'));
  if (!mapOn) fail('map view did not turn on');
  d = await boxes(page); inside('map', d); await shot('map');
  const cdis = await page.evaluate(() => document.getElementById('centerbtn').disabled);
  if (cdis) fail('centre button disabled in map view');
  if (d.r['#centerbtn'] && d.r['#viewbar'] && overlap(d.r['#centerbtn'], d.r['#viewbar'])) fail('centre button overlaps the selector');
  if (d.r['#map-attr'] && d.r['#viewbar'] && overlap(d.r['#map-attr'], d.r['#viewbar'])) fail('attribution overlaps the selector');
  if (d.r['#map-attr'] && d.r['#fsd-status'] && overlap(d.r['#map-attr'], d.r['#fsd-status'])) fail('attribution overlaps the status');
  await page.evaluate(() => document.querySelector('#viewbar button[data-value=camera]').dispatchEvent(new MouseEvent('click', { bubbles: true })));
  await page.waitForTimeout(200);
  const cdis2 = await page.evaluate(() => document.getElementById('centerbtn').disabled);
  if (!cdis2) fail('centre button enabled outside map view');

  // 3. settings dialog, every pane
  await page.evaluate(() => document.getElementById('menu-btn').dispatchEvent(new MouseEvent('click', { bubbles: true })));
  await page.waitForTimeout(300);
  for (const pane0 of ['view', 'dev', 'dev-on', 'about']) {
    // 'dev-on': the Development pane again, with development mode switched on (all training controls and diagnostics shown)
    // 'train': the Training tab, which exists only while development mode is on (switched on by 'dev-on' just before)
    const pane = pane0 === 'dev-on' ? 'dev' : pane0;
    if (pane0 === 'dev-on') await page.evaluate(() => document.getElementById('sw-dev').click());
    await page.evaluate((p) => document.querySelector('.fsd-nav[data-pane=' + p + ']').dispatchEvent(new MouseEvent('click', { bubbles: true })), pane);
    await page.waitForTimeout(120);
    const r = await page.evaluate(() => {
      const m = document.querySelector('#settings .modal-content').getBoundingClientRect();
      const p = document.querySelector('#settings .panes');
      const bad = [];
      for (const e of document.querySelectorAll('#settings .pane.active *')) {
        const b = e.getBoundingClientRect(); if (b.width === 0) continue;
        const c = e.closest('.panes').getBoundingClientRect();
        if (b.right > c.right + 1 || b.left < c.left - 1) bad.push((e.id || e.className || e.tagName).toString().slice(0, 30) + ' ' + Math.round(b.left) + '-' + Math.round(b.right) + ' in ' + Math.round(c.left) + '-' + Math.round(c.right));
      }
      return { mr: m.right, mb: m.bottom, ml: m.left, mt: m.top, vw: innerWidth, vh: innerHeight, dw: document.documentElement.scrollWidth, dh: document.documentElement.scrollHeight, px: p.scrollWidth > p.clientWidth + 1, bad: bad.slice(0, 4), sbw: p.offsetWidth - p.clientWidth };
    });
    if (r.mr > r.vw + 1 || r.mb > r.vh + 1 || r.ml < -1 || r.mt < -1) fail('settings/' + pane + ': dialog outside screen');
    if (r.dw > r.vw || r.dh > r.vh) fail('settings/' + pane + ': document scrolls');
    if (r.px) fail('settings/' + pane + ': pane scrolls sideways');
    if (r.bad.length) fail('settings/' + pane + ': elements outside the pane: ' + r.bad.join('; '));
    if (r.sbw > 0) fail('settings/' + pane + ': visible scrollbar ' + r.sbw + ' px');
    await shot('settings-' + pane0);
  }
  if (logs.length) fail('page errors: ' + logs.join(' | '));
  await ctx.close();
}
await browser.close(); server.close();
console.log(fails ? fails + ' FAILURES' : 'ALL LAYOUT CHECKS PASSED');
process.exit(fails ? 1 : 0);
