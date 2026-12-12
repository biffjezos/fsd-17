// Full-screen toggle, Render view (empty grid) and Quiet view (clock, date, YouTube playlist player) in headless Chromium.
// YouTube cannot be reached from the sandbox: the embed host is answered by a stub page that speaks the real embed protocol
// (it listens for {"event":"listening"} and {"event":"command","func":...} messages and answers with infoDelivery messages).
//   node tools/test_quiet.mjs [outdir]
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

const STUB = `<!doctype html><meta charset=utf-8><body style="margin:0;background:#222;color:#fff">stub player<script>
let state = -1, n = 1;
const titles = ['', 'Track One', 'Track Two', 'Track Three'];
const send = () => parent.postMessage(JSON.stringify({ event: 'infoDelivery', info: { playerState: state, videoData: { title: state === 5 ? '' : titles[n] } } }), '*');
const log = (c) => parent.postMessage(JSON.stringify({ event: 'test-log', cmd: c, url: location.href }), '*');
addEventListener('message', (e) => {
  let m; try { m = JSON.parse(e.data); } catch { return; }
  if (m.event === 'listening') { log('listening'); state = 1; send(); return; }
  if (m.event !== 'command') return;
  log(m.func + (m.args && m.args.length ? ':' + JSON.stringify(m.args) : ''));
  if (m.func === 'playVideo') state = 1;
  if (m.func === 'pauseVideo') state = 2;
  if (m.func === 'stopVideo') state = 5;
  if (m.func === 'nextVideo') { n = n % 3 + 1; state = 1; }
  if (m.func === 'previousVideo') { n = (n + 1) % 3 + 1; state = 1; }
  send();
});
<\/script>`;

// the Map view asks for tiles from the OpenStreetMap host: a test must not, the name is made unresolvable inside the browser
const browser = await chromium.launch({ args: ['--host-resolver-rules=MAP tile.openstreetmap.org ~NOTFOUND'] });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };

for (const [W, H] of [[390, 844], [820, 360]]) {
  console.log('== ' + W + 'x' + H);
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1, hasTouch: true, serviceWorkers: 'block' });
  await ctx.route('**://tile.openstreetmap.org/**', (r) => r.abort()); // the proxy resolves host names itself: the resolver rule alone does not keep a test off this host
  const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
  const errs = [];
  page.on('pageerror', (e) => errs.push(e.message));
  await page.route('https://www.youtube-nocookie.com/**', (route) => route.fulfill({ status: 200, contentType: 'text/html', body: STUB }));
  await page.addInitScript(() => { window.__log = []; addEventListener('message', (e) => { if (typeof e.data === 'string' && e.data.includes('test-log')) window.__log.push(JSON.parse(e.data)); }); });
  await page.goto('http://localhost:' + server.address().port + '/');
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
  // the loading screen covers the page until the app is ready (the first visit reloads once)
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  const click = (sel) => page.dispatchEvent(sel, 'click');
  const cls = (id, c) => page.evaluate(([i, k]) => document.getElementById(i).classList.contains(k), [id, c]);
  const text = (id) => page.evaluate((i) => document.getElementById(i).textContent, id);
  const cmds = () => page.evaluate(() => window.__log.map((l) => l.cmd));

  // ---- full screen ----
  const fsShown = await page.evaluate(() => !document.getElementById('fs-btn').classList.contains('d-none'));
  const fsEnabled = await page.evaluate(() => document.fullscreenEnabled);
  check(fsShown === fsEnabled, 'full-screen button shown exactly when the browser supports it (supported: ' + fsEnabled + ')');
  if (fsEnabled) {
    await page.click('#fs-btn');
    await page.waitForFunction(() => !!document.fullscreenElement, null, { timeout: 5000 }).catch(() => {});
    const on = await page.evaluate(() => !!document.fullscreenElement);
    check(on, 'tap enters full screen');
    await page.waitForFunction(() => document.getElementById('fs-btn').innerHTML.includes('bi-fullscreen-exit'), null, { timeout: 3000 }).catch(() => {});
    check(await page.evaluate(() => document.getElementById('fs-btn').innerHTML.includes('bi-fullscreen-exit')), 'the icon shows "leave full screen"');
    await page.click('#fs-btn');
    await page.waitForFunction(() => !document.fullscreenElement, null, { timeout: 5000 }).catch(() => {});
    check(!(await page.evaluate(() => !!document.fullscreenElement)), 'second tap leaves full screen');
    await page.waitForFunction(() => document.getElementById('fs-btn').innerHTML.includes('bi-fullscreen"'), null, { timeout: 3000 }).catch(() => {});
    check(await page.evaluate(() => document.getElementById('fs-btn').innerHTML.includes('bi-fullscreen"')), 'the icon is back to "full screen"');
  }

  // ---- the selector cycle reaches Render and Quiet ----
  const seq = [];
  for (let i = 0; i < 6; i++) {
    seq.push(await page.evaluate(() => document.querySelector('#viewbar button.active').dataset.value));
    await page.click('#viewbar button.active');
  }
  console.log('tap order: ' + seq.join(' -> '));
  check(seq.join() === 'camera,render,quiet,camera,render,quiet', 'a tap cycles Input, Render, Quiet (Depth, Segmentation and Map only in development mode)');

  // ---- render view: the empty grid ----
  await click('[data-group=view][data-value=render]');
  await page.waitForTimeout(300);
  check(await cls('stage', 'render-on'), 'render view on');
  const px = await page.evaluate(() => {
    const c = document.getElementById('fsd-render'), g = c.getContext('2d'), d = g.getImageData(0, 0, c.width, c.height).data;
    let bright = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 150) bright++;
    return { w: c.width, h: c.height, bright };
  });
  console.log('render canvas ' + px.w + 'x' + px.h + ', ' + px.bright + ' grid pixels');
  check(px.w >= W * 0.9 && px.bright > 500, 'the grid is drawn at screen size');
  await page.screenshot({ path: path.join(out, 'quiet-test-' + W + 'x' + H + '-render.png') });

  // ---- quiet view ----
  await click('[data-group=view][data-value=quiet]');
  await page.waitForTimeout(300);
  check(await cls('stage', 'quiet-on'), 'quiet view on');
  check(!(await cls('stage', 'render-on')), 'render view off');
  const t = await text('q-time'), d = await text('q-date');
  console.log('time "' + t + '" date "' + d + '"');
  check(/\d{1,2}[:.]\d{2}/.test(t), 'the clock shows a time');
  check(d.trim().length > 6, 'the date is shown');
  await page.screenshot({ path: path.join(out, 'quiet-test-' + W + 'x' + H + '-quiet.png') });

  // play without a playlist: asks for one and opens the Quiet settings
  await page.click('#q-play');
  await page.waitForTimeout(300);
  check((await text('fsd-status-t')).includes('playlist'), 'play without a playlist says so: "' + (await text('fsd-status-t')) + '"');
  check(await page.evaluate(() => document.getElementById('pane-view').classList.contains('active') && document.querySelector('.vset[data-view=quiet]').classList.contains('on')), 'and opens the Quiet settings (Views, Quiet)');
  await page.fill('#q-list', 'nonsense');
  await page.click('#q-save');
  check((await text('fsd-status-t')).includes('not a playlist'), 'a wrong entry is refused');
  await page.fill('#q-list', 'https://www.youtube.com/playlist?list=PLabcdefghijklmnopqrstuvwxyz012345&si=zzz');
  await page.click('#q-save');
  check(await page.evaluate(() => localStorage.getItem('fsd-quiet-list')) === 'PLabcdefghijklmnopqrstuvwxyz012345', 'a pasted link is reduced to the playlist id');
  await page.screenshot({ path: path.join(out, 'quiet-test-' + W + 'x' + H + '-settings.png') });
  await page.click('#settings-close');

  // player
  await page.click('#q-play');
  await page.waitForFunction(() => document.querySelector('#yt-box iframe'), null, { timeout: 5000 });
  const src = await page.evaluate(() => document.querySelector('#yt-box iframe').src);
  console.log('iframe ' + src);
  check(src.startsWith('https://www.youtube-nocookie.com/embed/videoseries?list=PLabcdefghijklmnopqrstuvwxyz012345') && src.includes('enablejsapi=1') && src.includes('autoplay=1'), 'the embed URL carries the playlist, enablejsapi and autoplay');
  await page.waitForFunction(() => document.getElementById('q-title').textContent === 'Track One', null, { timeout: 5000 });
  check(true, 'the title arrives from the player: "Track One"');
  check(await page.evaluate(() => document.getElementById('q-play').innerHTML.includes('bi-pause-fill')), 'the play button shows pause while playing');
  await page.click('#q-play');
  await page.waitForFunction(() => document.getElementById('q-play').innerHTML.includes('bi-play-fill'), null, { timeout: 5000 });
  check((await cmds()).includes('pauseVideo'), 'tap while playing sends pauseVideo');
  await page.click('#q-play');
  await page.waitForFunction(() => document.getElementById('q-play').innerHTML.includes('bi-pause-fill'), null, { timeout: 5000 });
  check((await cmds()).includes('playVideo'), 'tap while paused sends playVideo');
  await page.click('#q-next');
  await page.waitForFunction(() => document.getElementById('q-title').textContent === 'Track Two', null, { timeout: 5000 });
  check((await cmds()).includes('nextVideo'), 'next sends nextVideo and the title changes to "Track Two"');
  await page.click('#q-prev');
  await page.waitForFunction(() => document.getElementById('q-title').textContent === 'Track One', null, { timeout: 5000 });
  check((await cmds()).includes('previousVideo'), 'previous sends previousVideo and the title goes back');
  await page.click('#q-stop');
  await page.waitForFunction(() => document.getElementById('q-title').textContent === '', null, { timeout: 5000 });
  await page.waitForFunction(() => window.__log.some((l) => l.cmd === 'stopVideo'), null, { timeout: 3000 }).catch(() => {});
  check((await cmds()).includes('stopVideo'), 'stop sends stopVideo and clears the title');
  check(await page.evaluate(() => document.getElementById('q-play').innerHTML.includes('bi-play-fill')), 'the play button shows play after stop');
  // shuffle (the button on the right): tells the player, shows its state, tells it again when switched off
  await click('#q-shuffle');
  await page.waitForFunction(() => window.__log.some((l) => l.cmd === 'setShuffle:[true]'), null, { timeout: 3000 }).catch(() => {});
  check((await cmds()).includes('setShuffle:[true]') && (await cls('q-shuffle', 'on')) && (await page.evaluate(() => document.getElementById('q-shuffle').getAttribute('aria-pressed'))) === 'true', 'shuffle on: setShuffle [true] sent, the button shows it');
  await click('#q-shuffle');
  await page.waitForFunction(() => window.__log.some((l) => l.cmd === 'setShuffle:[false]'), null, { timeout: 3000 }).catch(() => {});
  check((await cmds()).includes('setShuffle:[false]') && !(await cls('q-shuffle', 'on')), 'shuffle off: setShuffle [false] sent, the button shows it');
  // the music goes on when another view is chosen
  await click('[data-group=view][data-value=render]');
  check(await page.evaluate(() => !!document.querySelector('#yt-box iframe')), 'the player survives a change of view');

  // the player window: out of sight by default, at least 200 x 200 and on screen when shown
  const hidden = await page.evaluate(() => { const b = document.getElementById('yt-box').getBoundingClientRect(); return b.right <= 0; });
  check(hidden, 'the YouTube player is out of sight by default');
  await page.click('#settings-close').catch(() => {});
  await page.evaluate(() => { document.getElementById('menu-btn').click(); });
  await page.waitForTimeout(200);
  await page.evaluate(() => { document.querySelector('[data-pane=view]').click(); document.querySelector('[data-group=setview][data-value=quiet]').click(); });
  await page.evaluate(() => { const s = document.getElementById('q-show'); s.checked = true; s.dispatchEvent(new Event('change')); });
  const box = await page.evaluate(() => { const b = document.getElementById('yt-box').getBoundingClientRect(); return { x: b.x, y: b.y, r: b.right, b: b.bottom, w: b.width, h: b.height }; });
  console.log('shown player box ' + JSON.stringify(box));
  check(box.w >= 200 && box.h >= 200 && box.x >= 0 && box.y >= 0 && box.r <= W && box.b <= H, 'with the setting on the player is at least 200 x 200 and inside the screen');
  check(await page.evaluate(() => localStorage.getItem('fsd-quiet-show')) === '1', 'the setting is stored');
  await page.evaluate(() => document.getElementById('settings-close').click());

  // layout of the quiet view
  await click('[data-group=view][data-value=quiet]');
  await page.evaluate(() => { const s = document.getElementById('q-show'); s.checked = false; s.dispatchEvent(new Event('change')); });
  await page.waitForTimeout(300);
  const lay = await page.evaluate(() => {
    const r = {};
    for (const s of ['#q-time', '#q-date', '#q-player', '#q-title', '#speed', '#menu-btn', '#fs-btn', '#viewcol']) {
      const e = document.querySelector(s); if (!e) continue;
      const b = e.getBoundingClientRect(); if (b.width === 0) continue; r[s] = [b.x, b.y, b.right, b.bottom].map(Math.round);
    }
    return { r, dw: document.documentElement.scrollWidth, dh: document.documentElement.scrollHeight, vw: innerWidth, vh: innerHeight };
  });
  console.log(JSON.stringify(lay.r));
  check(lay.dw <= lay.vw && lay.dh <= lay.vh, 'the quiet view does not scroll the page');
  const outside = Object.entries(lay.r).filter(([, b]) => b[0] < -1 || b[1] < -1 || b[2] > lay.vw + 1 || b[3] > lay.vh + 1);
  check(outside.length === 0, 'everything lies inside the screen' + (outside.length ? ' (outside: ' + outside.map((o) => o[0]).join(', ') + ')' : ''));
  const ov = (a, b) => a[0] < b[2] - 1 && b[0] < a[2] - 1 && a[1] < b[3] - 1 && b[1] < a[3] - 1;
  for (const a of ['#q-time', '#q-date', '#q-player', '#q-title']) for (const b of ['#speed', '#menu-btn', '#fs-btn', '#viewcol']) if (lay.r[a] && lay.r[b] && ov(lay.r[a], lay.r[b])) check(false, a + ' overlaps ' + b);
  check(errs.length === 0, 'no page errors' + (errs.length ? ': ' + errs.join(' | ') : ''));
  await page.screenshot({ path: path.join(out, 'quiet-test-' + W + 'x' + H + '-quiet-final.png') });
  await ctx.close();
}
await browser.close(); server.close();
console.log(fails ? fails + ' FAILED' : 'all passed');
process.exit(fails ? 1 : 0);
