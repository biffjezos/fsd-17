// Every element of the main screen has its own switch (Settings, Views), the switches are independent, remembered, and the settings of one view are shown per view.
//   node tools/test_ui_toggles.mjs
// Limits decided before the first run:
//  1 switching ONE element off hides exactly that element (class ui-off) and no other element; on again restores it
//  2 the reported bug: Speed off hides the speed number and unit, and the camera button stays visible and is the element under its own centre point
//  3 the choices survive a reload (stored per switch)
//  4 "Settings of one view" shows only the block of the chosen view; settings open on the view that is on screen
//  5 the menu button has a switch; off makes it invisible (ui-ghost) but it is never display:none and can still be tapped
//  6 the old Quiet tab is gone (its settings are under Views, Quiet)
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
// the Map view asks for tiles from the OpenStreetMap host: a test must not, the name is made unresolvable inside the browser
const browser = await chromium.launch({ args: ['--host-resolver-rules=MAP tile.openstreetmap.org ~NOTFOUND'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.route('**://tile.openstreetmap.org/**', (r) => r.abort()); // the proxy resolves host names itself: the resolver rule alone does not keep a test off this host
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
const url = 'http://localhost:' + server.address().port + '/';
let fails = 0;
const check = (name, ok, info) => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (info ? ' (' + info + ')' : '')); if (!ok) fails++; };
const load = async () => {
  await page.goto(url);
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 30000 });
};
await load();
const PAIRS = [['sw-ui-live', 'pc-live'], ['sw-ui-train', 'pc-train'], ['sw-ui-status', 'fsd-status'], ['sw-ui-viewbar', 'viewbar'], ['sw-ui-fs', 'fs-btn'], ['sw-ui-icons', 'sb-icons'], ['sw-ui-build', 'build'], ['sw-ui-legend', 'legend'], ['sw-ui-centre', 'centerbtn']];
const offs = () => page.evaluate((p) => p.filter(([, t]) => document.getElementById(t).classList.contains('ui-off')).map(([, t]) => t), PAIRS);
const flip = (sw, on) => page.evaluate(([sw, on]) => { const e = document.getElementById(sw); e.checked = on; e.dispatchEvent(new Event('change')); }, [sw, on]);
const shown = (id) => page.evaluate((id) => { const e = document.getElementById(id); const b = e.getBoundingClientRect(); return getComputedStyle(e).display !== 'none' && b.width > 0 && b.height > 0; }, id);

check('1 nothing is hidden at the start', (await offs()).length === 0, (await offs()).join(','));
for (const [sw, t] of PAIRS) {
  await flip(sw, false);
  const o = await offs();
  check('1 ' + sw + ' off hides only #' + t, o.length === 1 && o[0] === t, o.join(','));
  await flip(sw, true);
  check('1 ' + sw + ' on restores it', (await offs()).length === 0);
}
// 2 the speed bug
const liveBefore = await shown('pc-live');
await page.evaluate(() => { const e = document.getElementById('sw-speed'); e.checked = false; e.dispatchEvent(new Event('change')); });
const sp = await page.evaluate(() => {
  const l = document.getElementById('pc-live'); const b = l.getBoundingClientRect();
  const top = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
  return { live: getComputedStyle(l).display !== 'none' && b.width > 0, hit: top && (top === l || l.contains(top)), num: getComputedStyle(document.getElementById('speed-read')).display };
});
check('2 speed off: the number and unit are gone', sp.num === 'none', 'display ' + sp.num);
check('2 speed off: the camera button is still there and reachable', liveBefore && sp.live && sp.hit);
// 3 persistence
await flip('sw-ui-status', false);
await flip('sw-ui-viewbar', false);
await page.reload();
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 30000 });
const o3 = await offs();
const sw3 = await page.evaluate(() => ({ speed: document.getElementById('sw-speed').checked, status: document.getElementById('sw-ui-status').checked }));
check('3 the choices survive a reload', o3.sort().join(',') === 'fsd-status,viewbar' && !sw3.speed && !sw3.status, o3.join(',') + ' | speed switch ' + sw3.speed);
check('3 after the reload speed is still off and the button still there', await shown('pc-live') && !(await shown('speed-read')));
// 4 per-view blocks
await page.evaluate(() => document.getElementById('menu-btn').dispatchEvent(new MouseEvent('click', { bubbles: true })));
await page.waitForTimeout(300);
const blocks = () => page.evaluate(() => [...document.querySelectorAll('.vset.on')].map((e) => e.dataset.view).join(','));
await page.evaluate(() => { const e = document.getElementById('sw-dev'); e.checked = true; e.dispatchEvent(new Event('change')); }); // Depth and Segmentation views need development mode
check('4 settings open on the view that is on screen (camera)', (await blocks()) === 'camera', await blocks());
for (const v of ['depth', 'seg', 'map', 'render', 'quiet', 'camera']) {
  await page.evaluate((v) => document.querySelector('[data-group=setview][data-value=' + v + ']').click(), v);
  const b = await blocks();
  const vis = await page.evaluate(() => [...document.querySelectorAll('.vset')].filter((e) => getComputedStyle(e).display !== 'none').map((e) => e.dataset.view).join(','));
  check('4 ' + v + ' shows only its own block', b === v && vis === v, 'on ' + b + ' visible ' + vis);
}
const content = await page.evaluate(() => ({ render: !!document.querySelector('.vset[data-view=render] [data-group=camheight]'), quiet: !!document.querySelector('.vset[data-view=quiet] #q-list'), map: !!document.querySelector('.vset[data-view=map] #sw-ui-centre'), depth: !!document.querySelector('.vset[data-view=depth] #sw-ui-legend') }));
check('4 camera height under Render, playlist under Quiet, centre button under Map, legend under Depth', content.render && content.quiet && content.map && content.depth, JSON.stringify(content));
await page.evaluate(() => document.getElementById('settings-close').click()).catch(() => {});
await page.evaluate(() => document.querySelector('#viewbar button[data-value=render]').dispatchEvent(new MouseEvent('click', { bubbles: true })));
await page.evaluate(() => document.getElementById('menu-btn').dispatchEvent(new MouseEvent('click', { bubbles: true })));
await page.waitForTimeout(300);
check('4 with the Render view on screen the settings open on Render', (await blocks()) === 'render', await blocks());
// 5 menu button
const five = await page.evaluate(async () => {
  const sw = document.getElementById('sw-ui-menu');
  const hadSwitch = !!sw;
  sw.click();
  await new Promise((r) => setTimeout(r, 200));
  const b = document.getElementById('menu-btn');
  const r = { hadSwitch, ghost: b.classList.contains('ui-ghost'), off: b.classList.contains('ui-off'), opacity: getComputedStyle(b).opacity, display: getComputedStyle(b).display };
  sw.click();
  await new Promise((r) => setTimeout(r, 200));
  r.back = !b.classList.contains('ui-ghost');
  return r;
});
check('5 the menu button has a switch; off = invisible but still there, on restores it', five.hadSwitch && five.ghost && !five.off && five.opacity === '0' && five.display !== 'none' && five.back, JSON.stringify(five));
// 6 no Quiet tab
check('6 no Quiet tab, no Quiet pane', await page.evaluate(() => !document.querySelector('.fsd-nav[data-pane=quiet]') && !document.getElementById('pane-quiet')));

await page.evaluate(() => { const e = document.getElementById('sw-dev'); e.checked = false; e.dispatchEvent(new Event('change')); });
// 7 Depth, Segmentation and Map are views of development mode only
const gate = () => page.evaluate(() => ({
  bar: [...document.querySelectorAll('#viewbar [data-group=view]')].filter((b) => !b.classList.contains('d-none')).map((b) => b.dataset.value),
  set: [...document.querySelectorAll('[data-group=setview]')].filter((b) => !b.classList.contains('d-none')).map((b) => b.dataset.value),
  active: document.querySelector('#viewbar button.active')?.dataset.value,
}));
let g = await gate();
check('7 development mode off: selector and Views have only Input, Render and Quiet', g.bar.slice().sort().join() === 'camera,quiet,render' && g.set.slice().sort().join() === 'camera,quiet,render', g.bar.join(',') + ' | ' + g.set.join(','));
const before = (await gate()).active;
await page.evaluate(() => document.querySelector('#viewbar [data-value=depth]').dispatchEvent(new MouseEvent('click', { bubbles: true })));
g = await gate();
check('7 a scripted choice of Depth is refused (the view stays)', g.active === before && g.active !== 'depth', before + ' -> ' + g.active);
await page.evaluate(() => { const e = document.getElementById('sw-dev'); e.checked = true; e.dispatchEvent(new Event('change')); });
g = await gate();
check('7 development mode on: Depth, Segmentation and Map are there', ['depth', 'seg', 'map'].every((v) => g.bar.includes(v) && g.set.includes(v)), g.bar.join(','));
await page.evaluate(() => document.querySelector('#viewbar [data-value=seg]').dispatchEvent(new MouseEvent('click', { bubbles: true })));
check('7 Segmentation can be chosen with development mode on', (await gate()).active === 'seg');
await page.evaluate(() => { const e = document.getElementById('sw-dev'); e.checked = false; e.dispatchEvent(new Event('change')); });
g = await gate();
check('7 development mode switched off while on Segmentation: back on Input, buttons gone', g.active === 'camera' && !g.bar.includes('seg'), g.active + ' ' + g.bar.join(','));
console.log(logs.length ? 'ERRORS:\n' + logs.join('\n') : 'no page errors');
console.log(fails ? fails + ' CHECKS FAILED' : 'all checks passed');
await browser.close(); server.close();
process.exit(fails ? 1 : 0);
