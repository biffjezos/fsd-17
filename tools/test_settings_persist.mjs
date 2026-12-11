// Every setting is saved and comes back after a reload; old storage keys are migrated.
//   node tools/test_settings_persist.mjs
// Limits decided before the first run:
//  1 every choice setting (button group): pick a NON-default value in the page, reload: the button is active, localStorage fsd-<key> holds it
//  2 every switch (data-setting): flip it away from its default, reload: the switch shows it, localStorage holds it
//  3 the two text settings (playlist, field of view) and the picked file (name and bytes) come back
//  4 old keys of earlier builds (fsd-ground-size, fsd-map, fsd-depth-tier, fsd-ui-sw-speed, fsd-playlist, ...) are read once into the new keys
//  5 an invalid stored value falls back to the default and nothing throws
//  1b the view on screen, the view whose settings are open and the source (camera or file) are settings too: the same view is on screen after a reload
//  6 the page keeps no storage key that is not either a setting, a trained model or the reload guard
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
const url = 'http://localhost:' + server.address().port + '/';
let fails = 0;
const check = (name, ok, info) => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (info ? ' (' + info + ')' : '')); if (!ok) fails++; };
const errors = [];
async function open(ctx) {
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(url);
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 30000 });
  return page;
}
const click = (page, sel) => page.dispatchEvent(sel, 'click');
const ls = (page, k) => page.evaluate((k) => localStorage.getItem(k), k);

// Settings a page cannot change while the camera is live, or that reload the page, are still plain choices here (the page is idle).
const CHOICES = {
  scene: 'indoor', depthsize: '0', segsize: '0', livenets: 'both', motion: 'on', mapsize: '1', tile: '12', camheight: '1.6', units: 'mph',
  colseg: 'houses', 'colour-houses': 'camera', 'colour-green': 'camera', 'colour-vehicles': 'camera', 'colour-people': 'camera', 'colour-signs': 'camera', 'colour-ground': 'learned', // Learned only exists for the street and sidewalk, and "Learned by" needs it
  trainsize: 'medium', trainarch: 'diffusion', power: 'saving',
  setview: 'map', source: 'file',
};
const FLAGS = ['speed', 'ui-live', 'ui-train', 'ui-status', 'ui-viewbar', 'ui-fs', 'ui-build', 'ui-legend', 'ui-centre', 'reuse', 'quiet-show', 'train', 'train-cam', 'freeze'];
const FLAG_DEFAULT = { speed: 1, 'ui-live': 1, 'ui-train': 1, 'ui-status': 1, 'ui-viewbar': 1, 'ui-fs': 1, 'ui-build': 1, 'ui-legend': 1, 'ui-centre': 1, reuse: 1 };
const groupOf = (k) => (k.startsWith('colour-') ? 'gview' : k);

{
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  let page = await open(ctx);
  await page.evaluate(() => { const e = document.getElementById('sw-dev'); e.checked = true; e.dispatchEvent(new Event('change')); }); // some tabs only exist in development mode
  // colours are per segment: choose the segment first, then the colour
  for (const [k, v] of Object.entries(CHOICES)) {
    if (k.startsWith('colour-')) await click(page, '[data-group=colseg][data-value=' + k.slice(7) + ']');
    await click(page, '[data-group=' + groupOf(k) + '][data-value="' + v + '"]');
  }
  await click(page, '[data-group=colseg][data-value=houses]'); // the segment shown last
  for (const k of FLAGS) {
    await page.evaluate((k) => { const e = document.querySelector('input[data-setting="' + k + '"]'); e.checked = !e.checked; e.dispatchEvent(new Event('change')); }, k);
  }
  await page.evaluate(() => { document.getElementById('q-list').value = 'PLabcdefghijklmnopqrstuvwxyz012345'; });
  await click(page, '#q-save');
  await page.evaluate(() => localStorage.setItem('fsd-fov-long', '77'));
  await page.setInputFiles('#pc-file', { name: 'my-ride.mp4', mimeType: 'video/mp4', buffer: Buffer.from('not really a video, only bytes') });
  await page.waitForTimeout(1500); // the file is kept in the background
  await click(page, '[data-group=view][data-value=map]');
  CHOICES.view = 'map';
  CHOICES.threads = 'half'; // the thread count reloads the page (when the multi-threaded build exists), so it is chosen last
  const mt = fs.existsSync(path.join(root, 'pkg-mt'));
  await Promise.all([mt ? page.waitForNavigation({ timeout: 30000 }) : Promise.resolve(), click(page, '[data-group=threads][data-value=half]')]);
  await page.waitForTimeout(500);
  await page.close();
  page = await open(ctx);

  // 1 choices
  for (const [k, v] of Object.entries(CHOICES)) {
    const stored = await ls(page, 'fsd-' + k);
    check('1 ' + k + ' stored as ' + v, stored === v, String(stored));
  }
  const active = await page.evaluate(() => Object.fromEntries([...document.querySelectorAll('[data-group].active')].map((b) => [b.dataset.group, b.dataset.value])));
  for (const [k, v] of Object.entries(CHOICES)) {
    if (k.startsWith('colour-')) continue; // the buttons show one segment at a time, below
    check('1 ' + k + ' button active after reload', active[k] === v, active[k]);
  }
  for (const seg of ['houses', 'green', 'vehicles', 'people', 'signs']) {
    await click(page, '[data-group=colseg][data-value=' + seg + ']');
    const a = await page.evaluate(() => document.querySelector('[data-group=gview].active')?.dataset.value);
    check('1 colour of ' + seg + ' shown after reload', a === CHOICES['colour-' + seg], a);
  }
  // 2 switches
  for (const k of FLAGS) {
    const want = FLAG_DEFAULT[k] ? '0' : '1';
    const stored = await ls(page, 'fsd-' + k);
    const shown = await page.evaluate((k) => document.querySelector('input[data-setting="' + k + '"]').checked, k);
    check('2 switch ' + k + ' stored and shown', stored === want && shown === (want === '1'), stored + '/' + shown);
  }
  check('2 switch dev stored and shown', (await ls(page, 'fsd-dev')) === '1' && (await page.evaluate(() => document.querySelector('input[data-setting=dev]').checked)));
  const kept = await page.evaluate(async () => { for (let i = 0; i < 30; i++) { const f = document.getElementById('pc-file').files[0]; if (f) return f.name + ':' + f.size; await new Promise((r) => setTimeout(r, 200)); } return null; });
  check('3 the picked file name and file come back after a reload', kept === 'my-ride.mp4:30', String(kept));
  // 3 text
  check('3 playlist stored', (await ls(page, 'fsd-quiet-list')) === 'PLabcdefghijklmnopqrstuvwxyz012345');
  check('3 playlist field refilled', (await page.evaluate(() => document.getElementById('q-list').value)) === 'PLabcdefghijklmnopqrstuvwxyz012345');
  check('3 field of view stored', (await ls(page, 'fsd-fov-long')) === '77');
  await page.close();
  await ctx.close();
}
{
  // 4 migration + 5 invalid values
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  await ctx.addInitScript(() => {
    if (sessionStorage.getItem('seeded')) return;
    sessionStorage.setItem('seeded', '1');
    localStorage.clear();
    const o = { 'fsd-ground-size': 'small', 'fsd-ground-arch': 'diffusion', 'fsd-ground-view': 'camera', 'fsd-view-green': 'camera', 'fsd-map': '1', 'fsd-depth-tier': '0', 'fsd-seg-tier': '0',
      'fsd-ui-sw-speed': '0', 'fsd-playlist': 'PLoldoldoldoldoldoldoldoldoldold012', 'fsd-cam-height': '1.2', 'fsd-threads': 'banana', 'fsd-units': 'mph' };
    for (const [k, v] of Object.entries(o)) localStorage.setItem(k, v);
  });
  const page = await open(ctx);
  const want = { 'fsd-trainsize': 'small', 'fsd-trainarch': 'diffusion', 'fsd-colour-ground': 'camera', 'fsd-colour-green': 'camera', 'fsd-mapsize': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0',
    'fsd-speed': '0', 'fsd-quiet-list': 'PLoldoldoldoldoldoldoldoldoldold012', 'fsd-camheight': '1.2', 'fsd-units': 'mph' };
  for (const [k, v] of Object.entries(want)) check('4 ' + k + ' migrated', (await ls(page, k)) === v, String(await ls(page, k)));
  const speedOff = await page.evaluate(() => !document.querySelector('input[data-setting=speed]').checked);
  check('4 migrated switch shows off', speedOff);
  const th = await page.evaluate(() => document.querySelector('[data-group=threads].active')?.dataset.value);
  check('5 invalid stored value falls back to the default', th === 'all', th);
  // 6 no stray keys
  const keys = await page.evaluate(() => Object.keys(localStorage));
  const known = (k) => k.startsWith('fsd-ground-') || /^fsd-(compute|threads|scene|depthsize|segsize|livenets|motion|mapsize|tile|camheight|fov-long|units|speed|ui-[a-z]+|colseg|colour-[a-z]+|reuse|quiet-list|quiet-show|dev|train|train-cam|freeze|trainsize|trainarch|trainseg|trainwhere|view|setview|source)$/.test(k);
  const stray = keys.filter((k) => !known(k) && !/^fsd-(ground-view|ground-size|ground-arch|view-[a-z]+|map|cam-height|depth-tier|seg-tier|ui-sw-.+|playlist|ground-reuse|yt-show)$/.test(k));
  check('6 no storage key outside the settings table', stray.length === 0, stray.join(','));
  await ctx.close();
}
check('no page errors', errors.length === 0, errors.join(' | '));
await browser.close();
server.close();
console.log(fails ? fails + ' FAILED' : 'all passed');
process.exit(fails ? 1 : 0);
