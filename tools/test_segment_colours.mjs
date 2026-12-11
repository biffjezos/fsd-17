// Per-segment colour modes of the Render view: each segment (ground, houses, signs, green, vehicles, people) has its own Classes / Camera / Learned.
//   DEV=1 node tools/test_segment_colours.mjs <video> [seconds] [out-dir]
// (based on test_render.mjs) The Render view on a video FILE in headless Chromium: Live with the Render view, depth + segmentation + the Motion tracker feed the memory.
//   node tools/test_render.mjs <video.webm|mp4> [seconds] [out-dir]
// Prints the status line and how much of the render canvas is not background every 5 s, saves a screenshot at the end.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, secs = '40', outDir = '.'] = process.argv.slice(2);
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
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { Object.defineProperty(window, 'DeviceOrientationEvent', { value: window.DeviceOrientationEvent }); });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); if (!localStorage.getItem('fsd-compute')) localStorage.setItem('fsd-compute', 'cpu'); });
const page = await ctx.newPage();
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
if (process.env.SCENE) await page.addInitScript((v) => localStorage.setItem('fsd-scene', v), process.env.SCENE);
if (process.env.DEV) await page.addInitScript(() => localStorage.setItem('fsd-dev', '1'));
if (process.env.MAP) await page.addInitScript((v) => localStorage.setItem('fsd-mapsize', v), process.env.MAP);
if (process.env.FOV) await page.addInitScript((v) => localStorage.setItem('fsd-fov-long', v), process.env.FOV);
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => document.getElementById('pc-out').textContent.startsWith('WebGPU in this browser'), null, { timeout: 30000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
// the networks load at start (never from a click): wait for them
await page.waitForFunction(() => /Networks loaded|failed|cannot start/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 300000 });
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
if (process.env.GRAV) {
  // a phone held upright in portrait: beta 90, gamma 0 (up = camera y)
  await page.evaluate(() => { const fire = () => { const e = new Event('deviceorientationabsolute'); Object.assign(e, { alpha: 0, beta: 90, gamma: 0, absolute: true }); window.dispatchEvent(e); }; setInterval(fire, 50); });
}
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
const t0 = Date.now();
while ((Date.now() - t0) / 1000 < Number(secs)) {
  await page.waitForTimeout(5000);
  const r = await page.evaluate(() => {
    const cv = document.getElementById('fsd-render');
    const g = cv.getContext('2d');
    const d = g.getImageData(0, 0, cv.width, cv.height).data;
    let lit = 0, tot = 0;
    for (let i = 0; i < d.length; i += 64) { tot++; if (d[i] > 40 || d[i + 1] > 40 || d[i + 2] > 40) lit++; }
    return { status: document.getElementById('fsd-status-t')?.textContent + ' || ' + document.getElementById('pc-out').textContent.replace(/\n/g, ' / '), lit: Math.round(100 * lit / tot), size: cv.width + 'x' + cv.height };
  });
  console.log(Math.round((Date.now() - t0) / 1000) + ' s | status: ' + r.status + ' | non-dark pixels ' + r.lit + ' % of ' + r.size);
}


// checks decided before the run:
//  1 the buttons follow the selected segment (each segment keeps its own mode)
//  2 setting ONE segment to camera colours changes the picture; setting it back restores the exact picture
//  3 a segment with no class in the picture changes nothing (people may be absent)
//  4 changing houses leaves the ground cells alone: the pixels that change under "houses" and under "ground" are (nearly) disjoint
//  5 the settings survive a reload (stored per segment)
const snap = () => page.evaluate(() => {
  const cv = document.getElementById('fsd-render');
  return Array.from(cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data);
});
const diff = (a, b, t = 30) => { const s = new Set(); for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) > t || Math.abs(a[i + 1] - b[i + 1]) > t || Math.abs(a[i + 2] - b[i + 2]) > t) s.add(i / 4); return s; }; // pixels that changed by more than t per channel
const active = (g) => page.evaluate((g) => [...document.querySelectorAll('[data-group=' + g + '].active')].map((e) => e.dataset.value).join(','), g);
const settle = () => page.waitForTimeout(1500);
let fails = 0;
const check = (name, ok, info) => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (info ? ' (' + info + ')' : '')); if (!ok) fails++; };
const mode = async (seg, m) => { await tap('[data-group=colseg][data-value=' + seg + ']'); await tap('[data-group=gview][data-value=' + m + ']'); await settle(); };
await tap('[data-group=gview][data-value=classes]'); // ground: classes
await settle();
await tap('[data-group=gview][data-value=classes]'); // a forced redraw first: the redraw after the clip differs a little from the timed one
await settle();
const base = await snap();
await settle();
await tap('[data-group=gview][data-value=classes]'); // same mode again: only the time-based fading of the memory can change the picture
await settle();
const base2 = await snap();
const noiseSet = diff(base, base2);
const noise = noiseSet.size;
console.log('picture change from a redraw with the same setting (time fading): ' + noise + ' pixels');
await tap('[data-group=gview][data-value=classes]'); await settle();
const changed = {};
const snaps = {};
for (const seg of ['houses', 'green', 'ground', 'vehicles', 'signs', 'people']) {
  await mode(seg, 'classes'); // fresh reference with the same elapsed time as the noise measurement
  const pre = await snap();
  await mode(seg, 'camera');
  snaps[seg] = await snap();
  changed[seg] = new Set([...diff(pre, snaps[seg])].filter((p) => !noiseSet.has(p)));
  await page.screenshot({ path: path.join(outDir, 'seg_' + seg + '.png') });
  await mode(seg, 'classes');
  const back = await snap();
  check('1 ' + seg + ' camera then classes restores the picture', diff(pre, back).size <= noise * 2 + 100, diff(pre, back).size + ' pixels differ, no-change drift ' + noise);
}
console.log('pixels changed by camera colours per segment: ' + JSON.stringify(Object.fromEntries(Object.entries(changed).map(([k, v]) => [k, v.size]))));
check('2 houses camera changes the picture', changed.houses.size > 200, changed.houses.size + ' pixels');
check('2 ground camera changes the picture', changed.ground.size > 200, changed.ground.size + ' pixels');
let overlap = 0;
for (const p of changed.houses) if (changed.ground.has(p)) overlap++;
const small = Math.min(changed.houses.size, changed.ground.size) || 1;
check('4 houses and ground change different pixels', overlap / small < 0.2, overlap + ' shared of ' + small);
// 1: the buttons follow the selection
await mode('green', 'camera');
await tap('[data-group=colseg][data-value=houses]');
const a1 = await active('gview');
await tap('[data-group=colseg][data-value=green]');
const a2 = await active('gview');
check('1 houses shows classes, green shows camera', a1 === 'classes' && a2 === 'camera', 'houses ' + a1 + ', green ' + a2);
// 5: stored per segment
const keys = await page.evaluate(() => ({ green: localStorage.getItem('fsd-colour-green'), houses: localStorage.getItem('fsd-colour-houses'), ground: localStorage.getItem('fsd-colour-ground') }));
check('5 stored per segment', keys.green === 'camera' && keys.houses === 'classes' && keys.ground === 'classes', JSON.stringify(keys));
// 6: where the controls live: colours, map size and camera height in Views; input, networks, compute, training and diagnostics in Development
const where = await page.evaluate(() => {
  const inP = (sel, pane) => !!document.querySelector('#pane-' + pane + ' ' + sel);
  const sect = [...document.querySelectorAll('#pane-dev h2.sect')].map((e) => e.textContent);
  // the section a control sits in: the last h2.sect before it
  const sectionOf = (sel) => { const e = document.querySelector('#pane-dev ' + sel); if (!e) return null; let h = null; for (const x of document.querySelectorAll('#pane-dev h2.sect, #pane-dev ' + sel)) { if (x === e) return h; h = x.textContent; } return null; };
  const trainSeg = [...document.querySelectorAll('#pane-dev [data-group=trainseg]')].map((e) => e.dataset.value + (e.disabled ? ':off' : ':on')).join(' ');
  return {
    sect, trainSeg,
    colInView: inP('[data-group=gview]', 'view') && inP('[data-group=colseg]', 'view') && inP('#sw-reuse', 'view'),
    colNotInDev: !inP('[data-group=gview]', 'dev') && !inP('[data-group=colseg]', 'dev'),
    renderSettings: inP('[data-group=camheight]', 'view') && inP('[data-group=mapsize]', 'view') && !inP('[data-group=camheight]', 'dev') && !inP('[data-group=mapsize]', 'dev'),
    camHeightInRender: !!document.querySelector('.vset[data-view=render] [data-group=camheight]'),
    where: { compute: sectionOf('[data-group=compute]'), threads: sectionOf('[data-group=threads]'), enable: sectionOf('#sw-train'), arch: sectionOf('[data-group=trainarch]'), archInViews: !!document.querySelector('#pane-view [data-group=trainarch]') && !!document.querySelector('#pane-view [data-group=gview]'), source: sectionOf('[data-group=source]'), file: sectionOf('#pc-file'), scene: sectionOf('[data-group=scene]'), depth: sectionOf('[data-group=depthsize]'), stats: sectionOf('#stats'), motion: sectionOf('[data-group=motion]') },
    oldTabs: ['model', 'input', 'train'].filter((p) => document.querySelector('.fsd-nav[data-pane=' + p + ']') || document.getElementById('pane-' + p)),
    devKeeps: inP('#sw-dev', 'dev') && inP('#stats', 'dev'),
  };
});
check('6 colours are in Views, not in Development', where.colInView && where.colNotInDev);
check('6 map size and camera height are Render view settings (Views), not in Development', where.renderSettings && where.camHeightInRender);
check('6 Development has the sections Input source, Networks, Training, Diagnostics', JSON.stringify(where.sect) === JSON.stringify(['Input source', 'Networks', 'Training', 'Diagnostics']), where.sect.join(','));
const W = where.where;
check('6 source and file are under Input source', W.source === 'Input source' && W.file === 'Input source', JSON.stringify(W));
check('6 compute (backend) and CPU threads are under Training; "Learned by" is in Views next to the colours', W.compute === 'Training' && W.threads === 'Training' && W.enable === 'Training' && W.arch === null && W.archInViews);
check('6 scene, depth size and motion are under Networks, statistics under Diagnostics', W.scene === 'Networks' && W.depth === 'Networks' && W.motion === 'Networks' && W.stats === 'Diagnostics');
check('6 there are no Model, Input or Training tabs any more', where.oldTabs.length === 0, where.oldTabs.join(','));
check('6 only the ground can be trained', /ground:on/.test(where.trainSeg) && !/(houses|signs|green|vehicles|people):on/.test(where.trainSeg), where.trainSeg);
const devShown = () => page.evaluate(() => !document.getElementById('dev-body').classList.contains('d-none'));
check('6 development mode on shows the sections', await devShown());
await page.evaluate(() => document.getElementById('sw-dev').click());
await page.waitForTimeout(300);
check('6 development mode off hides them and keeps the switch', !(await devShown()) && (await page.evaluate(() => !!document.getElementById('sw-dev'))));
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
console.log(fails ? fails + ' CHECKS FAILED' : 'all checks passed');
await browser.close(); server.close();
process.exit(fails ? 1 : 0);
