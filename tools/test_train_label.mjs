// The "Training on / off" label under the camera switch (Biff, 11 Dec 2026).
//   [PATCHES=<synthetic.fsp>] node tools/test_train_label.mjs <walk video> [out-dir]   (the step counts need collected patches: real walks give them, else PATCHES)
// Checks: hidden while Enable training is off; visible and inside the screen at three sizes once it is on; a tap while a clip plays stops the
// training steps but not the pictures, a second tap resumes them; the source (camera or file) does not matter any more: with the camera as source
// the label says Training on at once (12 Dec 2026: the "Train on the live camera" switch was removed).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, outDir = '.'] = process.argv.slice(2);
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
const browser = await chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); localStorage.setItem('fsd-compute', 'cpu'); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
// phone speed: the clip then takes about a minute instead of 15 s, long enough to pause and resume in it
await (await ctx.newCDPSession(page)).send('Emulation.setCPUThrottlingRate', { rate: 6 });
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const tap = (sel) => page.dispatchEvent(sel, 'click');
let fails = 0;
const check = (name, ok, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + name + (extra ? ' | ' + extra : '')); if (!ok) fails++; };
const label = () => page.evaluate(() => { const b = document.getElementById('pc-train'); const r = b.getBoundingClientRect(); const l = document.getElementById('pc-live').getBoundingClientRect(); return { hidden: b.classList.contains('d-none'), text: document.getElementById('pc-train-t').textContent, on: b.classList.contains('on'), top: r.top, bottom: r.bottom, left: r.left, right: r.right, liveBottom: l.bottom, w: innerWidth, h: innerHeight }; });
const setSwitch = (id, on) => page.evaluate(([id, on]) => { const c = document.getElementById(id); c.checked = on; c.dispatchEvent(new Event('change')); }, [id, on]);
const steps = () => page.evaluate(() => Number((document.getElementById('train-model').textContent.match(/(\d+) training steps/) || [0, 0])[1]));
const pics = () => page.evaluate(() => Number(((document.getElementById('fsd-status-t')?.textContent || '').match(/(\d+) pictures in the memory/) || [0, 0])[1]));

// 1. hidden with development off, and with training off
check('hidden with development mode off', (await label()).hidden);
await setSwitch('sw-dev', true);
check('hidden with Enable training off', (await label()).hidden);
// 2. visible with training on, inside the screen, below the camera label
await setSwitch('sw-train', true);
await tap('[data-group=source][data-value=file]');
// the sandbox has no real walk with road in it, so the training data come from a synthetic patch file (tools/make_patches.mjs): the label test needs steps to count
if (process.env.PATCHES) { await page.setInputFiles('#patches-file', process.env.PATCHES); await page.waitForTimeout(1500); }
for (const [w, h] of [[390, 844], [820, 360], [820, 280]]) {
  await page.setViewportSize({ width: w, height: h });
  await page.waitForTimeout(300);
  const l = await label();
  check('visible and on screen at ' + w + 'x' + h, !l.hidden && l.left >= 0 && l.right <= l.w && l.bottom <= l.h && l.top >= l.liveBottom - 1, JSON.stringify({ t: l.text, top: Math.round(l.top), bottom: Math.round(l.bottom), live: Math.round(l.liveBottom) }));
}
await page.setViewportSize({ width: 390, height: 844 });
await page.screenshot({ path: path.join(outDir, 'label_on.png') });
check('says Training on (or waits for the first picture) for a video file', /^Training (on|waits for the networks)$/.test((await label()).text));
// 3. a tap pauses the steps, not the pictures
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
await page.waitForFunction(() => /\d+ training steps/.test(document.getElementById('train-model').textContent) && Number(document.getElementById('train-model').textContent.match(/(\d+) training steps/)[1]) > 20, null, { timeout: 180000 }).catch(async (e) => { console.log('TIMEOUT waiting for training steps | status: ' + (await page.evaluate(() => document.getElementById('fsd-status-t')?.textContent)) + ' | model: ' + (await page.evaluate(() => document.getElementById('train-model').textContent)) + ' | label: ' + JSON.stringify(await label()) + ' | pc-out: ' + (await page.evaluate(() => document.getElementById('pc-out').textContent)).slice(0, 300) + ' | logs: ' + logs.slice(-5).join(' // ')); throw e; });
const s1 = await steps(); const p1 = await pics();
const dbg = async (w) => console.log(w + ' | status: ' + (await page.evaluate(() => document.getElementById('fsd-status-t')?.textContent)) + ' | model: ' + (await page.evaluate(() => document.getElementById('train-model').textContent)));
await dbg('before tap');
await tap('#pc-train');
check('tap: label says Training off', (await label()).text === 'Training off');
const s2 = await steps();
await page.waitForTimeout(8000);
const s3 = await steps(); const p3 = await pics();
await dbg('after pause');
check('paused: no training steps in 8 s', s3 === s2, 'steps ' + s2 + ' -> ' + s3);
check('paused: the pictures go on', p3 > p1, 'pictures ' + p1 + ' -> ' + p3);
await tap('#pc-train');
check('second tap: label says Training on', (await label()).text === 'Training on');
await page.waitForTimeout(8000);
const s4 = await steps();
check('resumed: steps grow again', s4 > s3, 'steps ' + s3 + ' -> ' + s4);
await page.screenshot({ path: path.join(outDir, 'label_running.png') });
await tap('#pc-live');
await page.waitForTimeout(1500);
// 4. camera source: no separate switch, training is on as for a file
await tap('[data-group=source][data-value=cam]');
const c1 = await label();
check('camera source: label says Training on without any extra switch', c1.text === 'Training on' || c1.text === 'Training waits for the networks', c1.text);
check('the removed switch is gone from the page', await page.evaluate(() => !document.getElementById('sw-train-cam')));
await setSwitch('sw-train', false);
check('hidden again when Enable training goes off', (await label()).hidden);
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
await browser.close(); server.close();
process.exit(fails || errs.length ? 1 : 0);
