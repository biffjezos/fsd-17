// Settings that contradict each other cannot be chosen (headless Chromium, no networks needed).
//   node tools/test_settings_rules.mjs
// Limits set BEFORE the first run:
//  1. fresh profile (ground = Classes, training off): the three "Learned by" buttons are disabled with a title that says why;
//     Classes, Camera colours and Learned of the street and sidewalk are enabled;
//  2. segment Houses chosen: its Learned button is disabled; with the disabled attribute removed by the test, a click is still
//     refused (the stored colour-houses stays "classes") and the settings window shows the reason;
//  3. ground colour Learned: the three "Learned by" buttons are enabled; with Houses chosen they are disabled again;
//  4. Baseline chosen: model size buttons, Train more, shuffled-targets check, save / load / export / import / server / reset
//     and "Score only" are disabled; Regression chosen: all of them enabled again;
//  5. training switched on with ground colour Camera: "Learned by" is enabled (a model is being trained);
//  6. a stored colour-houses = learned (an earlier build) is set back to classes at start, with a message that says so;
//  7. no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.onnx': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const url = 'http://localhost:' + server.address().port + '/';
const browser = await chromium.launch();
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const errs = [];

async function open(init) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  await ctx.addInitScript((i) => {
    if (!sessionStorage.getItem('fsd-rules-init')) {
      sessionStorage.setItem('fsd-rules-init', '1');
      localStorage.clear();
      for (const [k, v] of Object.entries(i)) localStorage.setItem(k, v);
    }
  }, { 'fsd-compute': 'cpu', 'fsd-dev': '1', 'fsd-power': 'full', ...init });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errs.push(e.message));
  await page.goto(url);
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  return { ctx, page };
}
const tap = (page, sel) => page.dispatchEvent(sel, 'click');
const dis = (page, sel) => page.evaluate((s) => [...document.querySelectorAll(s)].map((b) => b.disabled), sel);
const stored = (page, k) => page.evaluate((k) => localStorage.getItem(k), k);

// 1, 2, 3, 4, 5
{
  const { ctx, page } = await open({});
  await tap(page, '#menu-btn');
  await page.waitForTimeout(300);
  const arch = '[data-group=trainarch]';
  let d = await dis(page, arch);
  const title = await page.evaluate(() => document.querySelector('[data-group=trainarch]').title);
  check(d.length === 3 && d.every(Boolean) && /Learned first/.test(title), '1a. Learned by is disabled while the ground colours are Classes, with a reason in the title: "' + title + '"');
  d = await dis(page, '[data-group=gview]');
  check(d.length === 4 && d.every((x) => !x), '1b. Classes, Camera colours, Learned and Hidden are enabled for the street and sidewalk');

  await tap(page, '[data-group=colseg][data-value=houses]');
  d = await page.evaluate(() => [...document.querySelectorAll('[data-group=gview]')].map((b) => [b.dataset.value, b.disabled]));
  check(JSON.stringify(d) === JSON.stringify([['classes', false], ['camera', false], ['learned', true], ['hidden', false]]), '2a. Houses: only Learned is disabled ' + JSON.stringify(d));
  await page.evaluate(() => document.querySelector('[data-group=gview][data-value=learned]').removeAttribute('disabled'));
  await tap(page, '[data-group=gview][data-value=learned]');
  await page.waitForTimeout(200);
  const msg = await page.evaluate(() => document.getElementById('set-msg').textContent);
  check((await stored(page, 'fsd-colour-houses')) !== 'learned' && /learned model/i.test(msg), '2b. a click on it is refused anyway and the window says why: "' + msg + '"');

  await tap(page, '[data-group=colseg][data-value=ground]');
  await tap(page, '[data-group=gview][data-value=learned]');
  await page.waitForTimeout(200);
  d = await dis(page, arch);
  check(d.length === 3 && d.every((x) => !x), '3a. ground colour Learned: Learned by is enabled');
  await tap(page, '[data-group=colseg][data-value=houses]');
  d = await dis(page, arch);
  check(d.every(Boolean), '3b. with Houses chosen it is disabled again');
  await tap(page, '[data-group=colseg][data-value=ground]');

  const trainerOnly = ['#train-more', '#train-control', '#ground-save', '#ground-load', '#ground-export', '#ground-import', '#ground-server', '#ground-reset', '#sw-freeze', '[data-group=trainsize]'];
  const allOf = async () => (await Promise.all(trainerOnly.map((s) => dis(page, s)))).flat();
  await tap(page, '[data-group=trainarch][data-value=baseline]');
  await page.waitForTimeout(200);
  let all = await allOf();
  check(all.length === 12 && all.every(Boolean), '4a. Baseline: size, Train more, check, save/load/export/import/server/reset and Score only are disabled (' + all.filter(Boolean).length + ' of ' + all.length + ')');
  await tap(page, '[data-group=trainarch][data-value=regression]');
  await page.waitForTimeout(200);
  all = await allOf();
  check(all.every((x) => !x), '4b. Regression: all of them are enabled again (' + all.filter(Boolean).length + ' disabled)');

  await tap(page, '[data-group=gview][data-value=camera]');
  await page.waitForTimeout(200);
  d = await dis(page, arch);
  check(d.every(Boolean), '5a. ground colour Camera, training off: Learned by is disabled');
  await tap(page, '#sw-train');
  await page.waitForTimeout(300);
  const trainOn = await stored(page, 'fsd-train');
  d = await dis(page, arch);
  check(trainOn === '1' && d.every((x) => !x), '5b. training on (ground colour ' + (await stored(page, 'fsd-colour-ground')) + '): Learned by is enabled');
  await ctx.close();
}

// 6
{
  // the first visit reloads once (service worker): store the old value only when the page is settled, then reload
  const { ctx, page } = await open({});
  await page.evaluate(() => localStorage.setItem('fsd-colour-houses', 'learned'));
  await page.reload();
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  await page.waitForTimeout(500);
  const v = await stored(page, 'fsd-colour-houses');
  await tap(page, '#menu-btn');
  const msg = await page.evaluate(() => document.getElementById('set-msg').textContent + ' | ' + document.getElementById('fsd-status-t').textContent + ' | ' + document.getElementById('fsd-status').textContent);
  check(v === 'classes' && /no model/.test(msg), '6. stored Learned on Houses is set back to classes at start and says so (stored "' + v + '"; "' + msg.trim().slice(0, 100) + '")');
  await ctx.close();
}
check(errs.length === 0, '7. no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
await browser.close(); server.close();
console.log(fails ? fails + ' CHECK(S) FAILED' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
