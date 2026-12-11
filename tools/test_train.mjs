// The tiny ground trainer on a video FILE in headless Chromium: "Train on this clip", then the held-out report of the page.
//   node tools/test_train.mjs <video> [size tiny|small|medium] [out-dir]
// Prints the page's own report (copy the far colour / random / trained / control, limits L0-L2 of CLAUDE.md) and checks save/load/export.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [videos, size = 'tiny', outDir = '.'] = process.argv.slice(2);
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
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, acceptDownloads: true });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
const page = await ctx.newPage();
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.addInitScript(([s, a]) => { localStorage.setItem('fsd-dev', '1'); localStorage.setItem('fsd-train', '1'); localStorage.setItem('fsd-trainsize', s); localStorage.setItem('fsd-trainarch', a); }, [size, process.env.ARCH || 'regression']);
// LS='key=value,key=value': stored settings (without the fsd- prefix) set before the page starts
if (process.env.LS) await page.addInitScript((kv) => { for (const p of kv.split(',')) { const [k, v] = p.split('='); localStorage.setItem('fsd-' + k, v); } }, process.env.LS);
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => document.getElementById('pc-out').textContent.startsWith('WebGPU in this browser'), null, { timeout: 30000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
await tap('[data-group=source][data-value=file]');
const maxS = Number(process.env.MAXS || 900);
// IMPORT=<model file>: score a model trained elsewhere (for example on the phone) on these clips without training or saving anything
const imported = process.env.IMPORT;
// FREEZE=1: only collect patches (no training); SAVE_PATCHES=1: write the collected set to <out-dir>/fsd-patches.fsp after the clips
const freeze = process.env.FREEZE === '1';
if (freeze) await page.evaluate(() => { const c = document.getElementById('sw-freeze'); c.checked = true; c.dispatchEvent(new Event('change')); });
if (imported) {
  await page.setInputFiles('#ground-file', imported);
  await page.waitForTimeout(1500);
  console.log('import: ' + (await page.evaluate(() => document.getElementById('pc-out').textContent)));
  await page.evaluate(() => { const c = document.getElementById('sw-freeze'); c.checked = true; c.dispatchEvent(new Event('change')); });
}
for (const video of videos.split(',')) {
  await page.setInputFiles('#pc-file', video);
  const before = await page.evaluate(() => document.getElementById('train-out').textContent);
  const t0 = Date.now();
  // training is on (stored setting): playing the clip in the Render view trains and, when the clip ends, writes the report
  await tap('[data-group=view][data-value=render]');
  await tap('#pc-live');
  console.log('== clip ' + path.basename(video));
  while ((Date.now() - t0) / 1000 < maxS) {
    await page.waitForTimeout(5000);
    const r = await page.evaluate(() => ({ st: document.getElementById('fsd-status-t')?.textContent, tr: document.getElementById('train-out').textContent }));
    console.log(Math.round((Date.now() - t0) / 1000) + ' s | ' + (r.st || '').slice(0, 60) + ' | ' + r.tr.split('\n').slice(0, 1).join(' / '));
    if (/L0 /.test(r.tr) && r.tr !== before) break;
  }
}
console.log('---- report after the last clip ----');
console.log(await page.evaluate(() => document.getElementById('train-out').textContent));
await page.screenshot({ path: path.join(outDir, 'train_learned.png') });
for (const v of ['camera', 'classes']) {
  await tap('[data-group=gview][data-value=' + v + ']');
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(outDir, 'train_' + v + '.png') });
}
await tap('[data-group=gview][data-value=learned]');
if (process.env.SAVE_PATCHES === '1') {
  const dlp = page.waitForEvent('download');
  await tap('#patches-save');
  const dp = await dlp; const fp = path.join(outDir, 'fsd-patches.fsp'); await dp.saveAs(fp);
  console.log('patch set written: ' + fs.statSync(fp).size + ' bytes');
  await browser.close(); server.close(); process.exit(0);
}
if (!process.env.NOCONTROL && !imported) {
  await tap('#train-control');
  const t1 = Date.now();
  while ((Date.now() - t1) / 1000 < maxS) {
    await page.waitForTimeout(4000);
    const tr = await page.evaluate(() => document.getElementById('train-out').textContent);
    if (/L2 control/.test(tr)) { console.log('---- control ----\n' + tr); break; }
  }
}
if (imported) { console.log('model line: ' + (await page.evaluate(() => document.getElementById('train-model').textContent))); await browser.close(); server.close(); process.exit(0); }
// save / load / export / reset
const st = await page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith('fsd-ground')).map((k) => k + ' ' + localStorage.getItem(k).length));
console.log('stored: ' + st.join(', '));
const dl = page.waitForEvent('download');
await tap('#ground-export');
const d = await dl; const f = path.join(outDir, 'ground_export.bpk'); await d.saveAs(f);
console.log('exported ' + d.suggestedFilename() + ' ' + fs.statSync(f).size + ' bytes');
await tap('#ground-reset');
console.log('after reset: ' + (await page.evaluate(() => document.getElementById('train-model').textContent)));
await page.setInputFiles('#ground-file', f);
await page.waitForTimeout(1500);
console.log('after import: ' + (await page.evaluate(() => document.getElementById('pc-out').textContent)));
await tap('#ground-load');
await page.waitForTimeout(500);
console.log('after load saved: ' + (await page.evaluate(() => document.getElementById('train-model').textContent)));
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
await browser.close(); server.close();
