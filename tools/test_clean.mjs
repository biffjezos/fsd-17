// The cleaning network in the page (Development > Cleaning network), headless Chromium, a video FILE in the Render view, CPU training.
//   node tools/test_clean.mjs <video> [out-dir]
// A fake showSaveFilePicker (an in-memory file) stands in for the browser's file chooser, which headless Chromium cannot show.
// Limits decided BEFORE the first run:
//  1. Without the File System Access API, "Choose save file" says so (no silent other place); with it but no file chosen, Start says
//     "Choose the save file first" and no step is trained.
//  2. At least 20 pairs are collected from the clip before training starts (pairs need three pictures in the memory).
//  3. After Start, with the save interval 20 steps, the file is written by itself (no button) at least once, begins with FSDCLN1 and holds
//     a step count >= 20; Stop writes it again with a higher or equal count.
//  4. The saved bytes load back through "Load model file" ("Model loaded (trained for N steps)"), a wrong file is refused with a message.
//  5. Page errors: none.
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
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => {
  for (const [k, v] of Object.entries({ 'fsd-dev': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'cpu', 'fsd-cleansave': '20' })) localStorage.setItem(k, v);
});
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
const tap = (sel) => page.dispatchEvent(sel, 'click');
const text = (id) => page.evaluate((i) => document.getElementById(i).textContent, id);
const results = [];
const check = (name, ok, detail = '') => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? ' — ' + detail : '')); };

// 1. no API, then API but no file chosen
await page.evaluate(() => { window.__picker = window.showSaveFilePicker; delete window.showSaveFilePicker; });
await tap('#clean-file-choose');
check('1a no File System Access API gives a message', /cannot keep a file open|NOT saved/.test(await text('clean-out')), (await text('clean-out')).split('\n').pop());
await page.evaluate(() => {
  window.__writes = [];
  window.showSaveFilePicker = async () => ({ name: 'fake.fsdclean', createWritable: async () => { const chunks = []; return { write: async (b) => { chunks.push(new Uint8Array(b)); }, close: async () => { window.__writes.push(chunks[0]); } }; } });
});
await tap('#clean-run');
await page.waitForTimeout(500);
check('1b Start without a chosen file is refused', /Choose the save file first/.test(await text('clean-out')) && /step 0 /.test(await text('clean-out')));

// 2. collect pairs from the clip in the Render view
await tap('[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap('[data-group=view][data-value=render]');
await tap('#pc-live');
const pairs = async () => Number(((await text('clean-out')).match(/^(\d+) pairs collected/m) || [0, 0])[1]);
const t0 = Date.now();
while ((await pairs()) < 20 && Date.now() - t0 < 600000) await page.waitForTimeout(3000);
const n0 = await pairs();
check('2 at least 20 pairs collected', n0 >= 20, n0 + ' pairs after ' + Math.round((Date.now() - t0) / 1000) + ' s');

// 3. choose the file, train until the automatic save
await tap('#clean-file-choose');
await page.waitForTimeout(500);
await tap('#clean-run');
const t1 = Date.now();
while (!(await page.evaluate(() => window.__writes.length)) && Date.now() - t1 < 900000) await page.waitForTimeout(3000);
const autoWrites = await page.evaluate(() => window.__writes.length);
const stepsInFile = (a) => Number(new DataView(a.buffer, a.byteOffset).getBigUint64(8, true));
const first = await page.evaluate(() => Array.from(window.__writes[0] || []));
const firstBytes = Uint8Array.from(first);
check('3a automatic save happened without a button', autoWrites >= 1, autoWrites + ' writes after ' + Math.round((Date.now() - t1) / 1000) + ' s; ' + (await text('clean-out')).split('\n').slice(0, 3).join(' | '));
check('3b file starts with FSDCLN1 and holds >= 20 steps', firstBytes.length > 100 && new TextDecoder().decode(firstBytes.slice(0, 7)) === 'FSDCLN1' && stepsInFile(firstBytes) >= 20, firstBytes.length + ' bytes, steps ' + (firstBytes.length > 16 ? stepsInFile(firstBytes) : '-'));
const sbOn = await page.evaluate(() => { const e = document.getElementById('sb-train'); return { cls: e.className, title: e.title || e.getAttribute('aria-label') }; });
check('3b2 status bar training icon shows the cleaning network while it trains', /ok/.test(sbOn.cls) && /cleaning network/.test(sbOn.title), JSON.stringify(sbOn));
await tap('#clean-run'); // Stop
await page.waitForFunction(() => !/training on/.test(document.getElementById('clean-out').textContent), null, { timeout: 120000 });
await page.waitForTimeout(3000);
const sbOff = await page.evaluate(() => { const e = document.getElementById('sb-train'); return { cls: e.className, title: e.title || e.getAttribute('aria-label') }; });
check('3c2 icon is off again after Stop', !/ok/.test(sbOff.cls) && !/cleaning network/.test(sbOff.title), JSON.stringify(sbOff));
const all = await page.evaluate(() => window.__writes.map((a) => Array.from(a)));
const last = Uint8Array.from(all[all.length - 1]);
check('3c Stop wrote the file again with at least as many steps', all.length > autoWrites - 0 && stepsInFile(last) >= stepsInFile(firstBytes), all.length + ' writes, last file steps ' + stepsInFile(last));
const shot = await page.evaluate(() => document.getElementById('clean-view').toDataURL('image/png'));
fs.writeFileSync(path.join(outDir, 'clean_view.png'), Buffer.from(shot.split(',')[1], 'base64'));
console.log((await text('clean-out')).trim());

// 4. load back
fs.writeFileSync(path.join(outDir, 'saved.fsdclean'), last);
await page.setInputFiles('#clean-load-file', path.join(outDir, 'saved.fsdclean'));
await page.waitForTimeout(1500);
check('4a saved file loads', /Model loaded \(trained for \d+ steps\)/.test(await text('clean-out')), (await text('clean-out')).split('\n').pop());
fs.writeFileSync(path.join(outDir, 'bad.fsdclean'), 'this is not a model file at all');
await page.setInputFiles('#clean-load-file', path.join(outDir, 'bad.fsdclean'));
await page.waitForTimeout(1500);
check('4b wrong file is refused with a message', /was not loaded/.test(await text('clean-out')));

const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
check('5 no page errors', errs.length === 0, errs.slice(0, 5).join(' | '));
await browser.close(); server.close();
console.log(results.every(Boolean) ? 'ALL PASSED' : 'SOME FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
