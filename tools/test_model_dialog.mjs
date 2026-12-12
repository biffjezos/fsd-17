// The download / load dialog for the networks (Biff, 12 Dec 2026): a network that is not in the browser is never downloaded silently.
//   node tools/test_model_dialog.mjs         (needs web/pkg-perception built, headless Chromium, the page's own server)
// Limits, written BEFORE the first run:
//  A (fresh browser, Depth size 518 stored, CPU):
//    1 the dialog opens for depth_anything_v2_metric_outdoor_base.safetensors (the original-source weights; the 0.2 MB graph comes with the page, silently) and nothing over 2 MB was fetched from the server before a button was pressed (only a one-byte range request for the size)
//    2 the dialog and its X are inside the screen at 390x844 and at 820x280
//    3 a wrong file is refused with a message about the sha256 and the dialog stays
//    4 the X returns Depth size and Depth scene to their defaults (stored too), says so, and the dialog asks for the DEFAULT network
//    5 the X on the default network leaves the networks not loaded, with an error, and the status bar icon says so
//  B (fresh browser, defaults, CPU):
//    6 (set SAFETENSORS=<outdoor small model.safetensors>) the depth network chosen from its file loads (dialog closes, next dialog asks for the segmentation network)
//    7 "Download and save to file" delivers a file with the sha256 of the server's file, and the network loads: "Networks loaded"
//    8 the status bar network icon is green after loading
//    9 after a reload nothing is asked and nothing is downloaded again
//  C (fresh browser, defaults, CPU; 12 Dec 2026, Biff: automatic download first, manual always offered):
//    10 the dialog has three ways, all inside the screen: Download (automatic, kept in the browser), Download and save to file, Load from file
//    11 pressing Download fetches the segmentation network from its original source, keeps it, writes NO file (no download event), and "Networks loaded" follows
//    12 after a reload nothing is asked
//  no page errors in either.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };
let onnxGets = 0, onnxRanges = 0, bigGets = 0;
const server = http.createServer((q, r) => {
  const f = path.join(web, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    if (f.endsWith('.onnx') && q.headers.range) {  // the dialog asks for the first byte only, to learn the size
      onnxRanges++;
      r.statusCode = 206; r.setHeader('content-range', `bytes 0-0/${d.length}`); r.setHeader('content-length', 1); r.end(d.subarray(0, 1)); return;
    }
    if (f.endsWith('.onnx')) { onnxGets++; if (d.length > 2e6) bigGets++; }
    r.setHeader('content-length', d.length);
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const base = 'http://localhost:' + server.address().port + '/';
const manifest = JSON.parse(fs.readFileSync(path.join(web, 'pkg-perception/weights.json'), 'utf8'));
const model = (n) => path.join(web, 'pkg-perception', n);

let failed = 0;
const check = (ok, what, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + what + (extra ? ' | ' + extra : '')); if (!ok) failed++; };
const browser = await chromium.launch();
const errors = [];

async function start(settings, viewport = { width: 390, height: 844 }) {
  const ctx = await browser.newContext({ viewport, acceptDownloads: true });
  await ctx.addInitScript((s) => { for (const [k, v] of Object.entries(s)) if (!localStorage.getItem(k)) localStorage.setItem(k, v); }, { 'fsd-compute': 'cpu', ...settings });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(base);
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  return { ctx, page };
}
const dlgName = (page) => page.evaluate(() => (document.getElementById('model-dlg').classList.contains('show') ? document.getElementById('md-title').textContent : ''));
const waitDlg = (page, name, t = 60000) => page.waitForFunction((n) => document.getElementById('model-dlg').classList.contains('show') && document.getElementById('md-title').textContent === n, name, { timeout: t });
const status = (page) => page.textContent('#fsd-status-t');

// ---- A
{
  const { ctx, page } = await start({ 'fsd-depthsize': '3' });
  await waitDlg(page, 'depth_anything_v2_metric_outdoor_base.safetensors').catch(() => {});
  check((await dlgName(page)) === 'depth_anything_v2_metric_outdoor_base.safetensors', '1 the dialog asks for depth_anything_v2_metric_outdoor_base.safetensors', await dlgName(page));
  await page.waitForTimeout(1500);
  check(bigGets === 0, '1 nothing big fetched before a button is pressed (only the 0.2-0.7 MB graph files of the page)', 'full GET ' + onnxGets + ', size probes ' + onnxRanges);
  const geom = () => page.evaluate(() => {
    const r = (id) => { const b = document.getElementById(id).getBoundingClientRect(); return [b.x, b.y, b.right, b.bottom]; };
    return { vw: innerWidth, vh: innerHeight, dlg: r('model-dlg'), close: r('md-close'), save: r('md-save'), file: r('md-file'), auto: r('md-auto') };
  });
  for (const [w, h] of [[390, 844], [820, 280]]) {
    await page.setViewportSize({ width: w, height: h });
    await page.waitForTimeout(300);
    const g = await geom();
    const inside = (b) => b[0] >= -1 && b[1] >= -1 && b[2] <= g.vw + 1 && b[3] <= g.vh + 1;
    check(inside(g.close) && inside(g.save) && inside(g.file) && inside(g.auto), `2 X and the three buttons inside ${w}x${h}`, JSON.stringify([g.close, g.auto, g.save, g.file].map((b) => b.map(Math.round))));
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.setInputFiles('#md-input', { name: 'wrong.safetensors', mimeType: 'application/octet-stream', buffer: Buffer.from('not a network at all') });
  await page.waitForFunction(() => /not the one the server publishes/.test(document.getElementById('md-msg').textContent), null, { timeout: 10000 }).catch(() => {});
  check(/not the one the server publishes/.test(await page.textContent('#md-msg')) && (await dlgName(page)) === 'depth_anything_v2_metric_outdoor_base.safetensors', '3 a wrong file is refused and the dialog stays', (await page.textContent('#md-msg')).slice(0, 90));
  await page.dispatchEvent('#md-close', 'click');
  await waitDlg(page, 'depth_anything_v2_metric_outdoor_small.safetensors', 20000).catch(() => {});
  const stored = await page.evaluate(() => [localStorage.getItem('fsd-depthsize'), localStorage.getItem('fsd-scene')]);
  const st = await status(page);
  check((await dlgName(page)) === 'depth_anything_v2_metric_outdoor_small.safetensors' && stored[0] === '0' && (stored[1] === null || stored[1] === 'outdoor'), '4 X returns the depth setting to its default and asks for the default network', 'stored ' + JSON.stringify(stored) + ', dialog ' + (await dlgName(page)) + ', status "' + st + '"');
  await page.dispatchEvent('#md-close', 'click');
  await page.waitForFunction(() => /cancelled/i.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 20000 }).catch(() => {});
  const net = await page.evaluate(() => ({ cls: document.getElementById('sb-net').className, title: document.getElementById('sb-net').title }));
  check(/cancelled/i.test(await status(page)) && (await dlgName(page)) === '' && /bad/.test(net.cls), '5 X on the default leaves the network unloaded with an error and the icon says so', '"' + (await status(page)) + '" | ' + net.cls + ' | ' + net.title);
  check(bigGets === 0, 'A: still no big download in A', 'GET ' + onnxGets);
  await ctx.close();
}

// ---- B
{
  const { ctx, page } = await start({ 'fsd-segsize': '0', 'fsd-depthsize': '0', 'fsd-offers-no': 'd1 d2 d3 s1' });
  await waitDlg(page, 'depth_anything_v2_metric_outdoor_small.safetensors').catch(() => {});
  check((await dlgName(page)) === 'depth_anything_v2_metric_outdoor_small.safetensors', 'B the dialog asks for the depth network of the setting', await dlgName(page));
  await page.setInputFiles('#md-input', process.env.SAFETENSORS || '/tmp/claude-0/s/466049834454/scratchpad/big/Small/hf/model.safetensors');
  await waitDlg(page, 'segformer_cityscapes_b0.onnx', 120000).catch(() => {});
  check((await dlgName(page)) === 'segformer_cityscapes_b0.onnx', '6 the depth network chosen from its file loads; the segmentation network is asked for next', await dlgName(page));
  const segHost = await page.textContent('#md-text');
  check(/huggingface\.co/.test(segHost), '6b the segmentation dialog says the file comes from huggingface.co (its original source)', segHost.slice(0, 140));
  const getsBefore = onnxGets;
  const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 60000 }), page.evaluate(() => { delete window.showSaveFilePicker; document.getElementById('md-save').click(); })]);
  const saved = await dl.path();
  const sha = crypto.createHash('sha256').update(fs.readFileSync(saved)).digest('hex');
  check(sha === manifest['segformer_cityscapes_b0.onnx'].sha256 && onnxGets === getsBefore, '7 "Download and save to file" delivers the original source\'s file (sha256 of the manifest), not fetched from this server', 'sha ' + sha.slice(0, 12) + ' name ' + dl.suggestedFilename() + ', GETs here ' + (onnxGets - getsBefore));
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  check(/Networks loaded/.test(await status(page)), '7 networks loaded', await status(page));
  const net = await page.evaluate(() => ({ cls: document.getElementById('sb-net').className, title: document.getElementById('sb-net').title }));
  check(/ok/.test(net.cls), '8 status bar network icon is green', net.cls + ' | ' + net.title);
  const g0 = onnxGets;
  await page.reload();
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent) || document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 240000 });
  check(/Networks loaded/.test(await status(page)) && (await dlgName(page)) === '' && onnxGets === g0, '9 after a reload nothing is asked and nothing is downloaded again', '"' + (await status(page)) + '" GET ' + (onnxGets - g0));
  await ctx.close();
}

// ---- C
{
  const { ctx, page } = await start({ 'fsd-segsize': '0', 'fsd-depthsize': '0', 'fsd-offers-no': 'd1 d2 d3 s1' });
  await waitDlg(page, 'depth_anything_v2_metric_outdoor_small.safetensors').catch(() => {});
  await page.setInputFiles('#md-input', process.env.SAFETENSORS || '/tmp/claude-0/s/466049834454/scratchpad/big/Small/hf/model.safetensors');
  await waitDlg(page, 'segformer_cityscapes_b0.onnx', 120000).catch(() => {});
  const ways = await page.evaluate(() => ['md-auto', 'md-save', 'md-file'].map((id) => { const b = document.getElementById(id).getBoundingClientRect(); return [b.x, b.y, b.right, b.bottom, getComputedStyle(document.getElementById(id)).display]; }));
  check(ways.every((b) => b[0] >= 0 && b[2] <= 390 && b[3] <= 844 && b[4] !== 'none'), '10 Download, Download and save to file and Load from file are all offered', JSON.stringify(ways.map((b) => b.slice(0, 4).map(Math.round))));
  let downloads = 0; page.on('download', () => downloads++);
  await page.evaluate(() => document.getElementById('md-auto').click());
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  check(/Networks loaded/.test(await status(page)) && downloads === 0, '11 Download keeps the network in the browser and writes no file', 'downloads ' + downloads + ', "' + (await status(page)) + '"');
  await page.reload();
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent) || document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 240000 });
  check(/Networks loaded/.test(await status(page)) && (await dlgName(page)) === '', '12 after a reload nothing is asked', await status(page));
  await ctx.close();
}

check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
await browser.close();
server.close();
console.log(failed ? failed + ' CHECK(S) FAILED' : 'ALL PASSED');
process.exit(failed ? 1 : 0);
