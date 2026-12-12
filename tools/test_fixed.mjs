// Train and score on the FIXED patch set (no clips are played): the same data every time, so two runs can be compared.
//   PATCHES=<file.fsp> [ARCH=diffusion] [STEPS=6000] node tools/test_fixed.mjs <size tiny|small|medium> [out-dir]
// Loads the patch set, trains STEPS steps in phases of the page's "Train more" button, prints the page's report, then the shuffled-target control.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [size = 'tiny', outDir = '.'] = process.argv.slice(2);
const steps = Number(process.env.STEPS || 6000);
const arch = process.env.ARCH || 'regression';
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
// GPU=1: training on WebGPU (SwiftShader in the sandbox: software, slow, but the same arithmetic)
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', ...(process.env.GPU ? ['--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] : [])] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
// the phone-sized networks keep these runs fast (the defaults are the Standard sizes)
await ctx.addInitScript(() => { if (!localStorage.getItem('fsd-depthsize')) localStorage.setItem('fsd-depthsize', '0'); if (!localStorage.getItem('fsd-segsize')) localStorage.setItem('fsd-segsize', '0'); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
await page.addInitScript((g) => { window.__gpu = g; }, !!process.env.GPU);
await page.addInitScript(([s, a]) => { localStorage.setItem('fsd-dev', '1'); localStorage.setItem('fsd-trainsize', s); localStorage.setItem('fsd-trainarch', a); if (window.__gpu) localStorage.setItem('fsd-compute', 'gpu'); }, [size, arch]);
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 }); // the networks load themselves at start
const tap = (sel) => page.dispatchEvent(sel, 'click');
await page.setInputFiles('#patches-file', process.env.PATCHES);
await page.waitForFunction(() => /Patch set loaded|not a patch set/.test(document.getElementById('pc-out').textContent), null, { timeout: 20000 });
console.log(await page.evaluate(() => document.getElementById('pc-out').textContent));
const t0 = Date.now();
let done = 0;
while (done < steps) {
  const before = await page.evaluate(() => document.getElementById('train-out').textContent);
  await tap('#train-more');
  while (true) {
    await page.waitForTimeout(1500);
    const now = await page.evaluate(() => document.getElementById('train-out').textContent);
    if (now !== before && /this phase/.test(now)) break;
    if (Date.now() - t0 > 3600e3) throw new Error('timeout');
  }
  done += 600;
}
console.log('trained ' + done + ' steps in ' + Math.round((Date.now() - t0) / 1000) + ' s');
console.log(await page.evaluate(() => document.getElementById('train-out').textContent));
if (!process.env.NOCONTROL) {
  await tap('#train-control');
  const t1 = Date.now();
  while ((Date.now() - t1) / 1000 < 1800) {
    await page.waitForTimeout(4000);
    const tr = await page.evaluate(() => document.getElementById('train-out').textContent);
    if (/L2 control/.test(tr)) { console.log('---- control ----\n' + tr); break; }
  }
}
const errs = logs.filter((l) => /pageerror|\[error\]/.test(l));
console.log(errs.length ? 'ERRORS:\n' + errs.slice(0, 8).join('\n') : 'no page errors');
await browser.close(); server.close();
