// Perception page in headless Chromium.   node tools/test_perception.mjs <image-or-video> [cpu|webgpu]
// Loads the network on the chosen backend, runs it on the picture, prints the page's text and writes perception.png next to the picture.
// WebGPU in the sandbox is SwiftShader (software): it shows that the GPU path works, not how fast a real GPU is.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [file, backend = 'cpu', sizeClicks = '0'] = process.argv.slice(2);  // sizeClicks: 0 = Phone 196, 1 = Standard 266
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.gz': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const args = backend === 'webgpu'
  ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader']
  : [];
const browser = await chromium.launch({ args });
const page = await (await browser.newContext({ viewport: { width: 700, height: 1200 } })).newPage();
const logs = [];
page.on('console', (m) => logs.push('[' + m.type() + '] ' + m.text()));
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
const base = process.env.BASE || 'http://localhost:' + server.address().port + '/';  // BASE=https://biffjezos.github.io/fsd-17/web/ tests the deployed site
await page.goto(base);
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {}); // the page reloads once when the service worker takes over
await page.waitForFunction(() => document.getElementById('pc-out').textContent.startsWith('WebGPU in this browser'), null, { timeout: 30000 });
// the controls live in the settings dialog: they are pressed with a DOM click so the dialog need not be open
const tap = (sel) => page.dispatchEvent(sel, 'click');
if (backend === 'webgpu') await tap('[data-group=backend][data-value=gpu]');
if (process.env.SCENE === 'indoor') await tap('[data-group=scene][data-value=indoor]'); // SCENE=indoor: the indoor depth networks
await tap('[data-group=depthsize][data-value="' + (Number(sizeClicks) ? 1 : 0) + '"]');
console.log(await page.textContent('[data-group=backend].active'), '/', await page.textContent('[data-group=scene].active'), '/', await page.textContent('[data-group=depthsize].active'));
await tap('#pc-load');
await page.waitForFunction(() => /Network loaded|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
console.log(await page.textContent('#pc-out'));
if ((await page.textContent('#pc-out')).startsWith('Failed')) { console.log(logs.join('\n')); process.exit(1); }
await page.setInputFiles('#pc-file', file);
await tap('#pc-run');
await page.waitForFunction(() => /nearest|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 900000 });
const text = await page.textContent('#pc-out');
await page.screenshot({ path: path.join(path.dirname(path.resolve(file)), 'perception-' + backend + sizeClicks + '.png'), fullPage: true });
await browser.close();
server.close();
console.log(text);
if (logs.some((l) => l.includes('pageerror'))) console.log(logs.join('\n'));
if (/^Failed/m.test(text) || /NaN or infinity/.test(text)) process.exit(1);
