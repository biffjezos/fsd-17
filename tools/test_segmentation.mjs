// Segmentation on the Perception page in headless Chromium.   node tools/test_segmentation.mjs <image-or-video> [cpu|webgpu] [size: 0 = Phone, 1 = Standard]
// Loads the network on the chosen backend, runs it on the picture, prints the page's text and writes perception.png next to the picture.
// WebGPU in the sandbox is SwiftShader (software): it shows that the GPU path works, not how fast a real GPU is.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [file, backend = 'cpu', tierClicks = '0'] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.gz': 'application/octet-stream', '.onnx': 'application/octet-stream' };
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
if (backend === 'webgpu') await tap('[data-group=compute][data-value=gpu]');
await tap('[data-group=segsize][data-value="' + (Number(tierClicks) ? 1 : 0) + '"]');
console.log(await page.textContent('[data-group=segsize].active'));
await page.setInputFiles('#pc-file', file);
await tap('#pc-seg');
await page.waitForFunction(() => /warm run|Failed/.test(document.getElementById('pc-segout').textContent), null, { timeout: 900000 });
const text = await page.textContent('#pc-segout');
await page.screenshot({ path: path.join(path.dirname(path.resolve(file)), 'segmentation-' + backend + '-' + tierClicks + '.png'), fullPage: true });
await browser.close();
server.close();
console.log(text);
if (logs.some((l) => l.includes('pageerror'))) console.log(logs.join('\n'));
if (/^Failed/m.test(text)) process.exit(1);
