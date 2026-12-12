// The cleaning network that ships in the repository (web/trained/fsd-cleaning-network.fsdclean) loads in the page.
//   node tools/test_clean_shipped.mjs
// Limit decided before the run: "Model loaded (trained for N steps)" with N > 0 and no page errors.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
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
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-dev': '1', 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'cpu' })) localStorage.setItem(k, v); });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
await page.setInputFiles('#clean-load-file', path.join(root, 'trained', 'fsd-cleaning-network.fsdclean'));
await page.waitForTimeout(2000);
const out = await page.evaluate(() => document.getElementById('clean-out').textContent);
const m = out.match(/Model loaded \(trained for (\d+) steps\)/);
const ok = !!m && Number(m[1]) > 0 && errs.length === 0;
console.log((ok ? 'PASS ' : 'FAIL ') + (m ? m[0] : out.split('\n').pop()) + (errs.length ? ' | errors: ' + errs.join(' | ') : ''));
await browser.close(); server.close();
process.exit(ok ? 0 : 1);
