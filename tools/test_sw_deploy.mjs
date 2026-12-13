// A deploy must not break an installed service worker (Biff, 13 Dec 2026, on the live site: "The service worker could not start ...
// LinkError: WebAssembly.instantiate(): Import #5 "./fsd_sw_bg.js" "__wbg_set_cache_...": function import requires a callable").
// Cause: an installed worker keeps its own glue (JavaScript) but fetched the wasm fresh at every start, so after a deploy it paired its OLD glue
// with the NEW wasm. This test installs build A (glue + wasm of one build), "deploys" build B (the real glue and wasm, whose import name
// differs from A's), restarts the worker, and checks the page keeps working.
//   node tools/test_sw_deploy.mjs            (the sw.js of the working tree)
//   OLD=1 node tools/test_sw_deploy.mjs      (the sw.js of the commit before the fix, via `git show 6a13240:web/sw.js`: expected to FAIL)
// Needs web/pkg-sw (built by tools/build_web.sh). Limits decided BEFORE the first run:
//   1. build A installs, takes over and answers a request with the isolation headers (the worker runs)
//   2. after the deploy of B and a restart of the workers (before the update has finished) the same request still has the headers
//   3. after the update to B has taken over (waited at most 15 s) the request still has the headers
//   4. the browser keeps exactly one copy of the worker's wasm (the current build's) afterwards
//   5. no page errors
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const old = process.env.OLD === '1';
const swSource = old ? execSync('git show 6a13240:web/sw.js', { cwd: web }).toString() : fs.readFileSync(path.join(web, 'sw.js'), 'utf8');
const glueB = fs.readFileSync(path.join(web, 'pkg-sw', 'fsd_sw.js'));
const wasmB = fs.readFileSync(path.join(web, 'pkg-sw', 'fsd_sw_bg.wasm'));
// build A: the same code with one import name changed everywhere (same length), i.e. a glue and a wasm that only fit each other
const NAME = '__wbg_set_cache_7a23201e29cbd632';
const NAME_A = '__wbg_set_cache_7a23201e29cbd631';
if (!glueB.includes(NAME) || !wasmB.includes(NAME)) throw new Error('the import name this test renames is not in web/pkg-sw: rebuild it or update the test');
const glueA = Buffer.from(glueB.toString('latin1').split(NAME).join(NAME_A), 'latin1');
const wasmA = Buffer.from(wasmB.toString('latin1').split(NAME).join(NAME_A), 'latin1');
let build = 'A';
const html = '<!doctype html><title>t</title><script>navigator.serviceWorker.register("/sw.js")</script>';
const server = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  // the wasm is sent as no-store: it stands for a visit after the 10 minutes GitHub Pages lets a browser keep a file (max-age=600)
  const send = (type, body) => { r.setHeader('content-type', type); r.setHeader('cache-control', u.endsWith('.wasm') ? 'no-store' : 'max-age=600'); r.end(body); };
  if (u === '/sw.js') return send('text/javascript', swSource.replace('__BUILD__', 'build' + build));
  if (u === '/pkg-sw/fsd_sw.js') return send('text/javascript', build === 'A' ? glueA : glueB);
  if (u === '/pkg-sw/fsd_sw_bg.wasm') return send('application/wasm', build === 'A' ? wasmA : wasmB);
  if (u === '/ping.txt') return send('text/plain', 'ping');
  if (u === '/') return send('text/html', html);
  r.statusCode = 404; r.end();
});
await new Promise((ok) => server.listen(0, ok));
const base = 'http://localhost:' + server.address().port;
const browser = await chromium.launch();
const ctx = await browser.newContext();
const page = await ctx.newPage();
const logs = [];
page.on('pageerror', (e) => logs.push('[pageerror] ' + e.message));
const results = [];
const check = (name, ok, detail = '') => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? ' - ' + detail : '')); };
const ping = () => page.evaluate(async () => { try { const r = await fetch('/ping.txt?' + Math.random(), { cache: 'no-store' }); return { status: r.status, coop: r.headers.get('cross-origin-opener-policy'), text: (await r.text()).slice(0, 120) }; } catch (e) { return { error: String(e) }; } });
const alive = (p) => p.status === 200 && p.coop === 'same-origin';
await page.goto(base + '/');
await page.waitForFunction(() => navigator.serviceWorker.controller, null, { timeout: 20000 }).catch(() => {});
await page.reload();
const p1 = await ping();
check('1 build A runs and answers with the isolation headers', alive(p1), JSON.stringify(p1));

build = 'B'; // the deploy
const cdp = await ctx.newCDPSession(page);
await cdp.send('ServiceWorker.enable');
await cdp.send('ServiceWorker.stopAllWorkers'); // the browser stops idle workers; the next request starts the active one again
const p2 = await ping();
check('2 after the deploy and a worker restart the page still works', alive(p2), JSON.stringify(p2));

await page.evaluate(() => navigator.serviceWorker.getRegistration().then((r) => r.update()));
let p3 = null;
for (let i = 0; i < 15; i++) {
  await page.waitForTimeout(1000);
  p3 = await ping();
}
check('3 after the update has taken over the page still works', alive(p3), JSON.stringify(p3));
const keys = await page.evaluate(async () => (await (await caches.open('fsd-sw-code')).keys()).map((k) => k.url));
check('4 one copy of the worker wasm is kept', keys.length === 1, JSON.stringify(keys));
check('5 no page errors', logs.length === 0, logs.join(' | '));
await browser.close(); server.close();
console.log(results.every(Boolean) ? 'ALL PASSED' : 'SOME FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
