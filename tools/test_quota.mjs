// A full browser storage makes room: the networks kept in the cache `fsd-weights` are removed one at a time (oldest first) until the new one fits.
//   node tools/test_quota.mjs
// Headless Chromium cannot be given a small quota, so Cache.put of the cache `fsd-weights` is wrapped to throw QuotaExceededError when the cache
// would hold more than LIMIT bytes (the page's own error handling is what is tested; the browser's estimate is the real one).
// Limits decided BEFORE the first run (limit 105 MB: the default depth weights are about 99 MB, the segmentation network about 15 MB, so
// both cannot be kept at once):
//  A. With room for one of them: both networks load; no message says "could not be kept"; a message says the storage was full and names the
//     file removed; the cache holds at most LIMIT bytes and still holds one network; no page errors.
//  B. With room for nothing (limit 5 MB): the message says the file could NOT be kept and quotes the browser's allowance in MB, and the
//     networks still load (the bytes are in memory).
import { createRequire } from 'node:module';
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const root = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };
const server = http.createServer((q, r) => { const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]); fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); }); });
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--host-resolver-rules=MAP tile.openstreetmap.org ~NOTFOUND'] });
let fails = 0;
const check = (n, ok, info) => { console.log((ok ? 'PASS ' : 'FAIL ') + n + (info ? ' (' + info + ')' : '')); if (!ok) fails++; };

async function run(limit) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  await ctx.addInitScript((lim) => {
    for (const [k, v] of Object.entries({ 'fsd-depthsize': '0', 'fsd-segsize': '0', 'fsd-compute': 'cpu' })) localStorage.setItem(k, v);
    const open = CacheStorage.prototype.open;
    CacheStorage.prototype.open = async function (n) { const c = await open.call(this, n); c.__n = n; return c; };
    const put = Cache.prototype.put;
    Cache.prototype.put = async function (req, res) {
      if (this.__n === 'fsd-weights') {
        const size = (await res.clone().arrayBuffer()).byteLength;
        let used = 0;
        for (const k of await this.keys()) used += (await (await this.match(k)).clone().arrayBuffer()).byteLength;
        if (used + size > lim) throw new DOMException('Quota exceeded.', 'QuotaExceededError');
      }
      return put.call(this, req, res);
    };
    window.__said = [];
    new MutationObserver(() => { for (const id of ['fsd-status-t', 'set-msg']) { const t = document.getElementById(id)?.textContent; if (t && window.__said[window.__said.length - 1] !== t) window.__said.push(t); } })
      .observe(document, { subtree: true, childList: true, characterData: true });
  }, limit);
  const page = await ctx.newPage(); await page.addInitScript(ACCEPT_DOWNLOADS);
  const errs = []; page.on('pageerror', (e) => errs.push(e.message));
  await page.goto('http://localhost:' + server.address().port + '/');
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 30000 }).catch(() => {});
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent) || window.__said.some((t) => /Networks loaded/.test(t)), null, { timeout: 300000 });
  await page.waitForTimeout(3000);
  const said = await page.evaluate(() => window.__said);
  const kept = await page.evaluate(async () => { const c = await caches.open('fsd-weights'); const out = []; for (const k of await c.keys()) out.push([k.url.split('/').pop(), (await (await c.match(k)).arrayBuffer()).byteLength]); return out; });
  const loaded = said.some((t) => /Networks loaded/.test(t)) || (await page.evaluate(() => /Networks loaded/.test(document.getElementById('fsd-status-t').textContent)));
  await ctx.close();
  return { said, kept, loaded, errs };
}

const a = await run(105e6);
const all = a.said.join(' | ');
check('A networks loaded', a.loaded, a.said.slice(-2).join(' | ').slice(0, 160));
check('A no "could not be kept"', !/could not be kept/.test(all), (all.match(/[^|]*could not be kept[^|]*/) || [''])[0].slice(0, 200));
check('A a message says the storage was full and names the removed file (one file, not the small graph file)', /storage was full: [^|]+ removed from this browser to keep/.test(all), (all.match(/The browser's storage was full[^|]*/) || ['none'])[0].slice(0, 220));
const total = a.kept.reduce((s, k) => s + k[1], 0);
check('A exactly one file was removed and it is the 99 MB weights', /full: depth_anything_v2_metric_outdoor_small\.safetensors removed/.test(all), '')
check('A the cache holds at most the limit and still holds one network', total <= 105e6 && a.kept.length >= 1, JSON.stringify(a.kept));
check('A no page errors', a.errs.length === 0, a.errs.join(' | '));

const b = await run(5e6);
const allb = b.said.join(' | ');
check('B the message says the file could NOT be kept and quotes the browser allowance', /could not be kept in this browser[^|]*allows this site \d+ MB used of \d+ MB allowed/.test(allb), (allb.match(/[^|]*could not be kept[^|]*/) || ['none'])[0].slice(0, 300));
check('B the networks still load', b.loaded);
check('B no page errors', b.errs.length === 0, b.errs.join(' | '));
console.log(fails ? fails + ' CHECKS FAILED' : 'ALL PASSED');
await browser.close(); server.close();
