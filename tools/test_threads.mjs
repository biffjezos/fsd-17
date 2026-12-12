// The CPU worker (the multi-threaded build in a Web Worker) and the service worker that makes it possible, in headless Chromium on a
// PLAIN static server (no COOP/COEP headers: the page has to get them from sw.js itself). Compute is CPU only here (no card needed).
//   node tools/test_threads.mjs <picture>
// Limits set before the rewrite for the worker design:
//  1. first visit: the page becomes cross-origin isolated by itself, the CPU worker starts with as many threads as cores (4), depth and
//     segmentation of the picture work on it;
//  2. the thread buttons reload the page (the pool is made once) and give 2 threads for Half;
//  3. with service workers blocked the page cannot be isolated: it says so as an ERROR, does not load the networks and does not run them
//     anywhere else (no fallback).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const picture = process.argv[2];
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

async function open(ctxOpts, waitIso = false) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, ...ctxOpts });
  await ctx.addInitScript(() => { localStorage.setItem('fsd-compute', 'cpu'); localStorage.setItem('fsd-dev', '1'); });
  const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
  const errs = [];
  page.on('pageerror', (e) => errs.push(e.message));
  await page.goto(url);
  if (waitIso) await page.waitForFunction(() => crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
  await page.waitForFunction(() => /Networks loaded|failed|cannot start|did not start/.test(document.getElementById('fsd-status-t')?.textContent || ''), null, { timeout: 240000 });
  return { ctx, page, errs };
}
// the thread pool starts a moment after the page is up: read the statistics a few times until the thread count settles
const about = async (page) => {
  await page.dispatchEvent('#menu-btn', 'click');
  await page.dispatchEvent('.fsd-nav[data-pane=about]', 'click');
  let t = '';
  for (let i = 0; i < 12; i++) {
    await page.waitForTimeout(500);
    await page.dispatchEvent('.fsd-nav[data-pane=about]', 'click');
    t = await page.textContent('#stats');
    if (/(\d+) compute thread/.test(t) && Number(t.match(/(\d+) compute thread/)[1]) > 0) break;
  }
  return t;
};
async function runBoth(page) {
  await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
  await page.setInputFiles('#pc-file', picture);
  await page.dispatchEvent('#pc-run', 'click');
  await page.waitForFunction(() => /depth in metres|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 300000 });
  const d = await page.textContent('#pc-out');
  await page.dispatchEvent('#pc-seg', 'click');
  await page.waitForFunction(() => /classes over|Failed/.test(document.getElementById('pc-segout').textContent), null, { timeout: 300000 });
  return { d, s: await page.textContent('#pc-segout') };
}

// 1. first visit: no isolation yet, the page registers sw.js and reloads itself
{
  const { ctx, page, errs } = await open({}, true);
  const iso = await page.evaluate(() => crossOriginIsolated);
  check(iso, 'page is cross-origin isolated after the service worker took over (no server headers)');
  const st = await about(page);
  const m = st.match(/(\d+) compute thread/);
  console.log('device line:', st.slice(st.indexOf('Device')));
  check(m && Number(m[1]) === 4, 'the CPU worker runs with ' + (m ? m[1] : '?') + ' threads (4 cores)');
  const r = await runBoth(page);
  console.log(r.d.split('\n').filter((l) => /^run|depth in/.test(l)).join(' | '));
  console.log(r.s.split('\n').filter((l) => /warm|classes/.test(l)).join(' | '));
  check(/depth in metres/.test(r.d) && /classes over/.test(r.s), 'depth and segmentation of the picture work on the worker');
  check(errs.length === 0, 'no page errors' + (errs.length ? ': ' + errs.slice(0, 2).join(' | ') : ''));
  // the thread count button reloads with half of the cores, and back
  await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
  await Promise.all([page.waitForNavigation({ timeout: 30000 }), page.dispatchEvent('[data-group=threads][data-value=half]', 'click')]);
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t')?.textContent || ''), null, { timeout: 240000 });
  const sth = await about(page);
  const nth = Number(sth.match(/(\d+) compute thread/)?.[1]);
  check(nth === 2, 'Half the cores gives 2 compute threads on 4 cores (got ' + nth + ')');
  await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
  await Promise.all([page.waitForNavigation({ timeout: 30000 }), page.dispatchEvent('[data-group=threads][data-value=all]', 'click')]);
  await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t')?.textContent || ''), null, { timeout: 240000 });
  await ctx.close();
}
// 3. no service worker possible: an error, no networks, nothing running anywhere else
{
  const { ctx, page, errs } = await open({ serviceWorkers: 'block' });
  const iso = await page.evaluate(() => crossOriginIsolated);
  check(!iso, 'with service workers blocked the page is not isolated');
  const msg = await page.textContent('#fsd-status-t');
  console.log('status:', msg);
  check(/CPU worker cannot start/.test(msg), 'the page says the CPU worker cannot start');
  await page.dispatchEvent('#menu-btn', 'click');
  await page.dispatchEvent('.fsd-nav[data-pane=about]', 'click');
  await page.dispatchEvent('.fsd-nav[data-pane=dev]', 'click');
  const where = await page.evaluate(() => { const dt = [...document.querySelectorAll('#stats dt')].find((d) => d.textContent === 'Where the networks run'); return dt ? dt.nextElementSibling.innerText : ''; });
  check(/not loaded/.test(where), 'no network was loaded (nothing runs on another place)');
  check(errs.length === 0, 'no uncaught page errors' + (errs.length ? ': ' + errs.slice(0, 2).join(' | ') : ''));
  await ctx.close();
}
await browser.close(); server.close();
console.log(fails ? fails + ' FAILURES' : 'ALL CHECKS PASSED');
process.exit(fails ? 1 : 0);
