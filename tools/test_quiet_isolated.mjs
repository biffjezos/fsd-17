// The Quiet view's YouTube player in a cross-origin ISOLATED page, as the app really runs after its first visit
// (the service worker adds COOP same-origin + COEP credentialless). A plain cross-origin iframe is then blocked unless the embedded
// document sends its own COEP/CORP headers; an iframe with the `credentialless` attribute loads. The fake YouTube host (another origin,
// https, NO CORP/COEP headers, as assumed for the real embed) speaks the embed protocol.
//   node tools/test_quiet_isolated.mjs <cert.pem> <key.pem>     (self-signed certificate for www.youtube-nocookie.com)
// Limits decided before the first run: the page is cross-origin isolated; within 10 s after Play the fake player receives the page's
// "listening" message and "playVideo" is acknowledged by a title in the page. Predicted before the fix: FAILS (iframe blocked).
import { createRequire } from 'node:module';
import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [cert, key] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const app = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => app.listen(0, ok));

const STUB = `<!doctype html><meta charset=utf-8><body style="margin:0;background:#222;color:#fff">stub player<script>
let state = -1;
const send = () => parent.postMessage(JSON.stringify({ event: 'infoDelivery', info: { playerState: state, videoData: { title: state === 1 ? 'Track One' : '' } } }), '*');
const log = (c) => parent.postMessage(JSON.stringify({ event: 'test-log', cmd: c }), '*');
parent.postMessage(JSON.stringify({ event: 'test-log', cmd: 'loaded' }), '*');
addEventListener('message', (e) => {
  let m; try { m = JSON.parse(e.data); } catch { return; }
  if (m.event === 'listening') { log('listening'); state = 1; send(); return; }
  if (m.event !== 'command') return;
  log(m.func);
  if (m.func === 'playVideo') state = 1;
  if (m.func === 'pauseVideo') state = 2;
  send();
});
<\/script>`;
// the embed answers with NO Cross-Origin-Resource-Policy and no COEP header
const yt = https.createServer({ cert: fs.readFileSync(cert), key: fs.readFileSync(key) }, (q, r) => { r.setHeader('content-type', 'text/html'); r.end(STUB); });
await new Promise((ok) => yt.listen(0, ok));
const noProxyEnv = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/proxy/i.test(k)));
const browser = await chromium.launch({ env: noProxyEnv, args: ['--ignore-certificate-errors', '--host-resolver-rules=MAP www.youtube-nocookie.com 127.0.0.1:' + yt.address().port, '--test-type', '--no-proxy-server'] });
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
const page = await ctx.newPage();
await page.addInitScript(ACCEPT_DOWNLOADS); // the page asks before it downloads a network
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
await page.addInitScript(() => {
  localStorage.setItem('fsd-quiet-list', 'PLabcdefghijklmnopqrstuvwxyz012345');
  window.__log = [];
  addEventListener('message', (e) => { if (typeof e.data === 'string' && e.data.includes('test-log')) window.__log.push(JSON.parse(e.data)); });
});
await page.goto('http://localhost:' + app.address().port + '/');
await page.waitForFunction(() => crossOriginIsolated, null, { timeout: 60000 }); // the service worker takes over and the page reloads once
await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
check(await page.evaluate(() => crossOriginIsolated), 'the page is cross-origin isolated (as after the first visit)');
await page.dispatchEvent('[data-group=view][data-value=quiet]', 'click');
await page.waitForTimeout(300);
await page.click('#q-play');
await page.waitForFunction(() => document.querySelector('#yt-box iframe'), null, { timeout: 5000 });
console.log('iframe attributes: credentialless=' + (await page.evaluate(() => document.querySelector('#yt-box iframe').hasAttribute('credentialless'))));
const got = await page.waitForFunction(() => window.__log.some((l) => l.cmd === 'listening'), null, { timeout: 10000 }).then(() => true, () => false);
const log = await page.evaluate(() => window.__log.map((l) => l.cmd));
console.log('messages from the player: ' + (log.join(', ') || 'none'));
check(log.includes('loaded'), 'the embedded player document loaded inside the isolated page');
check(got, 'the player received the page\'s "listening" message');
const title = await page.waitForFunction(() => document.getElementById('q-title').textContent === 'Track One', null, { timeout: 5000 }).then(() => true, () => false);
check(title, 'the title arrives from the player');
check(errs.length === 0, 'no page errors' + (errs.length ? ': ' + errs.slice(0, 2).join(' | ') : ''));
await browser.close(); app.close(); yt.close();
console.log(fails ? fails + ' FAILURES' : 'all passed');
process.exit(fails ? 1 : 0);
