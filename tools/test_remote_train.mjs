// Training the cleaning network on the remote server, end to end: the real page in headless Chromium (a video FILE in the Render view,
// the page's own networks on its CPU worker) against the real server process with FSD_TRAIN_DIR. Nothing on the server side is faked.
// Needs the page built (tools/build_perception.sh) and the server built (cd crates/server && cargo build --release).
//   node tools/test_remote_train.mjs <video> [out-dir]
// A fake showSaveFilePicker (an in-memory file) stands in for the file chooser, as in tools/test_clean.mjs.
// Limits written BEFORE the first run:
//  1. "Train on: Remote server" with no server address: Start says there is no server address, nothing is running afterwards, no request
//     goes anywhere, and no local training step happens (the page's step count stays 0);
//  2. a wrong token: Start shows the server's refusal (401) and nothing trains, neither on the server nor on this page;
//  3. with the right settings and NO save file chosen, Start works (server mode needs no file), the text says "training on the remote server"
//     and never "training on the CPU", and the server receives the pairs: its pair count is at least 16 within 5 minutes of the clip;
//  4. the server trains: its step count (read by this script with the token) is at least 20 within 5 minutes of Start;
//  5. the weights come back: within 20 s after the server passes 20 steps, the page shows a step count above 0, and it never shows a count
//     above the server's (the page has no training of its own: its steps are the server's);
//  6. after Stop the page's network IS the server's: "Save now" into the (fake) file writes bytes identical to GET /v1/train/weights, and the
//     page's step count equals the server's;
//  7. the server's own status says "not training" after Stop, and the weights file in FSD_TRAIN_DIR has that step count;
//  8. while the training runs on the server and the server is killed, the page shows "Trying again" (the server's words, not a silent
//     stop), takes no local step, and Stop still ends the run;
//  9. no page error in any of this.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { ACCEPT_DOWNLOADS } from './accept_download.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [video, outDir = '.'] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const freePort = () => new Promise((ok) => { const s = net.createServer(); s.listen(0, () => { const p = s.address().port; s.close(() => ok(p)); }); });

const page_server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => page_server.listen(0, ok));
const pageOrigin = 'http://localhost:' + page_server.address().port;

const TOKEN = 'train-test-token-0123456789abcdef012345';
const sport = await freePort();
const trainDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fsd-remote-train-'));
const modelsDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fsd-remote-models-'));
// an OLD network left on the server by an earlier run (7000 steps): the page must not train it, it trains what the page has
const SEED = 7000;
{
  const old = fs.readFileSync(path.join(here, '..', 'web', 'trained', 'fsd-cleaning-network-random.fsdclean'));
  old.writeBigUInt64LE(BigInt(SEED), 8);
  fs.writeFileSync(path.join(trainDir, 'cleaning-network.fsdclean'), old);
}
let srv = null;
const startServer = () => new Promise((ok, fail) => {
  srv = spawn(path.join(here, '..', 'crates', 'server', 'target', 'release', 'fsd-server'), [], {
    env: { PATH: process.env.PATH, FSD_TOKEN: TOKEN, FSD_ORIGIN: pageOrigin, FSD_BACKEND: 'own', FSD_MODELS: modelsDir, FSD_ADDR: '127.0.0.1:' + sport, FSD_TRAIN_DIR: trainDir, FSD_TRAIN_RING_MB: '64' },
  });
  let log = '';
  srv.stdout.on('data', (d) => (log += d)); srv.stderr.on('data', (d) => (log += d));
  const t = setInterval(() => { if (/listening/i.test(log)) { clearInterval(t); ok(); } }, 100);
  srv.on('exit', (c) => { clearInterval(t); fail(new Error('server exited ' + c + ': ' + log)); });
  setTimeout(() => fail(new Error('server did not start: ' + log)), 15000);
});
await startServer();
const SERVER = 'http://127.0.0.1:' + sport;
const sget = (p) => fetch(SERVER + p, { headers: { Authorization: 'Bearer ' + TOKEN } });
const sstatus = async () => (await sget('/v1/train/status')).json();

const browser = await chromium.launch();
let fails = 0;
const check = (ok, msg) => { if (!ok) fails++; console.log((ok ? 'ok   ' : 'FAIL ') + msg); };
const errs = [];
async function open(settings, networks = true) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  await ctx.addInitScript((s) => { for (const [k, v] of Object.entries(s)) localStorage.setItem('fsd-' + k, v); }, { dev: '1', depthsize: '0', segsize: '0', compute: 'cpu', cleanwhere: 'server', cleansave: '20', ...settings });
  const page = await ctx.newPage();
  await page.addInitScript(ACCEPT_DOWNLOADS);
  const seen = { server: [] };
  page.on('pageerror', (e) => errs.push(e.message));
  page.on('request', (r) => { if (r.url().startsWith(SERVER)) seen.server.push(r.method() + ' ' + r.url().slice(SERVER.length)); });
  await page.goto(pageOrigin + '/');
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 30000 }).catch(() => {});
  if (networks) await page.waitForFunction(() => /Networks loaded|failed/.test(document.getElementById('fsd-status-t').textContent), null, { timeout: 240000 });
  else await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  return { ctx, page, seen };
}
const tap = (p, sel) => p.dispatchEvent(sel, 'click');
const text = (p, id) => p.evaluate((i) => document.getElementById(i).textContent, id);
const stepsOf = async (p) => Number(((await text(p, 'clean-out')).match(/· step (\d+) ·/) || [0, -1])[1]);
const pairsOf = async (p) => Number(((await text(p, 'clean-out')).match(/^(\d+) pairs collected/m) || [0, 0])[1]);

// 1. no address
{
  const { ctx, page, seen } = await open({}, false);
  await tap(page, '#clean-run');
  await page.waitForTimeout(2500);
  const t = await text(page, 'clean-out');
  check(/no server address/i.test(t), '1 no address says so: ' + t.split('\n').filter((l) => /address/i.test(l))[0]);
  check(!/training on/.test(t) && (await stepsOf(page)) === 0, '1 nothing runs (steps ' + await stepsOf(page) + ')');
  check(seen.server.length === 0, '1 no request left (' + seen.server.length + ')');
  await ctx.close();
}
// 2. wrong token
{
  const { ctx, page } = await open({ 'remote-url': SERVER, 'remote-token': 'wrong-token-wrong-token-wrong-token-x' }, false);
  await tap(page, '#clean-run');
  await page.waitForTimeout(3000);
  const t = await text(page, 'clean-out');
  check(/401/.test(t), '2 wrong token shows the refusal: ' + t.split('\n').filter((l) => /401|token/i.test(l))[0]);
  check(!/training on/.test(t) && (await stepsOf(page)) === 0, '2 nothing trains on the page');
  check(!(await sstatus()).running && (await sstatus()).steps === SEED, '2 nothing trains on the server (it holds its old network at step ' + (await sstatus()).steps + ')');
  await ctx.close();
}

// 3-8. the real run
const { ctx, page, seen } = await open({ 'remote-url': SERVER, 'remote-token': TOKEN });
await page.evaluate(() => {
  window.__writes = [];
  window.showSaveFilePicker = async () => ({ name: 'fake.fsdclean', createWritable: async () => { const chunks = []; return { write: async (b) => { chunks.push(new Uint8Array(b)); }, close: async () => { window.__writes.push(chunks[0]); } }; } });
});
await tap(page, '[data-group=source][data-value=file]');
await page.setInputFiles('#pc-file', video);
await tap(page, '[data-group=view][data-value=render]');
await tap(page, '#pc-live');
const t0 = Date.now();
while ((await pairsOf(page)) < 20 && Date.now() - t0 < 600000) await page.waitForTimeout(3000);
console.log('pairs on the page: ' + (await pairsOf(page)) + ' after ' + Math.round((Date.now() - t0) / 1000) + ' s');
await tap(page, '#clean-run'); // no save file chosen on purpose
const t1 = Date.now();
await page.waitForTimeout(2000);
let t = await text(page, 'clean-out');
check(/training on the remote server/.test(t) && !/training on the CPU|training on the graphics card/.test(t), '3 text says training on the remote server: ' + t.split('\n')[0].slice(0, 150));
let sv = await sstatus();
while (sv.pairs < 16 && Date.now() - t1 < 300000) { await page.waitForTimeout(2000); sv = await sstatus(); }
check(sv.pairs >= 16, '3 server received pairs: ' + sv.pairs + ' (' + sv.received + ' received)');
while (sv.steps < 20 && Date.now() - t1 < 300000) { await page.waitForTimeout(2000); sv = await sstatus(); }
check(sv.steps >= 20 && sv.steps < SEED / 2 && sv.running, '4 server trains: step ' + sv.steps + ', ' + sv.ms_step.toFixed(0) + ' ms per step (the old network of step ' + SEED + ' was replaced by the page\'s) after ' + Math.round((Date.now() - t1) / 1000) + ' s');
const t2 = Date.now();
let ps = await stepsOf(page);
while (ps <= 0 && Date.now() - t2 < 20000) { await page.waitForTimeout(1000); ps = await stepsOf(page); }
sv = await sstatus();
check(ps > 0 && ps <= sv.steps, '5 weights came back: page step ' + ps + ', server step ' + sv.steps + ' (' + Math.round((Date.now() - t2) / 1000) + ' s)');
t = await text(page, 'clean-out');
check(/server: training/.test(t), '5 the page shows the server\'s status: ' + (t.split('\n').find((l) => /^server:/.test(l)) || '').slice(0, 140));
console.log(t.trim().split('\n').slice(0, 6).join('\n'));

// stop and compare
await tap(page, '#clean-run');
await page.waitForFunction(() => !/training on/.test(document.getElementById('clean-out').textContent), null, { timeout: 60000 });
await page.waitForTimeout(4000);
sv = await sstatus();
check(!sv.running, '7 the server says not training after Stop');
await tap(page, '#clean-file-choose');
await page.waitForTimeout(500);
await tap(page, '#clean-save-now');
await page.waitForFunction(() => window.__writes.length > 0, null, { timeout: 60000 });
const written = Buffer.from(await page.evaluate(() => Array.from(window.__writes[window.__writes.length - 1])));
const w = Buffer.from(await (await sget('/v1/train/weights')).arrayBuffer());
const wsteps = Number(w.readBigUInt64LE(8));
check(written.equals(w), '6 the page\'s network equals the server\'s: ' + written.length + ' bytes, step ' + wsteps + ' (page text step ' + await stepsOf(page) + ')');
check((await stepsOf(page)) === wsteps, '6 step counts equal');
const onDisk = fs.readFileSync(path.join(trainDir, 'cleaning-network.fsdclean'));
check(Number(onDisk.readBigUInt64LE(8)) === wsteps, '7 the weights file in FSD_TRAIN_DIR has step ' + Number(onDisk.readBigUInt64LE(8)));
fs.writeFileSync(path.join(outDir, 'server-trained.fsdclean'), w);

// 8. kill the server while it trains
await tap(page, '#clean-run');
await page.waitForTimeout(3000);
check(/training on the remote server/.test(await text(page, 'clean-out')), '8 trains again');
const before = await stepsOf(page);
srv.removeAllListeners('exit');
srv.kill('SIGKILL');
await page.waitForFunction(() => /Trying again/.test(document.getElementById('clean-out').textContent), null, { timeout: 30000 }).catch(() => {});
t = await text(page, 'clean-out');
check(/Trying again/.test(t), '8 the page shows the server is gone: ' + (t.split('\n').find((l) => /Trying again/.test(l)) || '').slice(0, 160));
check((await stepsOf(page)) === before, '8 no local step was taken (' + before + ' -> ' + await stepsOf(page) + ')');
await tap(page, '#clean-run');
await page.waitForFunction(() => !/training on/.test(document.getElementById('clean-out').textContent), null, { timeout: 60000 }).catch(() => {});
await page.waitForTimeout(3000);
t = await text(page, 'clean-out');
check(!/training on/.test(t), '8 Stop ends the run: ' + (t.split('\n').find((l) => /Stopped/.test(l)) || '').slice(0, 160));
check(errs.length === 0, '9 no page errors ' + errs.slice(0, 3).join(' | '));
await browser.close(); page_server.close();
console.log(fails ? fails + ' FAILED' : 'ALL PASSED');
process.exit(fails ? 1 : 0);
