// Choosing the depth network (Biff, 13 Dec 2026: "if I press the big model it wants to download the outdoor model; if I click indoors it
// downloads the small indoor model. Crap workflow."). Every button press started a load for the pair of settings at that moment, so the pair
// "indoor + big" could never be asked for. Now a change made while the settings window is open waits until it closes.
//   node tools/test_depth_choice.mjs      (needs web/pkg-perception built; headless Chromium, the card is SwiftShader; no weights are downloaded)
// Limits decided BEFORE the first run:
//   1 fresh browser: the start asks for the default depth weights (outdoor small); the X leaves the networks unloaded
//   2 with the settings window open, Indoors and then 518 px Base (data-value 3) open NO file dialog (3 s of watching)
//   3 closing the window opens the dialog for depth_anything_v2_metric_indoor_base.safetensors (the pair that was chosen), and no other
//   4 with the window closed, a button press still asks at once (scripted presses of the other tests rely on it)
//   5 no page errors
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.json': 'application/json' };
const server = http.createServer((q, r) => {
  const f = path.join(web, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
await ctx.addInitScript(() => { for (const [k, v] of Object.entries({ 'fsd-compute': 'gpu', 'fsd-offers-no': 'd1 d2 d3 s1' })) if (!localStorage.getItem(k)) localStorage.setItem(k, v); });
const page = await ctx.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
const results = [];
const check = (name, ok, detail = '') => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? ' - ' + detail : '')); };
const dlg = () => page.evaluate(() => (document.getElementById('model-dlg').classList.contains('show') ? document.getElementById('md-title').textContent : ''));
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 120000 });
const first = await dlg();
await page.dispatchEvent('#md-close', 'click'); // cancel the default network
await page.waitForFunction(() => !document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 20000 });
check('1 the start asks for the default depth weights', /outdoor_small/.test(first), first);

await page.dispatchEvent('#menu-btn', 'click');
await page.waitForFunction(() => document.getElementById('settings').classList.contains('show'));
await page.dispatchEvent('[data-group=scene][data-value=indoor]', 'click');
await page.dispatchEvent('[data-group=depthsize][data-value="3"]', 'click');
await page.waitForTimeout(3000);
const whileOpen = await dlg();
check('2 no file dialog while the settings window is open', whileOpen === '', whileOpen || 'none');
await page.dispatchEvent('#settings-close', 'click');
await page.waitForFunction(() => document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 60000 }).catch(() => {});
const after = await dlg();
check('3 closing the window asks for the indoor Base weights', /indoor_base/.test(after), after || 'no dialog');
await page.dispatchEvent('#md-close', 'click'); // cancelled: size and scene go back to the defaults
await page.waitForFunction(() => !document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 60000 }).catch(() => {}); // the default again
await page.dispatchEvent('#md-close', 'click');
await page.waitForTimeout(1500);
await page.dispatchEvent('[data-group=scene][data-value=indoor]', 'click'); // the window is closed: asks at once
await page.waitForFunction(() => document.getElementById('model-dlg').classList.contains('show'), null, { timeout: 60000 }).catch(() => {});
const closed = await dlg();
check('4 with the window closed a press asks at once', /indoor_small/.test(closed), closed || 'no dialog');
check('5 no page errors', errors.length === 0, errors.join(' | '));
await browser.close(); server.close();
console.log(results.every(Boolean) ? 'ALL PASSED' : 'SOME FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
