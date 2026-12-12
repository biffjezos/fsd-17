// The play button of the Quiet view sits in the middle of its pill (Biff's screenshot: it was about 26 px left of the middle).
//   node tools/check_quiet_player.mjs [outdir]
// Limit set before: at 390x844, 360x680, 820x360 and 820x280 the centre of #q-play is within 1 CSS px of the centre of #q-player, and
// every button and the pill are inside the screen, and the space left of the first button equals the space right of the last (5 buttons:
// stop, previous, PLAY, next, shuffle: Biff's second screenshot showed an empty slot on the right).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const out = process.argv[2] || '.';
fs.mkdirSync(out, { recursive: true });
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff' };
const server = http.createServer((q, r) => {
  const f = path.join(root, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, d) => { if (e) { r.statusCode = 404; r.end(); return; } r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream'); r.end(d); });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
let fails = 0;
for (const [w, h] of [[390, 844], [360, 680], [820, 360], [820, 280]]) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, serviceWorkers: 'block' });
  const page = await ctx.newPage();
  await page.goto('http://localhost:' + server.address().port + '/');
  await page.waitForFunction(() => document.body.classList.contains('ready'), null, { timeout: 60000 });
  await page.dispatchEvent('[data-group=view][data-value=quiet]', 'click');
  await page.waitForTimeout(500);
  const m = await page.evaluate(() => {
    const b = (id) => { const r = document.getElementById(id).getBoundingClientRect(); return { l: r.left, r: r.right, t: r.top, b: r.bottom, c: (r.left + r.right) / 2 }; };
    return { pill: b('q-player'), play: b('q-play'), btns: ['q-stop', 'q-prev', 'q-play', 'q-next', 'q-shuffle'].map(b), w: innerWidth, h: innerHeight };
  });
  const off = m.play.c - m.pill.c;
  const inside = [m.pill, ...m.btns].every((x) => x.l >= 0 && x.r <= m.w && x.t >= 0 && x.b <= m.h);
  const gapL = m.btns[0].l - m.pill.l, gapR = m.pill.r - m.btns[m.btns.length - 1].r;
  const symmetric = Math.abs(gapL - gapR) <= 1;
  const ok = Math.abs(off) <= 1 && inside && symmetric;
  if (!ok) fails++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${w}x${h}: play centre ${m.play.c.toFixed(1)}, pill centre ${m.pill.c.toFixed(1)}, offset ${off.toFixed(2)} px, inside the screen: ${inside}, gap left ${gapL.toFixed(1)} / right ${gapR.toFixed(1)} (symmetric: ${symmetric})`);
  await page.screenshot({ path: path.join(out, `quiet-${w}x${h}.png`) });
  await ctx.close();
}
console.log(fails ? `${fails} FAILED` : 'ALL PASSED');
await browser.close(); server.close();
process.exit(fails ? 1 : 0);
