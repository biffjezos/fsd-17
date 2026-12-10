// Runs the page's depth network (Rust, burn) on the frames of the ego-motion oracle clips and writes depthnet.f32 next to each clip.
//   node tools/dump_net_depth.mjs <dir made by DUMP=1 tools/make_walk_videos.py> [clip ...]
// SCENE=indoor uses the indoor networks (default outdoor).
// DSIZE=266 uses the Standard network (writes depthnet266.f32, 266 x 266 per frame).
// Output per clip: depthnet.f32 = n frames x 196 x 196 float32 metres (the network's own square input grid), for crates/core ego_oracle (NET=1).
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(path.join(process.env.NODE_PATH || '/opt/node22/lib/node_modules', 'playwright'));
const [dir, ...only] = process.argv.slice(2);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.css': 'text/css', '.woff2': 'font/woff2', '.u8': 'application/octet-stream' };
const server = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  const f = u.startsWith('/clips/') ? path.join(dir, u.slice(7)) : path.join(root, u === '/' ? 'index.html' : u);
  fs.readFile(f, (e, d) => {
    if (e) { r.statusCode = 404; r.end(); return; }
    r.setHeader('content-type', types[path.extname(f)] || 'application/octet-stream');
    r.end(d);
  });
});
await new Promise((ok) => server.listen(0, ok));
const browser = await chromium.launch();
const page = await (await browser.newContext()).newPage();
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
if (process.env.SCENE) await page.addInitScript((v) => localStorage.setItem('fsd-scene', v), process.env.SCENE); // indoor | outdoor
await page.goto('http://localhost:' + server.address().port + '/');
await page.waitForFunction(() => crossOriginIsolated, null, { timeout: 60000 }).catch(() => {});
await page.waitForFunction(() => document.getElementById('pc-out')?.textContent.startsWith('WebGPU in this browser'), null, { timeout: 60000 });
await page.waitForTimeout(1500);
console.log('isolated', await page.evaluate(() => crossOriginIsolated));
const dsize = process.env.DSIZE === '266' ? 266 : 196;
if (dsize === 266) await page.dispatchEvent('[data-group="depthsize"][data-value="1"]', 'click');
await page.dispatchEvent('#pc-load', 'click');
await page.waitForFunction(() => /Network loaded|Failed/.test(document.getElementById('pc-out').textContent), null, { timeout: 600000 });
const clips = fs.readdirSync(dir).filter((n) => fs.existsSync(path.join(dir, n, 'meta.json')) && (!only.length || only.includes(n)));
for (const name of clips) {
  const meta = JSON.parse(fs.readFileSync(path.join(dir, name, 'meta.json')));
  const t0 = Date.now();
  const b64 = await page.evaluate(async ({ name, meta }) => {
    const mod = await import(document.querySelector('script[type=module]') ? (self.crossOriginIsolated ? './pkg-mt/birdseye_perception.js' : './pkg-perception/birdseye_perception.js') : '');
    const buf = new Uint8Array(await (await fetch('/clips/' + name + '/gray.u8')).arrayBuffer());
    const fsz = meta.w * meta.h;
    const out = [];
    for (let i = 0; i < meta.n; i++) {
      const rgba = new Uint8Array(fsz * 4);
      for (let k = 0; k < fsz; k++) { const g = buf[i * fsz + k]; rgba[k * 4] = g; rgba[k * 4 + 1] = g; rgba[k * 4 + 2] = g; rgba[k * 4 + 3] = 255; }
      out.push(await mod.depth_dump(rgba, meta.w, meta.h));
    }
    const n = out[0].length;
    const all = new Float32Array(out.length * n);
    out.forEach((d, i) => all.set(d, i * n));
    let s = ''; const u8 = new Uint8Array(all.buffer);
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }, { name, meta });
  fs.writeFileSync(path.join(dir, name, dsize === 266 ? 'depthnet266.f32' : 'depthnet.f32'), Buffer.from(b64, 'base64'));
  console.log(name, meta.n, 'frames in', ((Date.now() - t0) / 1000).toFixed(0), 's');
}
await browser.close(); server.close();
