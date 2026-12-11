// A synthetic fixed patch set for tests that must not depend on a recorded ride: far colours, a near colour that is a gain and an offset
// of the far colour plus a little texture, and a mask; four training clips and one held-out clip (the newest). The file format is `Dataset::to_bytes` (crates/core/src/learn.rs).
//   node tools/make_patches.mjs <out.fsp> [count=150]
import fs from 'node:fs';
const [out, count = '150'] = process.argv.slice(2);
const P = 16, CH_IN = 6, n = P * P, N = Number(count);
let s = 12345;
const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
const each = 8 + (CH_IN + 4) * n;
const buf = Buffer.alloc(16 + N * each);
buf.write('FSDP', 0); buf.writeUInt32LE(1, 4); buf.writeInt32LE(4, 8); buf.writeUInt32LE(N, 12);
for (let i = 0; i < N; i++) {
  const at = 16 + i * each;
  const clip = i < N - 30 ? i % 4 : 4; // clips 0-3 train, the newest clip (4) is the held-out test set
  buf.writeInt32LE(clip * 16384 + (i % 15) * P, at); buf.writeInt32LE(Math.floor(i / 15) * P, at + 4);
  const base = [0.3 + 0.4 * rnd(), 0.3 + 0.4 * rnd(), 0.3 + 0.4 * rnd()];
  let o = at + 8;
  for (let c = 0; c < CH_IN; c++) for (let k = 0; k < n; k++) buf[o++] = Math.round(255 * (c < 3 ? base[c] + 0.1 * (rnd() - 0.5) : rnd()));
  const gain = [1.1, 0.95, 1.2], off = [0.03, 0.0, -0.05];
  for (let c = 0; c < 3; c++) for (let k = 0; k < n; k++) {
    const far = buf[at + 8 + c * n + k] / 255;
    buf[o++] = Math.round(255 * Math.min(1, Math.max(0, far * gain[c] + off[c] + 0.04 * (rnd() - 0.5))));
  }
  for (let k = 0; k < n; k++) buf[o++] = rnd() < 0.85 ? 1 : 0;
}
fs.writeFileSync(out, buf);
console.log('wrote', out, N, 'patches', buf.length, 'bytes');
