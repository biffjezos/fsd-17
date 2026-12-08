// Keyframe selection. Everything works on small grey copies and is independent of the scene's content:
//  - blur:   how much edge energy a frame loses when it is blurred once more (a frame that is already blurry loses little),
//            so a plain white wall is not mistaken for a blurry frame the way a Laplacian variance would
//  - change: mean difference of exposure-normalised 48x36 thumbnails, a cheap stand-in for parallax
// Footage: scan the whole video densely, then choose keyframes by change, taking the sharpest frame of each stretch.

const TW = 48, TH = 36;

function grey(rgba, w, h) {
  const g = new Float32Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = 0.3 * rgba[j] + 0.59 * rgba[j + 1] + 0.11 * rgba[j + 2];
  return g;
}
function blur3(g, w, h) {
  const t = new Float32Array(g.length), o = new Float32Array(g.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; t[i] = (g[y * w + Math.max(0, x - 1)] + g[i] + g[y * w + Math.min(w - 1, x + 1)]) / 3; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; o[i] = (t[Math.max(0, y - 1) * w + x] + t[i] + t[Math.min(h - 1, y + 1) * w + x]) / 3; }
  return o;
}
function meanGrad(g, w, h) {
  let s = 0, n = 0;
  for (let y = 1; y < h - 1; y += 2) for (let x = 1; x < w - 1; x += 2) { const i = y * w + x; s += Math.abs(g[i + 1] - g[i - 1]) + Math.abs(g[i + w] - g[i - w]); n++; }
  return s / Math.max(1, n);
}

/** r in (0, 1]: low = sharp, near 1 = blurry. tex = edge energy (low = plain surface, r then means little). */
export function quality({ rgba, w, h }) {
  const g = grey(rgba, w, h);
  const g1 = meanGrad(g, w, h), g2 = meanGrad(blur3(blur3(g, w, h), w, h), w, h);
  return { r: g1 > 0.5 ? Math.min(1, g2 / g1) : 0.5, tex: g1 };
}

/** Exposure-normalised thumbnail. */
export function thumb({ rgba, w, h }) {
  const t = new Float32Array(TW * TH), c = new Float32Array(TW * TH);
  for (let y = 0; y < h; y++) {
    const ty = Math.min(TH - 1, (y * TH / h) | 0);
    for (let x = 0; x < w; x++) {
      const tx = Math.min(TW - 1, (x * TW / w) | 0), j = (y * w + x) * 4, k = ty * TW + tx;
      t[k] += 0.3 * rgba[j] + 0.59 * rgba[j + 1] + 0.11 * rgba[j + 2]; c[k]++;
    }
  }
  let m = 0;
  for (let k = 0; k < t.length; k++) { t[k] /= Math.max(1, c[k]); m += t[k]; }
  m /= t.length;
  let v = 0;
  for (let k = 0; k < t.length; k++) { t[k] -= m; v += t[k] * t[k]; }
  const sd = Math.sqrt(v / t.length) || 1;
  for (let k = 0; k < t.length; k++) t[k] /= sd;
  return t;
}
export function change(a, b) {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += Math.abs(a[k] - b[k]);
  return s / a.length;
}

const R_MAX = 0.85;      // blurrier than this is never a keyframe

/** Keyframes for one change threshold T. cands: [{ t, r, th }] in time order. Returns indices. */
function pick(cands, T, maxGap) {
  const keys = [];
  let pool = [], lastTh = null, lastT = -1e9;
  const best = () => pool.reduce((b, i) => (cands[i].r < cands[b].r ? i : b), pool[0]);
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i], ok = c.r <= R_MAX;
    const m = lastTh ? change(c.th, lastTh) : T;
    if (ok && m >= 0.5 * T) pool.push(i);
    if (pool.length && (m >= T || c.t - lastT >= maxGap || i === cands.length - 1) && (lastTh === null || m >= 0.5 * T)) {
      const b = best(); keys.push(b); lastTh = cands[b].th; lastT = cands[b].t;
      pool = pool.filter((j) => j > b);
    }
  }
  return keys;
}

/** At most maxN keyframes: the change threshold grows until few enough remain. */
export function selectKeyframes(cands, maxN, { change0 = 0.3, maxGap = 1.0 } = {}) {
  let T = change0, keys = pick(cands, T, maxGap);
  while (keys.length > maxN && T < 20) { T *= 1.15; keys = pick(cands, T, maxGap); }
  return { keys, T };
}
