// Object masks with MobileSAM (Segment Anything). SegFormer says "this region is bed"; its borders are blurry and it does not
// separate neighbours. For every sizeable object region SAM is prompted with one point inside it and returns the crisp outline of
// that one object; the pixels of the outline then all take the region's class. Walls/floors keep SegFormer's labels.
import { ORT_BASE, fetchCached } from './depth.js';

const STRUCTURAL = new Set([0, 1, 3, 5, 8, 14, 22]);       // same list as flatten::structural_class
const MOVING = new Set([12, 126]);                          // people, animals: ignored by the depth step
const MIN_AREA = 0.012, MAX_OBJECTS = 8;

export class SamModel {
  constructor() { this.lastMs = 0; this.mb = 0; this.nextId = 1; this.pending = new Map(); }

  async load(onProgress = () => {}) {
    const [enc, dec] = await Promise.all(['mobile_sam_encoder.onnx', 'mobile_sam_decoder.onnx'].map((f) => fetchCached(new URL('./models/' + f, import.meta.url).href, onProgress)));
    this.mb = (enc.length + dec.length) / 1e6;
    this.worker = new Worker(new URL('./sam-worker.js', import.meta.url), { type: 'module' });
    const ready = new Promise((resolve, reject) => {
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') resolve(m);
        else if (m.id && this.pending.has(m.id)) { const p = this.pending.get(m.id); this.pending.delete(m.id); (m.type === 'error' ? p.reject(new Error(m.message)) : p.resolve(m)); }
        else if (m.type === 'error') reject(new Error(m.message));
      };
      this.worker.onerror = (e) => reject(new Error('SAM worker: ' + (e.message || 'failed to start')));
    });
    this.worker.postMessage({ type: 'init', enc, dec, ortBase: ORT_BASE, threads: Math.min(navigator.hardwareConcurrency || 1, 4) });
    await ready;
    return this;
  }

  call(msg, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => { this.pending.set(id, { resolve, reject }); this.worker.postMessage({ ...msg, id }, transfer); });
  }

  /**
   * rgba (w×h, the bigger picture) + SegFormer labels (dw×dh) → labels with crisp object outlines (new array) and the object count.
   * Objects: connected regions of one non-structural class covering ≥ 1.2 % of the picture, the 8 largest.
   */
  async refine(rgba, w, h, labels, dw, dh) {
    const t0 = performance.now();
    const regions = objectRegions(labels, dw, dh);
    if (!regions.length) return { labels, objects: 0 };
    await this.call({ type: 'encode', rgba: rgba.slice(), w, h });
    const { out } = await this.call({ type: 'prompt', points: regions.map((r) => [(r.px + 0.5) * w / dw, (r.py + 0.5) * h / dh]), dw, dh });
    const res = labels.slice(), taken = new Uint8Array(dw * dh);
    const order = out.map((o, i) => i).sort((a, b) => out[b].iou - out[a].iou);
    let n = 0;
    for (const i of order) {
      const { mask, iou } = out[i], r = regions[i];
      let area = 0; for (let k = 0; k < mask.length; k++) area += mask[k];
      // runaway masks (a whole wall behind the object) and tiny ones are not trusted
      if (iou < 0.8 || area < 0.6 * r.area || area > 3 * r.area) continue;
      for (let k = 0; k < mask.length; k++) if (mask[k] && !taken[k]) { taken[k] = 1; res[k] = r.cls; }
      n++;
    }
    this.lastMs = performance.now() - t0;
    return { labels: res, objects: n };
  }

  dispose() { this.worker?.terminate(); }
}

/** Connected (4-neighbour) regions of every non-structural class: {cls, area, px, py} with (px, py) the pixel deepest inside. */
export function objectRegions(labels, dw, dh) {
  const seen = new Uint8Array(dw * dh), regions = [], minArea = Math.max(8, MIN_AREA * dw * dh);
  const stack = [];
  for (let s = 0; s < labels.length; s++) {
    const cls = labels[s];
    if (seen[s] || STRUCTURAL.has(cls) || MOVING.has(cls) || cls === 255) continue;
    const pix = [];
    stack.push(s); seen[s] = 1;
    while (stack.length) {
      const i = stack.pop(); pix.push(i);
      const x = i % dw, y = (i / dw) | 0;
      if (x > 0 && !seen[i - 1] && labels[i - 1] === cls) { seen[i - 1] = 1; stack.push(i - 1); }
      if (x < dw - 1 && !seen[i + 1] && labels[i + 1] === cls) { seen[i + 1] = 1; stack.push(i + 1); }
      if (y > 0 && !seen[i - dw] && labels[i - dw] === cls) { seen[i - dw] = 1; stack.push(i - dw); }
      if (y < dh - 1 && !seen[i + dw] && labels[i + dw] === cls) { seen[i + dw] = 1; stack.push(i + dw); }
    }
    if (pix.length < minArea) continue;
    // pixel deepest inside: chamfer distance to the region's border inside its own pixel set
    const d = new Map(); for (const i of pix) d.set(i, 1e9);
    const inReg = (i) => d.has(i);
    for (const i of pix) { const x = i % dw, y = (i / dw) | 0; if (x === 0 || y === 0 || x === dw - 1 || y === dh - 1 || !inReg(i - 1) || !inReg(i + 1) || !inReg(i - dw) || !inReg(i + dw)) d.set(i, 0); }
    for (let pass = 0; pass < 2; pass++) {
      const seq = pass ? pix.slice().reverse() : pix.slice().sort((a, b) => a - b);
      if (pass) seq.sort((a, b) => b - a);
      for (const i of seq) {
        let v = d.get(i);
        for (const j of [i - 1, i + 1, i - dw, i + dw]) if (inReg(j)) v = Math.min(v, d.get(j) + 1);
        d.set(i, v);
      }
    }
    let best = pix[0], bv = -1; for (const i of pix) if (d.get(i) > bv) { bv = d.get(i); best = i; }
    regions.push({ cls, area: pix.length, px: best % dw, py: (best / dw) | 0 });
  }
  return regions.sort((a, b) => b.area - a.area).slice(0, MAX_OBJECTS);
}
