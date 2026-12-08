// Semantic segmentation (SegFormer-B0 trained on ADE20K, int8 ONNX, 4 MB) via onnxruntime-web.
// Tells the reconstruction which pixels are wall / floor / ceiling / door / window / painting (flattened as
// planes) and which are bed, furniture, curtains... (kept as detail). ManhattanSDF and PlanarGS use such a
// semantic prior for exactly this.
import { ORT_BASE } from './depth.js';

export const NO_CLASS = 255;
const SIZE = 512;

export class SegModel {
  constructor(engine) { this.engine = engine; this.lastMs = 0; }

  async load() {
    const url = new URL('./models/segformer_b0_ade_q.onnx', import.meta.url).href;
    const res = await fetch(url);
    if (!res.ok) throw new Error('segmentation model: ' + res.status);
    const bytes = new Uint8Array(await res.arrayBuffer());
    // same generic ORT worker as the depth network; the 4 MB model runs on the CPU and leaves the GPU to depth
    this.worker = new Worker(new URL('./depth-worker.js', import.meta.url), { type: 'module' });
    this.pending = new Map();
    this.nextId = 1;
    const ready = new Promise((resolve, reject) => {
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') resolve(m);
        else if (m.type === 'result' || (m.type === 'error' && m.id)) {
          const p = this.pending.get(m.id);
          this.pending.delete(m.id);
          if (p) (m.type === 'error' ? p.reject(new Error(m.message)) : p.resolve(m));
        } else if (m.type === 'error') reject(new Error(m.message));
      };
      this.worker.onerror = (e) => reject(new Error('segmentation worker: ' + (e.message || 'failed to start')));
    });
    this.worker.postMessage({ type: 'init', bytes, webgpu: false, ortBase: ORT_BASE, threads: Math.min(navigator.hardwareConcurrency || 1, 4) });
    await ready;
    return this;
  }

  /** rgba (w×h) → Uint8Array of ADE20K class ids, dw×dh (nearest-neighbour from the network's output). */
  async run(rgba, w, h, dw, dh) {
    const t0 = performance.now();
    const input = this.engine.preprocess(rgba, w, h, SIZE, SIZE);
    const id = this.nextId++;
    const res = await new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: 'run', id, input, dims: [1, 3, SIZE, SIZE] }, [input.buffer]);
    });
    const [, nc, lh, lw] = res.dims;
    const L = res.data, plane = lw * lh;
    const lab = new Uint8Array(plane);
    for (let i = 0; i < plane; i++) {
      let best = 0, bv = L[i];
      for (let c = 1; c < nc; c++) { const v = L[c * plane + i]; if (v > bv) { bv = v; best = c; } }
      lab[i] = best;
    }
    const out = new Uint8Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      const sy = Math.min(lh - 1, Math.floor((y + 0.5) * lh / dh));
      for (let x = 0; x < dw; x++) out[y * dw + x] = lab[sy * lw + Math.min(lw - 1, Math.floor((x + 0.5) * lw / dw))];
    }
    this.lastMs = performance.now() - t0;
    return out;
  }

  dispose() { this.worker?.terminate(); }
}
