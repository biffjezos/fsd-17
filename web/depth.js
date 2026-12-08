// Monocular depth network (Depth Anything V2 Small, ONNX) via onnxruntime-web.
// Metric depth (metres) per pixel.

const ORT_VERSION = '1.31.1';
export const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
// Metric (real metres) indoor variant. UNOFFICIAL ONNX conversion, unverified: override via localStorage p:metricModel
// or load your own .onnx file with the "Load model" button.
// Default: re-exported at a small fixed input size (much faster than the original 518x518), hosted next to the app.
// metricModel (developer override, localStorage p:metricModel) replaces the file.
// Input sizes exported per environment (fp16 weights, fixed shape): smaller = faster on slow phones.
export const SIZES = { indoor: [266, 196, 140], outdoor: [266, 196] };
/** Nearest available size at or below `want` (or the smallest one). */
export const sizeFor = (env, want) => { const l = SIZES[env]; return l.find((s) => s <= want) || l[l.length - 1]; };
export const metricUrl = (env, size) => {
  const s = sizeFor(env, size || 266);
  return new URL(`./models/metric_${env}_${s}.onnx`, import.meta.url).href;
};
export const slotOf = (kind, env) => (kind === 'metric' ? `metric-${env}` : kind);   // where a user-loaded file is stored

export class DepthModel {
  /**
   * @param {object} opt
   *   modelUrl  override model URL (e.g. a locally hosted copy)
   *   longSide  network input long side in px (multiple of 14). 266 ≈ fast, 518 = native.
   */
  constructor(engine, opt = {}) {
    this.engine = engine;
    this.longSide = opt.longSide || 266;
    this.size = opt.size || 266;               // metric models: which exported input size to download
    this.kind = 'metric';
    this.env = opt.env || 'indoor';             // 'indoor' | 'outdoor'
    this.modelUrl = opt.modelUrl || null;
    this.session = null;
    this.ep = null;
    this.lastMs = 0;
  }

  async load(onProgress = () => {}, onStage = () => {}) {
    const hasWebGPU = !!navigator.gpu && !!(await navigator.gpu.requestAdapter().catch(() => null));
    const url = this.modelUrl || metricUrl(this.env, this.size);
    // a model loaded from a file takes priority over downloading
    const local = await readLocalModel(slotOf(this.kind, this.env));
    if (local) onStage('file', local.length / 1e6);
    const bytes = local || (await fetchCached(url, onProgress));
    this.source = local ? 'file' : 'download';
    this.mb = bytes.length / 1e6;
    onStage('compile', this.mb, hasWebGPU);
    // the network runs in its own worker thread so a slow model never freezes the page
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
      this.worker.onerror = (e) => reject(new Error('depth worker: ' + (e.message || 'failed to start')));
    });
    // which backend is faster on this phone is measured once (on a dummy image), then remembered per model
    const key = `birdseye-ep:${this.size}:${navigator.hardwareConcurrency || 0}:${crossOriginIsolated ? 1 : 0}:${bytes.length}`;
    const forced = (() => { try { const c = localStorage.getItem('compute'); return c === 'webgpu' || c === 'wasm' ? c : null; } catch { return null; } })();
    // the speed test holds two copies of the model: on a low-memory device with a big model do not race, use the CPU
    const tight = (navigator.deviceMemory || 4) <= 2 && bytes.length > 60e6;
    let want = !hasWebGPU || (tight && !forced) ? 'wasm' : forced || localStorage.getItem(key) || 'auto';
    if (!hasWebGPU || want === 'wasm' || want === 'webgpu') { /* decided */ } else want = 'auto';
    this.worker.postMessage({ type: 'init', bytes, ep: want, ortBase: ORT_BASE, threads: Math.min(navigator.hardwareConcurrency || 1, 4) });
    const info = await ready;
    this.ep = info.ep;
    this.bench = info.bench;
    if (info.bench) { try { localStorage.setItem(key, info.ep); } catch { /* private mode */ } }
    this.fixed = info.fixed;
    this.note = info.note || (info.bench ? `speed test: WebGPU ${info.bench.webgpu} ms vs CPU ${info.bench.wasm} ms per frame → ${info.ep}` : '') || (hasWebGPU ? '' : 'no WebGPU adapter in this browser');
    this.threads = info.threads;
    return this;
  }

  /** Network input size for an image of w×h (aspect preserved, multiples of 14). */
  inputSize(w, h) {
    const s = this.longSide / Math.max(w, h);
    const r14 = (v) => Math.max(14, Math.round(v * s / 14) * 14);
    return [r14(w), r14(h)];
  }

  /** rgba Uint8Array (w×h) → { disp: Float32Array, w, h } */
  async run(rgba, w, h) {
    const t0 = performance.now();
    const [mw, mh] = this.fixed || this.inputSize(w, h);
    const input = this.engine.preprocess(rgba, w, h, mw, mh);      // Rust
    const id = this.nextId++;
    const res = await new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: 'run', id, input, dims: [1, 3, mh, mw] }, [input.buffer]);
    });
    const dims = res.dims;
    const oh = dims[dims.length - 2], ow = dims[dims.length - 1];
    this.lastMs = performance.now() - t0;
    return { disp: res.data, w: ow, h: oh };
  }
}

/** Download once, then serve from the Cache API (models are tens of MB). */
export async function fetchCached(url, onProgress) {
  let cache = null;
  try { cache = await caches.open('birdseye-models-v1'); } catch { /* not available */ }
  let res = cache && (await cache.match(url));
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`model download failed: ${res.status} ${url}`);
    const total = +res.headers.get('content-length') || 0;
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      onProgress(got, total);
    }
    const blob = new Blob(chunks);
    if (cache) { try { await cache.put(url, new Response(blob)); } catch { /* quota */ } }
    return new Uint8Array(await blob.arrayBuffer());
  }
  return new Uint8Array(await res.arrayBuffer());
}

// ---- save / load the model to / from a file ----
const CACHE = 'birdseye-models-v1';
const localKey = (kind) => new URL(`./local-model-${kind}.onnx`, location.href).href; // Cache API needs an http(s) key

async function readLocalModel(kind) {
  try {
    const res = await (await caches.open(CACHE)).match(localKey(kind));
    return res ? new Uint8Array(await res.arrayBuffer()) : null;
  } catch { return null; }
}

/** Download the cached model as a .onnx file. Returns false if nothing is cached yet. */
export async function saveModelToFile(kind, env) {
  const cache = await caches.open(CACHE);
  let res = await cache.match(localKey(slotOf(kind, env)));
  if (!res) {
    const want = (u) => u.includes(`/models/metric_${env}_`);
    for (const req of await cache.keys()) { if (want(req.url)) { res = await cache.match(req); break; } }
  }
  if (!res) return false;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(await res.blob());
  a.download = `depth-anything-v2-metric-${env}-small.onnx`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  return true;
}

/** Store a user-picked .onnx file; it is used instead of downloading. */
export async function loadModelFromFile(file, slot) {
  // the file name says which model it is; otherwise it goes into the slot currently selected
  const n = file.name.toLowerCase();
  if (n.includes('outdoor')) slot = 'metric-outdoor';
  else if (n.includes('metric') || n.includes('indoor')) slot = 'metric-indoor';
  const cache = await caches.open(CACHE);
  await cache.put(localKey(slot), new Response(file));
  return slot;
}

/** Forget every downloaded / loaded model (use if the wrong file got stored). */
export async function resetModels() {
  try { return await caches.delete(CACHE); } catch { return false; }
}
