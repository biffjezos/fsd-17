// Main-thread handle of the Reconstruction that lives in `sfm-worker.js`. Same method names as the wasm class; the slow ones
// (`estimate_fov`, `solve`, `expire_mask`) return promises, the poses of the last solve are cached so `pose(i)` stays synchronous.
export class RemoteRec {
  constructor(fovY) {
    this.w = new Worker(new URL('./sfm-worker.js', import.meta.url), { type: 'module' });
    this.pending = new Map(); this.nextId = 1; this.n = 0; this.cache = null;
    this.fovDone = false; this.fovLock = 0; this.placedFrac = 0;
    this.w.onmessage = (e) => {
      const p = this.pending.get(e.data.id);
      if (!p) return;
      this.pending.delete(e.data.id);
      e.data.error ? p.reject(new Error('solver: ' + e.data.error)) : p.resolve(e.data);
    };
    this.w.onerror = (e) => { for (const p of this.pending.values()) p.reject(new Error('solver crashed: ' + e.message)); this.pending.clear(); };
    this.w.postMessage({ type: 'new', fovY });
  }
  ask(msg) { if (this.dead) return Promise.reject(new Error('solver released')); return new Promise((resolve, reject) => { const id = this.nextId++; this.pending.set(id, { resolve, reject }); this.w.postMessage({ ...msg, id }); }); }
  add_frame(rgba, w, h, depth, dw, dh) { this.w.postMessage({ type: 'add', rgba, w, h, depth, dw, dh }); this.cache = null; return ++this.n; }
  set_gyro(i, m) { this.w.postMessage({ type: 'gyro', i, m }); }
  set_quarantine(px) { this.w.postMessage({ type: 'quar', px }); }
  retain(mask) { this.w.postMessage({ type: 'retain', mask }); this.n = mask.reduce((a, k) => a + (k ? 1 : 0), 0); this.cache = null; }
  async expire_mask(times, maxAge, maxRadius, cap) { return (await this.ask({ type: 'expire', times, maxAge, maxRadius, cap })).mask; }
  async estimate_fov(cands) { this.cache = null; return (await this.ask({ type: 'fov', cands })).fy; }
  async solve() {
    this.cache = await this.ask({ type: 'solve', n: this.n });
    return this.cache.reg;
  }
  log() { return this.cache?.log ?? ''; }
  pose(i) { return this.cache?.poses[i] ?? new Float32Array(0); }
  scale(i) { return this.cache?.scales[i] ?? 1; }
  error(i) { return this.cache?.errs[i] ?? 0; }
  dispose() { this.dead = true; this.w.postMessage({ type: 'dispose' }); }
}
