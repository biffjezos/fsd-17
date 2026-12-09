// Owns the Reconstruction (feature matching, camera solve, bundle adjustment) in its own wasm instance, so the minute-long
// solve never blocks the page: the 3D view and the buttons stay alive. Messages arrive in order; `dispose` closes the worker
// after everything before it (a solve in flight finishes first).
import init, { Reconstruction } from './pkg/birdseye.js';

const ready = init();
let rec = null;

self.onmessage = async (e) => {
  await ready;
  const m = e.data;
  try {
    switch (m.type) {
      case 'new': rec = new Reconstruction(m.fovY); break;
      case 'add': rec.add_frame(m.rgba, m.w, m.h, m.depth, m.dw, m.dh); break;
      case 'gyro': rec.set_gyro(m.i, m.m); break;
      case 'quar': rec.set_quarantine(m.px); break;
      case 'retain': rec.retain(m.mask); break;
      case 'expire': self.postMessage({ id: m.id, mask: rec.expire_mask(m.times, m.maxAge, m.maxRadius, m.cap) }); break;
      case 'fov': self.postMessage({ id: m.id, fy: rec.estimate_fov(m.cands) }); break;
      case 'solve': {
        const reg = rec.solve(), poses = [], scales = [], errs = [];
        for (let i = 0; i < m.n; i++) { poses.push(rec.pose(i)); scales.push(rec.scale(i)); errs.push(rec.error(i)); }
        self.postMessage({ id: m.id, reg, log: rec.log(), poses, scales, errs });
        break;
      }
      case 'dispose': if (rec) rec.free(); rec = null; self.close(); break;
    }
  } catch (err) {
    self.postMessage({ id: m.id, error: String(err && err.message || err) });
  }
};
