// MobileSAM (Segment Anything, ViT-Tiny image encoder) in its own worker: encode a picture once, then answer many point prompts.
let ort = null, enc = null, dec = null, emb = null;
self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      ort = await import(/* webpackIgnore: true */ m.ortBase + 'ort.webgpu.bundle.min.mjs');
      ort.env.wasm.wasmPaths = m.ortBase;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? m.threads : 1;
      const opts = { graphOptimizationLevel: 'all', executionProviders: ['wasm'] };
      enc = await ort.InferenceSession.create(m.enc, opts);
      dec = await ort.InferenceSession.create(m.dec, opts);
      self.postMessage({ type: 'ready' });
    } else if (m.type === 'encode') {
      // rgba (w×h) → the longest side 1024 px, as the network expects (colours 0..255, HWC; it normalises and pads itself)
      const s = 1024 / Math.max(m.w, m.h), nw = Math.round(m.w * s), nh = Math.round(m.h * s);
      const src = new OffscreenCanvas(m.w, m.h); src.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(m.rgba.buffer, m.rgba.byteOffset, m.rgba.length), m.w, m.h), 0, 0);
      const dst = new OffscreenCanvas(nw, nh); const c = dst.getContext('2d'); c.imageSmoothingQuality = 'high'; c.drawImage(src, 0, 0, nw, nh);
      const px = c.getImageData(0, 0, nw, nh).data, f = new Float32Array(nw * nh * 3);
      for (let i = 0, j = 0; i < px.length; i += 4) { f[j++] = px[i]; f[j++] = px[i + 1]; f[j++] = px[i + 2]; }
      const t0 = performance.now();
      if (emb) emb.dispose?.();
      emb = (await enc.run({ input_image: new ort.Tensor('float32', f, [nh, nw, 3]) })).image_embeddings;
      emb.size = { w: m.w, h: m.h, nw, nh };
      self.postMessage({ type: 'encoded', id: m.id, ms: performance.now() - t0 });
    } else if (m.type === 'prompt') {
      // m.points: [[x, y] in picture px], one mask each; masks come back at m.dw × m.dh
      const { w, h } = emb.size, sc = 1024 / Math.max(w, h), out = [];
      for (const [x, y] of m.points) {
        const r = await dec.run({
          image_embeddings: emb,
          point_coords: new ort.Tensor('float32', Float32Array.from([x * sc, y * sc, 0, 0]), [1, 2, 2]),
          point_labels: new ort.Tensor('float32', Float32Array.from([1, -1]), [1, 2]),
          mask_input: new ort.Tensor('float32', new Float32Array(256 * 256), [1, 1, 256, 256]),
          has_mask_input: new ort.Tensor('float32', Float32Array.from([0]), [1]),
          orig_im_size: new ort.Tensor('float32', Float32Array.from([m.dh, m.dw]), [2]),
        });
        const d = r.masks.data, mask = new Uint8Array(m.dw * m.dh);
        for (let i = 0; i < mask.length; i++) mask[i] = d[i] > 0 ? 1 : 0;
        out.push({ mask, iou: r.iou_predictions.data[0] });
      }
      self.postMessage({ type: 'masks', id: m.id, out }, out.map((o) => o.mask.buffer));
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
  }
};
