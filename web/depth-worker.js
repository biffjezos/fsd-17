// Runs the depth network off the main thread so the page (and 3D view) never freezes.
let ort = null, session = null, inputName = null, outputName = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      ort = await import(/* webpackIgnore: true */ m.ortBase + 'ort.webgpu.bundle.min.mjs');
      ort.env.wasm.wasmPaths = m.ortBase;
      // several CPU threads need cross-origin isolation (see ?threads=1)
      ort.env.wasm.numThreads = self.crossOriginIsolated ? m.threads : 1;
      let note = '';
      const opts = { graphOptimizationLevel: 'all' };
      let ep = m.webgpu ? 'webgpu' : 'wasm';
      try {
        session = await ort.InferenceSession.create(m.bytes, { ...opts, executionProviders: m.webgpu ? ['webgpu', 'wasm'] : ['wasm'] });
      } catch (err) {
        if (!m.webgpu) throw err;
        ep = 'wasm';
        note = 'WebGPU failed: ' + String(err && err.message || err).slice(0, 120);
        session = await ort.InferenceSession.create(m.bytes, { ...opts, executionProviders: ['wasm'] });
      }
      inputName = session.inputNames[0];
      outputName = session.outputNames[0];
      let fixed = null;
      try {
        const meta = session.inputMetadata;
        const mm = Array.isArray(meta) ? meta[0] : meta?.[inputName];
        const s = mm?.shape;
        if (s && s.length === 4 && typeof s[2] === 'number' && typeof s[3] === 'number' && s[2] > 0 && s[3] > 0) fixed = [s[3], s[2]];
      } catch { /* dynamic size */ }
      self.postMessage({ type: 'ready', ep, fixed, note, threads: ort.env.wasm.numThreads });
    } else if (m.type === 'run') {
      const tensor = new ort.Tensor('float32', m.input, m.dims);
      const out = await session.run({ [inputName]: tensor });
      const t = out[outputName];
      const data = t.data instanceof Float32Array ? t.data : Float32Array.from(t.data);
      self.postMessage({ type: 'result', id: m.id, data, dims: t.dims }, [data.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
  }
};
