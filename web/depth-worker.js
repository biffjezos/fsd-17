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
      let note = '', bench = null;
      const opts = { graphOptimizationLevel: 'all' };
      const make = (eps) => ort.InferenceSession.create(m.bytes, { ...opts, executionProviders: eps });
      // m.ep: 'wasm' | 'webgpu' | 'auto' (race both on a dummy image once, keep the faster one)
      let ep = m.ep === 'wasm' ? 'wasm' : 'webgpu';
      const timeIt = async (s) => {
        const meta = s.inputMetadata, nm = s.inputNames[0], mm = Array.isArray(meta) ? meta[0] : meta?.[nm], sh = mm?.shape;
        const [h, wd] = sh && sh.length === 4 && sh[2] > 0 && sh[3] > 0 ? [sh[2], sh[3]] : [196, 266];
        const x = new ort.Tensor('float32', new Float32Array(3 * h * wd).fill(0.1), [1, 3, h, wd]);
        await s.run({ [nm]: x });                       // warm-up (shader / kernel compile)
        const t0 = performance.now();
        await s.run({ [nm]: x }); await s.run({ [nm]: x });
        return (performance.now() - t0) / 2;
      };
      try {
        if (ep === 'wasm') session = await make(['wasm']);
        else {
          session = await make(['webgpu', 'wasm']);
          if (m.ep === 'auto') {
            const tg = await timeIt(session);
            let cpu = null, tc = Infinity;
            try { cpu = await make(['wasm']); tc = await timeIt(cpu); } catch { /* cpu not usable */ }
            bench = { webgpu: Math.round(tg), wasm: Math.round(tc) };
            if (tc < tg && cpu) { try { await session.release(); } catch { /* ignore */ } session = cpu; ep = 'wasm'; }
            else if (cpu) { try { await cpu.release(); } catch { /* ignore */ } }
          }
        }
      } catch (err) {
        if (ep === 'wasm') throw err;
        ep = 'wasm';
        note = 'WebGPU failed: ' + String(err && err.message || err).slice(0, 120);
        session = await make(['wasm']);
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
      self.postMessage({ type: 'ready', ep, fixed, note, bench, threads: ort.env.wasm.numThreads });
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
