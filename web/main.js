import { BUILD } from './version.js';
import init, { Engine, Reconstruction, Scanner, build_mesh } from './pkg/birdseye.js';
import { SplatRenderer, MeshRenderer, DroneCam } from './renderer.js';
import { SamModel } from './sam.js';
import { SegModel } from './seg.js';
import { pickKeyframes, OVERLAP } from './frames.js';
import { DepthModel, saveModelToFile, loadModelFromFile, resetModels, slotOf, sizeFor } from './depth.js';

// ---------- setup ----------
// The service worker caches the app (offline start). There are no URL parameters: every setting is a button in the menu
// (stored in localStorage); `params.get(name)` reads an optional developer override stored under 'p:<name>' there.
if ('serviceWorker' in navigator) navigator.serviceWorker.register('./coi-sw.js').catch(() => {});
const $ = (id) => document.getElementById(id);
const params = { get: (k) => { try { return localStorage.getItem('p:' + k); } catch { return null; } } };
const wasm = await init();
const engine = new Engine();

const canvas = $('gl');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: true });
if (!gl) { $('status').textContent = 'WebGL2 not available'; throw new Error('no webgl2'); }
const renderer = new SplatRenderer(gl);
renderer.mesh = new MeshRenderer(gl);
renderer.planes = new MeshRenderer(gl, 64);   // textured flat surfaces
const drone = new DroneCam();
drone.attach(canvas);
drone.attach($('overlay'));
drone.onModeChange = () => updateButtons();

const store = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };
const saved = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
const IDLE_LEVELS = [{ step: 2, tex: 64, stride: 3 }, { step: 1, tex: 100, stride: 3 }, { step: 1, tex: 100, stride: 2 }, { step: 1, tex: 100, stride: 1 }];   // idle refinement: more frames, more real-pixel views
const state = {
  mode: 'idle',            // idle | live
  cam: null,               // { pose, pos }
  trail: [],
  dirty: false,
  fps: 0, lastT: 0,
  inferMs: 0,
  starting: false, lastDraw: 0,
  refine: (saved('refine') || '1') !== '0',
  sam: saved('sam') === '1',                // crisp object outlines from MobileSAM (Objects button)
  work: 0, idleLevel: 0, idleBusy: false,   // idle refinement (see idleTick)
  tex: (saved('tex') || '1') !== '0',   // textured (real colours) or geometry only
  source: saved('source') || 'camera',   // camera | file
  env: params.get('env') || saved('env') || 'indoor',   // indoor | outdoor (metric depth models)
  show: saved('show') || 'planes',
  detail: +(saved('detail') || 196),                              // depth network input size: 140 fast | 196 | 266 detailed
  compute: saved('compute') || 'auto',                             // auto (speed test) | webgpu | wasm (CPU)                 // planes | boxes | splats | mesh | points
  size: 196,
  fovAuto: !saved('fov'),                                      // estimated by the solver unless chosen by hand
  fov: +(saved('fov') || 67),      // field of view along the long image side, degrees
  orient: saved('orient') || 'auto',   // auto | portrait | landscape
  fuseInfo: '',
  planes: +(params.get('planes') || 16), cell: +(params.get('cell') || 0.05),   // splat view: planes searched, size of a flattened cell (m)
};

// ---------- scene views ----------
let boundsAt = 0;
/** Robust bounding box of the map (2nd..98th percentile per axis, so a few stray points don't count). */
function updateBounds(pos, n) {
  const now = performance.now();
  if (now - boundsAt < 700 || n < 50) return;
  boundsAt = now;
  const step = Math.max(1, Math.floor(n / 4000)), xs = [], ys = [], zs = [];
  for (let i = 0; i < n; i += step) { xs.push(pos[i * 4]); ys.push(pos[i * 4 + 1]); zs.push(pos[i * 4 + 2]); }
  const q = (a, f) => { a.sort((x, y) => x - y); return a[Math.min(a.length - 1, Math.floor(a.length * f))]; };
  const lo = [q(xs, 0.02), q(ys, 0.02), q(zs, 0.02)], hi = [q(xs, 0.98), q(ys, 0.98), q(zs, 0.98)];
  drone.scene = {
    center: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2],
    size: Math.max(hi[0] - lo[0], hi[2] - lo[2], (hi[1] - lo[1]) * 1.5),
  };
}

function syncMap() {
  const n = engine.count();
  if (n === 0) { renderer.upload(new Float32Array(0), new Uint8Array(0), 0); return; }
  // zero-copy views into WASM memory (re-created each time: memory may grow)
  const pos = new Float32Array(wasm.memory.buffer, engine.pos_ptr(), n * 4);
  const col = new Uint8Array(wasm.memory.buffer, engine.col_ptr(), n * 4);
  renderer.upload(pos, col, n);
  updateBounds(pos, n);
  state.dirty = false;
}

let gaussN = -1, gaussAt = 0;
function uploadSplats(sp) {
  const m = sp.length / 11;
  const pos = new Float32Array(m * 4), nrm = new Float32Array(m * 3), col = new Uint8Array(m * 4);
  for (let i = 0; i < m; i++) {
    const o = i * 11;
    pos.set(sp.subarray(o, o + 4), i * 4); nrm.set(sp.subarray(o + 4, o + 7), i * 3);
    col[i * 4] = sp[o + 7]; col[i * 4 + 1] = sp[o + 8]; col[i * 4 + 2] = sp[o + 9]; col[i * 4 + 3] = sp[o + 10];
  }
  renderer.uploadGauss(pos, nrm, col, m);
  return m;
}
/** Gaussian splats: normals, flat surfaces (ceiling, floor, walls) flattened and merged, then uploaded. At most every 1.5 s. */
function syncGauss() {
  const n = engine.count(), now = performance.now();
  if (n === gaussN || now - gaussAt < 1500) return;
  gaussN = n; gaussAt = now;
  try {
    const m = uploadSplats(engine.splats(state.planes, state.cell));
    state.gaussInfo = `${m.toLocaleString()} splats from ${n.toLocaleString()} points`;
  } catch (e) { $('status').textContent = 'Splat view failed: ' + e.message; }
}

let planeN = -1, planeAt = 0;
const QUAD_IDX = Uint32Array.from([0, 1, 2, 0, 2, 3]);
/** Textured planes: every flat surface is one textured rectangle; the points that are on no plane stay points. At most every 2 s. */
function syncPlanes() {
  const n = engine.count(), now = performance.now();
  if (n === planeN || now - planeAt < 2000) return;
  planeN = n; planeAt = now;
  try {
    const k = engine.plane_textures(state.planes, state.cell);
    renderer.planes.clear();
    for (let i = 0; i < k; i++) {
      const q = engine.plane_quad(i);
      const verts = Float32Array.from([q[0], q[1], q[2], 0, 0, q[3], q[4], q[5], 1, 0, q[6], q[7], q[8], 1, 1, q[9], q[10], q[11], 0, 1]);
      renderer.planes.add(verts, QUAD_IDX, engine.plane_rgba(i), q[12], q[13], IDENTITY, 0, 0, { keepAll: true });
    }
    if (state.show === 'boxes') {
      // objects as boxes (bed, table, chair, tv ...): 5 faces each, painted from the real frames
      const kb = engine.box_textures(state.cell);
      for (let i = 0; i < kb; i++) {
        const q = engine.box_quad(i);
        const verts = Float32Array.from([q[0], q[1], q[2], 0, 0, q[3], q[4], q[5], 1, 0, q[6], q[7], q[8], 1, 1, q[9], q[10], q[11], 0, 1]);
        renderer.planes.add(verts, QUAD_IDX, engine.box_rgba(i), q[12], q[13], IDENTITY, 0, 0, { keepAll: true });
      }
      const names = { 7: 'bed', 10: 'cabinet', 15: 'table', 19: 'chair', 23: 'sofa', 30: 'armchair', 33: 'desk', 35: 'wardrobe', 36: 'lamp', 134: 'laptop/screen' };
      const cnt = {}; for (const c of engine.box_classes()) cnt[names[c] || 'class ' + c] = (cnt[names[c] || 'class ' + c] || 0) + 1;
      state.gaussInfo = `${k} planes + ${kb / 5} object boxes (${Object.entries(cnt).map(([a, b]) => b + ' ' + a).join(', ') || 'none'})`;
    } else {
      const m = uploadSplats(engine.plane_rest());
      state.gaussInfo = `${k} textured planes + ${m.toLocaleString()} loose points`;
    }
  } catch (e) { $('status').textContent = 'Plane view failed: ' + e.message; }
}

function setCam(pose) {
  const pos = [pose[12], pose[13], pose[14]];
  state.cam = { pose, pos };
  const last = state.trail[state.trail.length - 1];
  if (!last || Math.hypot(pos[0] - last[0], pos[1] - last[1], pos[2] - last[2]) > 0.1) {
    state.trail.push(pos);
    if (state.trail.length > 3000) state.trail.shift();
  }
}
function stats() {
  $('stats').textContent =
    `build ${BUILD} · ${engine.count().toLocaleString()} surfels` +
    (state.mode === 'live' ? (live.file ? ' · footage' : sensor.ok ? ' · gyro tracking' : ' · fixed camera (no motion sensor)') : '') +
    (model ? ` · model ${model.kind}/${model.ep} (${model.source}, ${model.mb.toFixed(0)} MB)` : '') +
    ((state.show === 'splats' || state.show === 'planes' || state.show === 'boxes') && state.gaussInfo ? ` · ${state.gaussInfo}` : '') +
    (state.show === 'mesh' && state.meshInfo ? ` · ${state.meshInfo}` : '') +
    (renderer.mesh.frames.length ? ` · ${renderer.mesh.frames.length} keyframes` : '') +
    (state.inferMs ? ` · depth ${state.inferMs.toFixed(0)} ms @${state.size}` : '') +
    (state.fuseInfo ? ` · ${state.fuseInfo}` : '') + (state.sam && state.samInfo ? ` · SAM ${state.samInfo}` : '') +
    ` · ${state.fps.toFixed(0)} fps`;
}

function tickFps(t) {
  const dt = Math.max(1e-3, t - state.lastT);
  state.lastT = t;
  state.fps = state.fps * 0.9 + (1 / dt) * 0.1;
  return Math.min(dt, 0.1);
}

function updateButtons() {
  $('btnCam').textContent = `Cam: ${drone.mode}`;
  $('btnFov').textContent = state.fovAuto ? `Fov: auto (${state.fov}°)` : `Fov: ${state.fov}°`;
  $('btnShow').textContent = `Show: ${state.show}`;
  renderer.showGauss = state.show === 'splats' || state.show === 'planes';
  renderer.showPlanes = state.show === 'planes' || state.show === 'boxes';
  renderer.showPoints = state.show === 'points';
  renderer.showMesh = state.show === 'mesh';
  renderer.flat = renderer.mesh.flat = renderer.planes.flat = !state.tex;
  $('btnTex').textContent = `Texture: ${state.tex ? 'on' : 'off'}`;
  $('btnSam').textContent = `Objects: ${state.sam ? 'SAM' : 'plain'}`;
  $('btnRefine').textContent = `Refine: ${!state.refine ? 'off' : state.idleBusy ? 'running…' : state.idleLevel >= IDLE_LEVELS.length ? 'done' : 'on'}`;
  $('btnEnv').textContent = `Env: ${state.env}`;
  $('btnDetail').textContent = `Depth detail: ${state.detail}`;
  $('btnCompute').textContent = `Compute: ${state.compute === 'wasm' ? 'CPU' : state.compute === 'webgpu' ? 'GPU' : 'auto'}`;
  $('btnOrient').textContent = `Orient: ${state.orient}`;
  $('btnFocus').textContent = drone.focus === 'scene' ? '▣' : '◎';
  $('btnFocus').title = drone.focus === 'scene' ? 'Centred on the whole scene (tap for camera)' : 'Centred on the camera (tap for whole scene)';
  const running = state.mode === 'live';
  $('btnSource').textContent = `Source: ${state.source}`;
  $('btnSource').disabled = running || state.starting;
  $('btnLive').textContent = live.finishing ? 'Cancel' : running ? (live.file ? 'Stop' : 'Stop & build') : state.starting ? 'Starting… (tap to cancel)' : state.source === 'file' ? 'Start (pick a video)' : 'Start';
}

// ---------- drawing ----------
function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

function frame(tms) {
  requestAnimationFrame(frame);
  // the phone GPU is shared with the depth network: draw less often while it works
  if (state.mode === 'live' && live.busy && tms - state.lastDraw < 150) return;
  state.lastDraw = tms;
  const dt = tickFps(tms / 1000);
  if (state.mode === 'live' && !live.file) {
    if (!live.solved) setCam(sensorPose(live.rotate));   // the gyro only moves the camera marker until the first solve
    liveCapture(tms / 1000);
  }
  resize();
  drone.follow(state.cam, dt);
  if (!state.hold) {          // while the second pass rebuilds the map the last finished scene stays on screen
    if (state.dirty) syncMap();
    if (state.show === 'splats') syncGauss();
    if (state.show === 'planes' || state.show === 'boxes') syncPlanes();
  }
  renderer.setLines(state.cam, state.trail, state.camAspect || 4 / 3);
  const { view, proj } = drone.matrices(canvas.width / canvas.height);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  renderer.draw(view, proj, [0, 0, canvas.width, canvas.height]);
  stats();
}
requestAnimationFrame(frame);

// ---------- depth model ----------
let model = null;
// semantic segmentation (wall / floor / bed / ...): optional, the pipeline works without it (developer override p:seg=0)
let segModel = null, segFailed = !!(params.get('seg') === '0');
async function ensureSeg() {
  if (segModel || segFailed) return segModel;
  try { segModel = await new SegModel(engine).load(); } catch (e) { segFailed = true; console.warn('segmentation off:', e.message); }
  return segModel;
}
// object outlines (MobileSAM): optional, off when it fails to load or in memory trouble
let samModel = null, samFailed = false;
async function ensureSam() {
  if (!state.sam || samFailed || memPressure() > 0.8) return null;
  if (samModel) return samModel;
  try { $('status').textContent = 'Loading object model (MobileSAM)…'; samModel = await new SamModel().load(); } catch (e) { samFailed = true; console.warn('SAM off:', e.message); }
  return samModel;
}
function dropModel() { if (model?.worker) model.worker.terminate(); model = null; }
async function ensureModel() {
  if (model) return model;
  $('status').textContent = 'Loading depth model…';
  const size = sizeFor(state.env, state.detail);
  model = await new DepthModel(engine, {
    kind: 'metric', env: state.env,
    modelUrl: params.get('metricModel') || undefined,
    longSide: state.detail,
    size,
  }).load((got, total) => {
    $('status').textContent = `Downloading depth model ${(got / 1e6).toFixed(1)}${total ? ' / ' + (total / 1e6).toFixed(1) : ''} MB (once, then cached)`;
  }, (stage, mb, gpu) => {
    $('status').textContent = stage === 'file'
      ? `Using the model file you loaded (${mb.toFixed(0)} MB), no download needed…`
      : `Preparing the model on ${gpu ? 'the GPU (WebGPU)' : 'the CPU'} (${mb.toFixed(0)} MB, this can take a minute)…`;
  });
  state.size = model.fixed ? model.fixed[0] : size;
  return model;
}

// ---------- camera / footage ----------
// field of view along the image's LONG side (phone main cameras are roughly 65-70 degrees)
const vfov = (w, h) => { const f = state.fov * Math.PI / 180; return w >= h ? 2 * Math.atan(Math.tan(f / 2) * h / w) : f; };
const IDENTITY = Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const MESH_STRIDE = 2, MESH_RATIO = +(params.get('meshRatio') || 1.08);   // max depth ratio across one triangle: lower = fewer stretched shards
const live = { file: false, hq: false, img: null, url: null, stream: null, busy: false, last: -1, canvas: document.createElement('canvas'), rotate: false, token: 0, orient: null };
window.birdseye = { state, live, engine, renderer, drone, wasmMB: () => wasm.memory.buffer.byteLength / 1048576, mem: () => ({ appMB: Math.round(appMemoryMB()), budgetMB: Math.round(BUDGET_MB), keepMB: Math.round(frameBudgetMB()) }) };   // for tests and the console
window.birdseye.resplat = (cell, planes) => { state.cell = cell; state.planes = planes; gaussN = -1; gaussAt = 0; };
window.birdseye.dump = () => {
  const n = engine.count();
  return { w: Array.from(engine.weights()), pos: Array.from(new Float32Array(wasm.memory.buffer, engine.pos_ptr(), n * 4)), col: Array.from(new Uint8Array(wasm.memory.buffer, engine.col_ptr(), n * 4)) };
};

// ---- device orientation (gyro) -> camera rotation, so the scene persists as you turn on the spot ----
// Position is assumed fixed (you turn on the spot); rotation comes from the phone's sensors.
const sensor = { ok: false, a: 0, b: 0, g: 0, listening: false };
function onOrient(e) {
  if (e.alpha == null || e.beta == null || e.gamma == null) return;
  sensor.ok = true; sensor.a = e.alpha; sensor.b = e.beta; sensor.g = e.gamma;
}
async function startSensors() {
  if (sensor.listening) return;
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
      await DeviceOrientationEvent.requestPermission();   // iOS: must be called from a tap
    }
  } catch { /* denied: the camera then stays fixed */ }
  window.addEventListener('deviceorientation', onOrient);
  sensor.listening = true;
}
const mul3 = (A, B) => A.map((_, i) => [0, 1, 2].map((j) => A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]));
const rotX = (t) => [[1, 0, 0], [0, Math.cos(t), -Math.sin(t)], [0, Math.sin(t), Math.cos(t)]];
const rotY = (t) => [[Math.cos(t), 0, Math.sin(t)], [0, 1, 0], [-Math.sin(t), 0, Math.cos(t)]];
const rotZ = (t) => [[Math.cos(t), -Math.sin(t), 0], [Math.sin(t), Math.cos(t), 0], [0, 0, 1]];
/** Camera-to-world matrix (column-major, GL: y up, camera looks down -Z) from the phone's orientation. */
function sensorPose(rotated) {
  if (!sensor.ok || live.file) return IDENTITY;   // footage: the phone's own gyro says nothing about the recording
  const d = Math.PI / 180;
  const screenAngle = (screen.orientation ? screen.orientation.angle : window.orientation || 0) * d;
  let R = mul3(mul3(rotZ(sensor.a * d), rotX(sensor.b * d)), rotY(sensor.g * d));   // device -> earth (E, N, U)
  R = mul3(R, rotZ(-screenAngle));                                                    // screen rotation
  if (rotated) R = mul3(R, rotZ(Math.PI / 2));                                        // frame rotated by the Orient setting
  const W = [[1, 0, 0], [0, 0, 1], [0, -1, 0]];                                       // earth -> GL world
  R = mul3(W, R);
  return (Float32Array.from([R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, 0, 0, 0, 1]));
}

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return Float32Array.from([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

async function startLive(file) {
  stopLive();
  const token = ++live.token;
  live.file = !!file;
  live.hq = !!file && file.type.startsWith('video/');   // video: step through it offline, no hurry
  state.starting = true; updateButtons();
  const sensorsP = file ? Promise.resolve() : startSensors();   // iOS permission prompt must come straight from the tap
  try {
    await sensorsP;
    await ensureModel();
    if (token !== live.token) return;   // cancelled
    $('status').textContent = `Depth model ready: ${model.kind} (${model.ep}${model.threads > 1 ? ' ×' + model.threads : ''}, ${model.source}, ${model.mb.toFixed(0)} MB). ` +
      (model.note ? `NOTE: ${model.note}. ` : '') + (file ? 'Opening ' + file.name + '…' : 'Starting camera…');
    const vid = $('vid');
    if (file) {
      live.url = URL.createObjectURL(file);
      if (file.type.startsWith('image/')) {
        const img = new Image(); img.src = live.url; await img.decode(); live.img = img;
      } else {
        vid.srcObject = null; vid.src = live.url; vid.muted = true; vid.loop = false; vid.playsInline = true;
        await new Promise((r) => { vid.onloadeddata = r; if (vid.readyState >= 2) r(); }); vid.pause();
      }
      if (token !== live.token) return;
    } else {
      live.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 } }, audio: false,
      });
      if (token !== live.token) { live.stream.getTracks().forEach((t) => t.stop()); live.stream = null; return; }
      vid.srcObject = live.stream;
      await vid.play();
    }
    engine.clear(); renderer.mesh.clear(); live.last = -1; live.orient = null;
    live.rec = null; live.kfs = []; live.queue = []; live.solvedAt = 0; live.solved = false; live.lastPlaced = 0; live.finishing = false; live.capturing = false; live.full = false; if (live.sc) { live.sc.free(); live.sc = null; } live.keyId = null; live.prev = null; live.cntAvg = 0;
    if (!file) { startRecording(live.stream); liveWorker(token); }
    // live camera: the scene persists as you turn (nothing expires by age); footage: every frame stays
    engine.set_param('prune', file ? 0 : 1);
    engine.set_param('max_age', +(params.get('max_age') || 1e9));
    engine.set_param('carve_margin', +(params.get('carve_margin') || 0.6));
    engine.set_param('assoc', +(params.get('assoc') || 0.08)); engine.set_param('layer', +(params.get('layer') || 0.35)); engine.set_param('stride', +(params.get('stride') || 3));
    state.trail = []; state.dirty = true; state.fuseInfo = '';
    renderer.groundY = -1.4;
    setCam(sensorPose(false));
    state.mode = 'live'; state.starting = false;
    $('status').textContent = file ? 'Reading the footage…' : 'Waiting for the first depth frame (a large model can take several seconds per frame)…';
    updateButtons();
    if (live.hq) runFootage(token);
  } catch (e) {
    state.mode = 'idle'; state.starting = false; updateButtons();
    live.file = false; live.hq = false;
    $('status').textContent = file ? 'Could not open that file: ' + e.message : 'Could not start camera: ' + e.message + ' (needs camera permission and HTTPS).';
  }
}

function stopLive() {
  live.token++;
  const wasStarting = state.starting; state.starting = false;
  if (wasStarting) { $('status').textContent = 'Cancelled.'; updateButtons(); }
  if (live.recorder?.state === 'recording') live.recorder.stop();
  if (live.stream) live.stream.getTracks().forEach((t) => t.stop());
  live.stream = null;
  const v = $('vid');
  v.srcObject = null; v.onended = null;
  if (live.url) { v.pause(); v.removeAttribute('src'); v.load(); URL.revokeObjectURL(live.url); live.url = null; }
  live.img = null;
  if (state.mode === 'live') {
    live.file = false; live.hq = false;
    state.mode = 'idle'; updateButtons();
    $('status').textContent = 'Stopped. Drag / pinch to inspect the scene.';
  }
}

/** Draw the current video frame into a small canvas (honouring the Orient setting) and read it back. */
function grabFrame(width) {
  const vid = live.img || $('vid');
  const vw = live.img ? live.img.naturalWidth : vid.videoWidth, vh = live.img ? live.img.naturalHeight : vid.videoHeight;
  if (!vw) return null;
  // orientation: 'auto' follows the device; 'portrait' / 'landscape' force it by rotating the frame
  const natural = vw >= vh ? 'landscape' : 'portrait';
  const want = state.orient === 'auto' ? natural : state.orient;
  const rotate = want !== natural;
  live.rotate = rotate;
  const [sw, sh] = rotate ? [vh, vw] : [vw, vh];           // source size after rotation
  const w = width || +(params.get('capWidth') || (live.hq ? 384 : 256)), h = Math.round(w * sh / sw);
  if (live.orient !== want) {                                // camera was turned: the old cloud no longer lines up
    if (live.orient && (!sensor.ok || live.file)) { engine.clear(); state.dirty = true; }
    live.orient = want;
  }
  const c = live.canvas; c.width = w; c.height = h;
  state.camAspect = w / h;                                   // the camera marker follows the picture's shape
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (rotate) { ctx.setTransform(0, 1, -1, 0, w, 0); ctx.drawImage(vid, 0, 0, h, w); ctx.setTransform(1, 0, 0, 1, 0, 0); }
  else ctx.drawImage(vid, 0, 0, w, h);
  return { rgba: new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer), w, h, rotate };
}

/** Live camera: one depth frame about every 0.3 s, fused at the gyro's rotation (position fixed: turn on the spot). */
/** People and animals move: their depth is dropped (grown by one pixel) so they neither break the camera solve nor ghost into the scene. */
const MOVING = new Set([12, 126]);
function maskMoving(depth, labels, w, h) {
  let any = false;
  const m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) if (MOVING.has(labels[i])) { m[i] = 1; any = true; }
  if (!any) return;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (m[i] || (x > 0 && m[i - 1]) || (x < w - 1 && m[i + 1]) || (y > 0 && m[i - w]) || (y < h - 1 && m[i + w])) depth[i] = 0;
  }
}
/** Shared by live camera and footage: one frame in → metric depth (+ semantic labels) out. */
async function perceive(fr, big) {
  const mdl = model;
  const d = await mdl.run(fr.rgba, fr.w, fr.h);
  state.inferMs = mdl.lastMs;
  const depth = new Float32Array(d.disp.length);
  for (let i = 0; i < depth.length; i++) { const z = d.disp[i]; depth[i] = z > 0.1 && Number.isFinite(z) ? z : 0; }
  const sg = await ensureSeg();
  const labels = sg ? await sg.run(fr.rgba, fr.w, fr.h, d.w, d.h).catch(() => null) : null;
  let out = labels;
  const sam = labels && big ? await ensureSam() : null;
  if (sam) { try { const r = await sam.refine(big.rgba, big.w, big.h, labels, d.w, d.h); out = r.labels; state.samInfo = `${r.objects} objects, ${Math.round(sam.lastMs)} ms`; } catch (e) { console.warn('SAM frame:', e.message); } }
  if (out) maskMoving(depth, out, d.w, d.h);
  return { depth, labels: out, dw: d.w, dh: d.h };
}
/** Shared by live camera and footage: put one posed frame into the surfel map (and the optional raw mesh). */
function integrateFrame(k, depth, pose, t, o = {}) {
  const proj = perspective(vfov(k.w, k.h), k.w / k.h, 0.05, 100);
  if (k.labels) engine.integrate_labeled(k.rgba, k.w, k.h, depth, k.labels, k.dw, k.dh, proj, pose, t);
  else engine.integrate_metric(k.rgba, k.w, k.h, depth, k.dw, k.dh, proj, pose, t);
  if (state.show === 'mesh' || o.mesh) {
    const m = build_mesh(depth, k.dw, k.dh, proj, pose, MESH_STRIDE, 10, MESH_RATIO);
    renderer.mesh.add(m.verts(), m.indices(), k.rgba, k.w, k.h, pose, t, o.fade ?? 1.0, o.keepAll ? { keepAll: true } : {});
    m.free();
  }
}
/**
 * Gravity (up) in the solved scene's world. With phone sensors the up direction of every camera is known in the
 * gravity frame; the solved pose gives the same camera in the scene frame, so up_scene = R_scene · (R_gravity^T · e_y).
 * Without sensors (a loaded video) the average of the cameras' own up directions is used.
 */
function gravityUp(placed, kfs) {
  const up = [0, 0, 0];
  let n = 0;
  for (const p of placed) {
    const g = kfs[p.i]?.gyro;
    if (!g) continue;
    const v = [g[1], g[5], g[9]];                       // R_gravity^T · e_y = row 1 of R_gravity
    for (let r = 0; r < 3; r++) up[r] += p.pose[r] * v[0] + p.pose[4 + r] * v[1] + p.pose[8 + r] * v[2];
    n++;
  }
  if (n >= Math.max(2, placed.length / 2)) return up;
  const avg = [0, 0, 0];
  for (const p of placed) for (let k = 0; k < 3; k++) avg[k] += p.pose[4 + k];
  return avg;
}
/**
 * The solved world is the first camera's frame: if the phone looked at the floor then, the whole scene is tilted.
 * Rotate all poses about the origin so that gravity points straight up (y), as the grid and the floor test expect.
 */
function alignToGravity(placed, kfs, upIn) {
  if (!placed.length) return;
  const u = upIn || gravityUp(placed, kfs), l = Math.hypot(...u);
  if (!(l > 1e-6)) return;
  const up = u.map((v) => v / l);
  const c = up[1];                                  // cos of the angle between up and +y
  if (c > 0.999999) return;
  // axis = up × y, Rodrigues: R = I + [k]x sin + [k]x² (1 - cos)
  let k = [-up[2], 0, up[0]];                        // up × (0,1,0)
  const s = Math.hypot(...k);
  if (s < 1e-9) k = [1, 0, 0]; else k = k.map((v) => v / s);
  const sn = Math.sqrt(Math.max(0, 1 - c * c));
  const K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]];
  const R = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) + K[i][j] * sn + K[i][0] * K[0][j] * (1 - c) + K[i][1] * K[1][j] * (1 - c) + K[i][2] * K[2][j] * (1 - c)));
  for (const p of placed) {
    const m = p.pose, out = Float32Array.from(m);
    for (let col = 0; col < 4; col++) {
      const v = col < 3 ? [m[4 * col], m[4 * col + 1], m[4 * col + 2]] : [m[12], m[13], m[14]];
      for (let r = 0; r < 3; r++) out[4 * col + r] = R[r][0] * v[0] + R[r][1] * v[1] + R[r][2] * v[2];
    }
    p.pose = out;
  }
}
/** Flatten walls / floor / ceiling in the map; `up` = direction of gravity in world space. */
function flattenMap(up, o = {}) {
  const reach = o.flatten ?? +(params.get('flatten') || 0.2);
  if (!(reach > 0)) return null;
  const ul = Math.hypot(...up) || 1;
  return engine.flatten(reach, up[0] / ul, up[1] / ul, up[2] / ul);
}

function liveCapture(t) {
  // Capture is cheap and runs at its own pace: frames are stored as JPEGs in a queue and processed (depth, segmentation,
  // structure from motion) as fast as the device manages (a phone: seconds per frame). Which frames are kept is decided by the
  // features they share with the last keyframe (frames.js): a keyframe is taken when the overlap falls below OVERLAP.
  const vid = $('vid');
  if (live.capturing || live.finishing || t - live.last < 0.4 || !vid.videoWidth) return;
  if (live.queue.length + live.kfs.length >= MAX_QUEUE || memPressure() > 1.1) {
    if (!live.full) $('status').textContent = 'Memory limit reached: no more frames are captured (the scene so far keeps refining). Stop the camera to finish.';
    live.full = true; return;
  }
  live.capturing = true; live.last = t;
  const big = grabFrame(640);                                  // features come from a bigger copy (as for footage)
  const done = () => { live.capturing = false; };
  if (!big) return done();
  const sc = live.sc ??= new Scanner();
  const id = sc.add(big.rgba, big.w, big.h), cnt = sc.count(id);
  live.cntAvg = live.cntAvg ? live.cntAvg * 0.9 + cnt * 0.1 : cnt;
  if (cnt < 30 || cnt < 0.4 * live.cntAvg) { sc.release(id); return done(); }     // blurry / plain: too few features
  const cur = { id, item: { t, pose: sensorPose(big.rotate), sh: cnt } };
  live.canvas.toBlob((blob) => {
    if (blob) {
      cur.item.blob = blob;
      const push = (c) => { live.queue.push(c.item); };
      if (live.keyId == null) { push(cur); live.keyId = id; live.prev = null; }
      else {
        const m = sc.matches(live.keyId, id) / Math.max(1, sc.count(live.keyId));
        if (m < OVERLAP) {
          const pick = live.prev && live.prev.id !== live.keyId ? live.prev : cur;   // last well-connected frame, or a jump
          push(pick); sc.release(live.keyId); live.keyId = pick.id;
          if (live.prev && live.prev.id !== pick.id) sc.release(live.prev.id);
          live.prev = pick === cur ? null : cur;
        } else {
          if (live.prev && live.prev.id !== live.keyId) sc.release(live.prev.id);
          live.prev = cur;
        }
      }
    } else sc.release(id);
    done();
  }, 'image/jpeg', 0.92);
}

/** Decode a queued frame into the big (features) and small (depth, colour) RGBA copies. */
async function decodeQueued(item) {
  const bmp = await createImageBitmap(item.blob);
  const grab = (w) => {
    const h = Math.round(w * bmp.height / bmp.width), c = live.work ??= document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0, w, h);
    return { rgba: new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer), w, h };
  };
  const big = grab(bmp.width), small = grab(+(params.get('capWidth') || 256));
  bmp.close();
  return { big, small };
}

/**
 * Memory cap: pictures (the 640 px copy and the small colour copy, ~1.5 MB per frame) are kept for at most ~120 frames,
 * spread over the whole walk (every 2nd, 4th, ... frame as it grows). Depth, labels and the SfM features of every frame stay;
 * a frame without its picture still helps the camera solve but is not fused or used for texture. Fusing is also limited to
 * `maxFuse` frames per scene (`fuseScene`), and the live queue stops at 240 frames.
 */
// Budget from the device: 55 % of its RAM (navigator.deviceMemory is in GB, rounded down by the browser; 4 if unknown), at most 3 GB.
// The rest is the OS and the other tabs. `performance.memory.usedJSHeapSize` does NOT count typed arrays (pictures, depth maps), so the app
// adds up its own memory (`appMemoryMB`): browser baseline + models + wasm memory + the pictures/depth/labels it keeps + the live queue.
// Every cap below follows from the budget.
const BUDGET_MB = +(params.get('mem') || Math.min(3000, Math.max(700, (navigator.deviceMemory || 4) * 1024 * 0.55)));
const BASE_MB = 250;                                                            // page, WebGL, workers, wasm runtime
const MAX_FUSE = +(params.get('maxFuse') || 90);
const bytesOf = (k) => (k.rgba?.length || 0) + (k.big?.rgba?.length || 0) + (k.depth?.byteLength || 0) + (k.labels?.length || 0);
function modelMB() { return (model ? model.mb * 2.5 : 0) + 60 + (samModel ? samModel.mb * 2.5 : 0); }
/** What the app holds right now, in MB (the number the budget is checked against). */
function appMemoryMB() {
  const wasmMB = wasm.memory.buffer.byteLength / 1048576;
  let frames = 0; for (const k of window.birdseye.kfs || []) frames += bytesOf(k);
  return BASE_MB + modelMB() + wasmMB + frames / 1048576 + live.queue.length * 0.08;
}
/** 0..1+: how full the memory budget is. */
function memPressure() { return appMemoryMB() / BUDGET_MB; }
/** Room left for kept pictures: the budget minus the rest (wasm memory grows with the scene: a third of the budget is reserved for it). */
function frameBudgetMB() { return Math.max(60, BUDGET_MB - BASE_MB - modelMB() - BUDGET_MB * 0.33); }
const MAX_KEEP = 120;
const MAX_TEX = () => Math.max(8, Math.min(100, Math.floor(frameBudgetMB() * 0.3 / 1.7)));              // real frames handed to the engine
const MAX_QUEUE = Math.max(40, Math.min(240, Math.floor(BUDGET_MB * 0.2 / 0.5)));                          // frames in a live session
function trimMemory(kfs) {
  // keep every 2nd, 4th, ... picture until the pictures fit the frame budget (and at most MAX_KEEP); depth, labels and features stay
  const budget = frameBudgetMB() * (memPressure() > 0.9 ? 0.6 : 1);
  const size = (stride) => kfs.reduce((t, k, i) => t + (i % stride ? (k.depth?.byteLength || 0) + (k.labels?.length || 0) : bytesOf(k)), 0) / 1048576;
  let stride = 1;
  while (stride < 64 && (kfs.length / stride > MAX_KEEP || size(stride) > budget)) stride *= 2;
  if (stride === 1) return;
  kfs.forEach((k, i) => { if (i % stride) { k.big = null; k.rgba = null; } });
}

/** Processes the queue in the background for as long as the camera session lives. */
async function liveWorker(token) {
  while (token === live.token) {
    const item = live.queue.shift();
    if (!item) {
      if (live.finishing) break;
      await new Promise((r) => setTimeout(r, 100));
      continue;
    }
    live.busy = true;
    try {
      const { big, small } = await decodeQueued(item);
      const d = await perceive(small, big);
      if (token !== live.token) break;
      const k = { rgba: small.rgba, w: small.w, h: small.h, labels: d.labels, dw: d.dw, dh: d.dh, depth: d.depth, gyro: sensor.ok ? item.pose : null, big: { rgba: big.rgba, w: big.w, h: big.h } };
      live.rec ??= new Reconstruction(vfov(k.w, k.h));
      live.rec.add_frame(big.rgba, big.w, big.h, d.depth, d.dw, d.dh);
      live.kfs.push(k);
      trimMemory(live.kfs);
      window.birdseye.kfs = live.kfs;
      // growing footage: every few frames the whole set is solved again and the scene rebuilt
      if (live.kfs.length - live.solvedAt >= (live.solvedAt ? +(params.get('solveEvery') || 8) : 5) && !live.finishing) {
        live.solvedAt = live.kfs.length;
        const n = await solveAndFuse(live.rec, live.kfs, token, () => token === live.token, `live ${live.kfs.length} frames`, Math.ceil(0.7 * live.lastPlaced));
        if (!state.kept) live.lastPlaced = n;
        if (n >= 4 && !state.kept) live.solved = true;
      } else if (live.finishing) {
        $('status').textContent = `Processing the recorded frames: ${live.queue.length} left`;
      }
    } catch (e) { $('status').textContent = 'Depth error: ' + e.message; }
    live.busy = false;
  }
  live.busy = false;
}

/** MediaRecorder over the camera stream, so the whole feed can be saved as a video once stopped. */
function startRecording(stream) {
  live.video = null; live.chunks = []; $('btnVideo').disabled = true;
  try {
    const type = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((t) => MediaRecorder.isTypeSupported(t));
    live.recorder = new MediaRecorder(stream, type ? { mimeType: type, videoBitsPerSecond: 2_500_000 } : {});
    live.recorder.ondataavailable = (e) => { if (e.data.size) live.chunks.push(e.data); };
    live.recorder.onstop = () => { live.video = new Blob(live.chunks, { type: live.recorder.mimeType || 'video/webm' }); live.chunks = []; $('btnVideo').disabled = false; };
    live.recorder.start(2000);
  } catch { live.recorder = null; }
}

/** Stop the camera, finish processing the queued frames, then solve all keyframes once more from scratch. */
async function finishLive() {
  const token = live.token;
  if (live.finishing) return;
  if (live.recorder?.state === 'recording') live.recorder.stop();
  if (live.stream) live.stream.getTracks().forEach((t) => t.stop());
  if (live.kfs.length + live.queue.length < 6) { stopLive(); $('status').textContent = 'Too few sharp frames were captured.'; return; }
  live.finishing = true; updateButtons();
  await keepAlive(true);
  try {
    while (token === live.token && (live.queue.length || live.busy)) {
      $('status').textContent = `Processing the recorded frames: ${live.queue.length} left`;
      await new Promise((r) => setTimeout(r, 200));
    }
    if (token !== live.token) return;
    const n = await solveAndFuse(live.rec, live.kfs, token, () => token === live.token, `final, ${live.kfs.length} frames`, Math.ceil(0.8 * live.lastPlaced));
    if (token === live.token) {
      const info = state.kept ? `The final solve connected only ${n} frames (the live solve had ${live.lastPlaced}), so the live scene was kept. ${state.fuseInfo}` : state.fuseInfo;
      const keepVideo = live.video;
      stopLive(); live.video = keepVideo;
      $('status').textContent = n >= 2 ? `Done. ${info}` : 'Could not connect the frames: move slowly and keep the view overlapping.';
      state.dirty = true;
    }
  } finally { live.finishing = false; await keepAlive(false); updateButtons(); }
}


/**
 * Video → scene, offline: keyframes (image + metric depth) → structure from motion (features, matching,
 * loop closure, global bundle adjustment with the depth as a prior) → every depth map is fused with its
 * solved pose. No frame is placed by guesswork.
 */
// Background work: a hidden tab throttles timers to ~1 s and may be frozen. A message-channel yield is not
// throttled, a held Web Lock plus a silent audio stream keep the page from being frozen, and the wake lock keeps
// the screen on while it works in the foreground. (A live camera stream is stopped by Android when the page is hidden.)
const yieldNow = () => new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });
const keep = { release: null, audio: null, wake: null };
async function keepAlive(on) {
  if (!on) {
    keep.release?.(); keep.release = null;
    try { keep.audio?.close(); } catch { /* ignore */ }
    keep.audio = null;
    try { await keep.wake?.release(); } catch { /* ignore */ }
    keep.wake = null;
    return;
  }
  if (keep.release) return;
  try { navigator.locks?.request('birdseye-work', () => new Promise((res) => { keep.release = res; })); } catch { /* unsupported */ }
  try {
    const ac = new AudioContext(), o = ac.createOscillator(), g = ac.createGain();
    g.gain.value = 0.0001; o.connect(g); g.connect(ac.destination); o.start();
    keep.audio = ac;
  } catch { /* unsupported */ }
  try { keep.wake = await navigator.wakeLock?.request('screen'); } catch { /* denied */ }
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && keep.release && (!keep.wake || keep.wake.released)) navigator.wakeLock?.request('screen').then((w) => { keep.wake = w; }).catch(() => {});
});

async function runFootage(token) {
  await keepAlive(true); state.footageBusy = true;
  try { await runFootageInner(token); } finally { state.footageBusy = false; await keepAlive(false); }
}
async function runFootageInner(token) {
  const vid = $('vid'), dur = vid.duration;
  const seek = (t) => new Promise((r) => { vid.onseeked = () => r(); vid.currentTime = Math.min(t, Math.max(0, dur - 0.01)); });
  const tick = yieldNow;
  // 1. scan the whole video densely: features of every candidate (small copies)
  const sc = new Scanner(), dt = Math.max(0.1, dur / 400), ids = [], times = [];
  for (let t = dt / 2; t < dur && token === live.token; t += dt) {
    await seek(t);
    const g = grabFrame(480);
    if (g) { ids.push(sc.add(g.rgba, g.w, g.h)); times.push(t); }
    if (ids.length % 8 === 0) { $('status').textContent = `Choosing the keyframes: scanning the video ${Math.round(100 * t / dur)} %`; await tick(); }
  }
  // 2. keyframes by shared features (frames.js): as many as the motion needs, at most 90
  const keys = pickKeyframes(sc, ids, +(params.get('frames') || 90));
  const picks = keys.map((k) => times[k]);
  sc.free();
  window.birdseye.picks = picks.map((t) => +t.toFixed(2));
  console.log(`keyframes: ${picks.length} of ${ids.length} moments`, window.birdseye.picks);
  const n = picks.length;
  if (n < 2) { stopLive(); $('status').textContent = 'Too few usable frames in this video (not enough features).'; return; }
  const kfs = [];
  window.birdseye.kfs = kfs;
  let rec = null, solvedAt = 0, lastPlaced = 0;
  for (let i = 0; i < n && token === live.token; i++) {
    await seek(picks[i]);
    const big = grabFrame(+(params.get('featWidth') || 640));   // features come from a bigger copy than the one used for depth and colour
    const fr = grabFrame();
    if (!fr || !big) continue;
    const d = await perceive(fr, big);
    const { depth, labels } = d;
    d.w = d.dw; d.h = d.dh;
    rec ??= new Reconstruction(vfov(fr.w, fr.h));
    rec.add_frame(big.rgba, big.w, big.h, depth, d.w, d.h);
    kfs.push({ rgba: fr.rgba, w: fr.w, h: fr.h, depth, labels, dw: d.w, dh: d.h, big: { rgba: big.rgba, w: big.w, h: big.h } });
    trimMemory(kfs);
    $('status').textContent = `Reading the video: depth for frame ${i + 1}/${n}`;
    await tick();
    // the scene grows while the video is read: solve and show after 5 frames, then every 8
    if (kfs.length - solvedAt >= (solvedAt ? 8 : 5) && i < n - 1) {
      solvedAt = kfs.length;
      const np = await solveAndFuse(rec, kfs, token, () => token === live.token, `${kfs.length} of ${n} frames read`, Math.ceil(0.7 * lastPlaced));
      if (!state.kept) lastPlaced = np;
    }
  }
  window.birdseye.kfs = kfs;
  if (token !== live.token || !rec) return;
  const np = await solveAndFuse(rec, kfs, token, () => token === live.token, 'final', Math.ceil(0.8 * lastPlaced));
  if (token === live.token) {
    const info = state.kept ? `The final solve connected only ${np} frames (the earlier one had ${lastPlaced}), so the earlier scene was kept. ${state.fuseInfo}` : state.fuseInfo;
    stopLive(); $('status').textContent = `Footage finished. ${info}`; state.dirty = true;
  }
}

/** Camera positions of all keyframes (SfM), then fuse them into the scene. Shared by footage and live camera. */
async function solveAndFuse(rec, kfs, token, alive, what, minPlaced = 0) {
  state.work++; state.idleLevel = 0;     // any new solve restarts the idle refinement
  $('status').textContent = `Solving the camera positions (${what}: matching features across all frames)…`;
  await yieldNow(); await yieldNow();
  const t0 = performance.now();
  // the field of view of a clip / phone is unknown: let the solver pick the one that connects the most frames
  // (first solve: wide range; later ones: around the current value). Not when the Fov button or ?fov decided it.
  if (state.fovAuto && kfs.length >= 4) {
    const k0 = kfs[0], toY = (deg) => { const f = deg * Math.PI / 180; return k0.w >= k0.h ? 2 * Math.atan(Math.tan(f / 2) * k0.h / k0.w) : f; };
    // coarse search once, then ever finer around the best value (each solve of a growing video refines it further)
    const stages = rec.fovDone ? [[0.97, 1, 1.03]] : [[50, 60, 67, 75, 85, 95, 105].map((d) => d / state.fov), [0.94, 0.97, 1, 1.03, 1.06]];
    let fy = 0, deg = state.fov;
    for (const st of stages) {
      fy = rec.estimate_fov(Float64Array.from(st.map((m) => toY(deg * m))));
      deg = (k0.w >= k0.h ? 2 * Math.atan(Math.tan(fy / 2) * k0.w / k0.h) : fy) * 180 / Math.PI;
    }
    state.fov = Math.round(deg * 10) / 10; rec.fovDone = true;
  }
  const reg = rec.solve();
  const lost = []; for (let i = 0; i < kfs.length; i++) if (!rec.pose(i).length) lost.push(i + 1);
  const info = `${reg}/${kfs.length} frames placed${lost.length ? ` (not connected: ${lost.length > 8 ? lost.length + ' frames' : lost.join(', ')} — too fast, blurry or too little overlap)` : ''} · ${rec.log()} · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  console.log('reconstruction:', info);
  state.fuseInfo = info;
  const placed = [];
  for (let i = 0; i < kfs.length; i++) if (rec.pose(i).length) placed.push({ i, pose: rec.pose(i), scale: rec.scale(i), err: rec.error(i) });
  alignToGravity(placed, kfs);
  window.birdseye.solved = placed;
  window.birdseye.refuse = (o) => fuseScene(kfs, placed, o, () => true);
  state.kept = placed.length < minPlaced;     // a solve that lost most frames must not replace a scene that was fine
  if (!state.kept && placed.length >= 2 && alive()) await fuseScene(kfs, placed, {}, alive);
  return placed.length;
}

/** Keep a spread of the real frames inside the engine so the flat surfaces are painted with real pixels (see `texture_from_views`). */
function textureViews(kfs, placed, n) {
  engine.clear_views();
  const cand = placed.filter((f) => kfs[f.i].big);
  const take = Math.min(cand.length, MAX_TEX(), n ?? +(params.get('texViews') || 36));
  if (!take || params.get('realtex') === '0') return;
  const t0 = performance.now();
  for (let t = 0; t < take; t++) {
    const f = cand[Math.floor(t * cand.length / take)], k = kfs[f.i], p = Float32Array.from(f.pose);
    let depth = k.depth.map((v) => v * f.scale);
    if (k.labels) depth = engine.refine_depth(depth, k.labels, k.dw, k.dh, perspective(vfov(k.w, k.h), k.w / k.h, 0.05, 100), p);
    engine.add_view(k.big.rgba, k.big.w, k.big.h, depth, k.labels || new Uint8Array(0), k.dw, k.dh, perspective(vfov(k.big.w, k.big.h), k.big.w / k.big.h, 0.05, 100), p);
  }
  planeN = -1; state.dirty = true;
  console.log(`texture views: ${take} frames in ${(performance.now() - t0).toFixed(0)} ms`);
}

/**
 * Fuse solved keyframes into one scene. Of every `step` placed frames only the best-fitting one (lowest
 * reprojection error) is used: fewer, reliable frames stack up less, and a bad stretch gets its neighbour.
 */
async function fuseScene(kfs, placed, o, alive) {
  const tick = yieldNow;
  const usable = placed.filter((f) => kfs[f.i].rgba);
  const step = Math.max(o.step ?? +(params.get('every') || 3), Math.ceil(usable.length / MAX_FUSE));
  engine.clear_views();   // the old frames belong to the old scene
  engine.set_param('prune', 0);
  engine.set_param('cull', params.get('cull') === '0' ? 0 : 1);   // on unless the developer override p:cull=0
  engine.set_param('assoc', o.assoc ?? +(params.get('assoc') || 0.08));
  engine.set_param('layer', o.layer ?? +(params.get('layer') || 0.35));
  engine.set_param('stride', o.stride ?? +(params.get('stride') || 3));
  const use = new Set();
  for (let g = 0; g < usable.length; g += step) {
    const grp = usable.slice(g, g + step);
    use.add(grp.reduce((best, f) => (f.err < best.err ? f : best), grp[0]).i);
  }
  const base = `${state.fuseInfo.split(' · fusing')[0]} · fusing ${use.size} of ${placed.length}`;
  let up = gravityUp(placed, kfs);
  let retilt = true, prevFlat = -1;
  // Two passes: the first finds the walls / floor / ceiling; in the second every view's depth on those surfaces is moved
  // onto them along its camera ray (a depth map tilts a floor differently in every view), then everything is fused again.
  const passes = o.passes ?? +(params.get('passes') || 6);
  try {
  for (let pass = 1; pass <= passes && alive(); pass++) {
    state.hold = pass > 1 || !!o.idle;
    engine.clear(); renderer.mesh.clear(); state.trail = [];
    state.fuseInfo = base;
    for (const f of placed) {
      if (!use.has(f.i) || !alive()) continue;
      const k = kfs[f.i], p = Float32Array.from(f.pose);
      let depth = k.depth.map((v) => v * f.scale);
      if (pass > 1 && k.labels) depth = engine.refine_depth(depth, k.labels, k.dw, k.dh, perspective(vfov(k.w, k.h), k.w / k.h, 0.05, 100), p);
      integrateFrame(k, depth, p, f.i * 0.1, { mesh: o.mesh, keepAll: true, fade: 0 });
      state.trail.push([p[12], p[13], p[14]]);
      state.dirty = true; state.camAspect = k.w / k.h; setCam(p);
      $('status').textContent = `Building the scene (pass ${pass}/${passes}): frame ${f.i + 1}/${kfs.length} · ${engine.count().toLocaleString()} surfels`;
      await tick();
    }
    // points that belong to one wall / floor / ceiling but have slightly different depths are moved onto one plane
    if (alive()) {
      state.hold = !!o.idle;
      const fl = flattenMap(up, o);
      if (fl) state.fuseInfo += ` · pass ${pass}: flattened ${fl[2].toLocaleString()} of ${fl[3].toLocaleString()} points onto ${fl[1]} surfaces${fl[4] ? `, removed ${fl[4].toLocaleString()} hidden points behind them` : ""}`;
      state.dirty = true;
      if (!fl || fl[1] === 0) break;       // nothing to refine against
      // endless refinement, until it settles: stop when another pass flattens (nearly) the same points
      const settled = pass > 2 && prevFlat > 0 && Math.abs(fl[2] - prevFlat) / prevFlat < 0.01;
      prevFlat = fl[2];
      if (settled) { state.fuseInfo += ` · settled after ${pass} passes`; break; }
      // a room is level: if the level surfaces found disagree with the gravity estimate, rotate the world to them and redo this pass
      if (retilt && pass === 1) {
        retilt = false;
        const ru = engine.refined_up(), ul = Math.hypot(...up) || 1;
        if (ru.length === 3 && (ru[0] * up[0] + ru[1] * up[1] + ru[2] * up[2]) / ul < 0.9998) {
          alignToGravity(placed, kfs, Array.from(ru));
          up = [0, 1, 0];
          pass--; continue;
        }
      }
    }
  }
  } finally { state.hold = false; state.dirty = true; }
  if (alive()) textureViews(kfs, placed, o.tex);
}


// ---------- idle refinement ----------
// When nothing else is going on (no frames to process, no solve running) the finished scene is rebuilt with more of the frames
// and more real-pixel views, level by level, until every frame is used. A new solve (more frames) starts over from level 0.
setInterval(async () => {
  const kfs = window.birdseye.kfs, placed = window.birdseye.solved, work = state.work;
  if (state.idleBusy || !kfs || !placed || placed.length < 4 || state.kept || !state.refine) return;
  if (state.footageBusy || memPressure() > 1 || live.busy || live.queue.length || live.finishing || state.starting || state.idleLevel >= IDLE_LEVELS.length) return;
  const lv = IDLE_LEVELS[state.idleLevel];
  // the finer levels would make millions of surfels: stay inside the memory budget (~70 bytes per surfel, 30 % of it)
  if (Math.ceil(placed.length / lv.step) * kfs[0].dw * kfs[0].dh / (lv.stride ** 2) * 70 > BUDGET_MB * 1e6 * 0.15) { state.idleLevel = IDLE_LEVELS.length; return; }
  state.idleBusy = true; updateButtons();
  $('status').textContent = `Refining the scene while idle (${state.idleLevel + 1}/${IDLE_LEVELS.length}: ${lv.step === 1 ? 'every frame' : 'every ' + lv.step + 'nd frame'}, ${lv.tex} texture views)…`;
  try {
    await fuseScene(kfs, placed, { idle: true, step: lv.step, tex: lv.tex, stride: lv.stride }, () => state.work === work && !state.footageBusy && !live.queue.length && !live.busy);
    if (state.work === work) { state.idleLevel++; state.fuseInfo = `${state.fuseInfo.split(' · refined')[0]} · refined ${state.idleLevel}/${IDLE_LEVELS.length} while idle`; }
  } catch (e) { console.error('idle refine', e); state.idleLevel = IDLE_LEVELS.length; }
  state.idleBusy = false; state.dirty = true; updateButtons();
  if (state.refine && state.work === work && state.idleLevel >= IDLE_LEVELS.length) $('status').textContent = 'Refined as far as the frames allow.';
}, 3000);

// ---------- UI ----------
renderer.sizeScale = +(params.get('psize') || 0.6);
$('btnSmall').onclick = () => { renderer.sizeScale = Math.max(0.05, renderer.sizeScale / 1.4); };
$('btnBig').onclick = () => { renderer.sizeScale = Math.min(4, renderer.sizeScale * 1.4); };
$('btnOrient').onclick = () => {
  const order = ['auto', 'portrait', 'landscape'];
  state.orient = order[(order.indexOf(state.orient) + 1) % order.length];
  store('orient', state.orient); updateButtons();
};
$('btnDetail').onclick = () => {
  const order = [140, 196, 266];
  state.detail = order[(Math.max(0, order.indexOf(state.detail)) + 1) % order.length];
  store('detail', state.detail); dropModel(); updateButtons();
  $('status').textContent = `Depth detail ${state.detail}: the depth model is reloaded the next time you start.`;
};
$('btnCompute').onclick = () => {
  const order = ['auto', 'webgpu', 'wasm'];
  state.compute = order[(order.indexOf(state.compute) + 1) % order.length];
  store('compute', state.compute); dropModel(); updateButtons();
  $('status').textContent = `Compute: ${state.compute === 'auto' ? 'automatic (a quick speed test picks GPU or CPU)' : state.compute === 'webgpu' ? 'GPU' : 'CPU'}. Applied the next time you start.`;
};
$('btnEnv').onclick = () => {
  state.env = state.env === 'indoor' ? 'outdoor' : 'indoor';
  store('env', state.env); dropModel(); updateButtons();
  $('status').textContent = `Environment: ${state.env}. The ${state.env} depth model loads the next time you start.`;
};
$('btnFov').onclick = () => {
  const order = ['auto', 55, 60, 65, 70, 75, 80, 85, 90, 100];
  const cur = state.fovAuto ? 'auto' : state.fov, i = order.indexOf(cur);
  const next = order[(i < 0 ? 1 : i + 1) % order.length];
  if (next === 'auto') { state.fovAuto = true; store('fov', ''); } else { state.fovAuto = false; state.fov = next; store('fov', next); }
  updateButtons();
};
$('btnShow').onclick = () => {
  const order = ['planes', 'boxes', 'splats', 'mesh', 'points'];
  state.show = order[(order.indexOf(state.show) + 1) % order.length]; store('show', state.show);
  gaussN = -1; planeN = -1;
  if (state.show === 'mesh') buildMeshView();
  updateButtons();
};
$('btnSam').onclick = () => { state.sam = !state.sam; store('sam', state.sam ? '1' : '0'); updateButtons(); };
$('btnRefine').onclick = () => { state.refine = !state.refine; store('refine', state.refine ? '1' : '0'); state.idleLevel = 0; updateButtons(); };
$('btnTex').onclick = () => { state.tex = !state.tex; store('tex', state.tex ? '1' : '0'); updateButtons(); };
/** The mesh view shows the raw depth of the solved frames (one grid mesh per frame); built when the view is opened. */
function buildMeshView() {
  const kfs = window.birdseye.kfs, placed = window.birdseye.solved;
  state.meshInfo = '';
  if (renderer.mesh.frames.length) { state.meshInfo = `mesh: ${renderer.mesh.frames.length} frames, ${Math.round(renderer.mesh.triangles).toLocaleString()} triangles`; return; }
  if (!kfs || !placed?.length) { state.meshInfo = 'mesh: nothing to show yet (no solved frames)'; return; }
  try {
    const take = Math.min(placed.length, 60);
    for (let t = 0; t < take; t++) {
      const f = placed[Math.floor(t * placed.length / take)], k = kfs[f.i], p = Float32Array.from(f.pose);
      if (!k.rgba) continue;
      let depth = k.depth.map((v) => v * f.scale);
      const proj = perspective(vfov(k.w, k.h), k.w / k.h, 0.05, 100);
      if (k.labels) depth = engine.refine_depth(depth, k.labels, k.dw, k.dh, proj, p);
      const m = build_mesh(depth, k.dw, k.dh, proj, p, MESH_STRIDE, 10, MESH_RATIO);
      renderer.mesh.add(m.verts(), m.indices(), k.rgba, k.w, k.h, p, f.i * 0.1, 0, { keepAll: true });
      m.free();
    }
    state.meshInfo = `mesh: ${renderer.mesh.frames.length} of ${placed.length} frames, ${Math.round(renderer.mesh.triangles).toLocaleString()} triangles`;
  } catch (e) { state.meshInfo = 'mesh failed: ' + e.message; console.error(e); }
}
$('btnMenu').onclick = () => {
  const open = $('menu').hidden;
  $('menu').hidden = !open;
  $('btnMenu').setAttribute('aria-expanded', String(open));
  $('btnMenu').textContent = open ? '✕' : '☰';
};
$('btnFocus').onclick = () => { drone.setFocus(drone.focus === 'camera' ? 'scene' : 'camera'); updateButtons(); };
$('info').onclick = () => { const c = $('info').classList.toggle('c'); $('chev').textContent = c ? '▸' : '▾'; store('info', c ? 'c' : 'x'); };
if (saved('info') === 'x') { $('info').classList.remove('c'); $('chev').textContent = '▾'; }
$('btnSource').onclick = () => { state.source = state.source === 'camera' ? 'file' : 'camera'; store('source', state.source); updateButtons(); };
$('fileFootage').onchange = (e) => {
  const f = e.target.files[0]; e.target.value = '';
  if (f) startLive(f);
};
$('btnLive').onclick = () => {
  if (state.mode === 'live' && !live.file && !live.finishing) finishLive();
  else if (state.mode === 'live' || state.starting) stopLive();
  else if (state.source === 'file') $('fileFootage').click();
  else startLive();
};
$('btnVideo').onclick = () => {
  if (!live.video) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(live.video);
  a.download = `camera-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.${live.video.type.includes('mp4') ? 'mp4' : 'webm'}`;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000);
};
$('btnSave').onclick = async () => {
  try {
    $('status').textContent = (await saveModelToFile('metric', state.env)) ? 'Model saved to a file.' : 'No model downloaded yet. Start once to download it, then save.';
  } catch (e) { $('status').textContent = 'Could not save model: ' + e.message; }
};
$('btnReset').onclick = async () => {
  stopLive(); dropModel();
  await resetModels();
  $('status').textContent = 'All stored models removed. The next start downloads the depth model again.';
};
$('btnLoad').onclick = () => $('fileModel').click();
$('fileModel').onchange = async (e) => {
  const f = e.target.files[0]; e.target.value = '';
  if (!f) return;
  try {
    const slot = await loadModelFromFile(f, slotOf('metric', state.env));
    if (slot.startsWith('metric')) { state.env = slot.split('-')[1]; store('env', state.env); updateButtons(); }
    dropModel();
    $('status').textContent = `Loaded ${f.name} (${(f.size / 1e6).toFixed(1)} MB) as the ${slot} model. It is used the next time you start.`;
  } catch (err) { $('status').textContent = 'Could not load model: ' + err.message; }
};
$('btnClear').onclick = () => { renderer.planes.clear(); gaussN = -1; planeN = -1; engine.clear(); renderer.mesh.clear(); state.trail = []; state.dirty = true; };
$('btnCam').onclick = () => {
  const order = ['chase', 'top', 'orbit'];
  drone.mode = order[(order.indexOf(drone.mode) + 1) % order.length];
  updateButtons();
};
for (const b of document.querySelectorAll('#bar button')) b.addEventListener('pointerdown', (e) => e.stopPropagation());

$('status').textContent = 'Tap "Start camera" for a live view, or open Settings → "Load footage" to build a 3D room from a video.';
updateButtons();
