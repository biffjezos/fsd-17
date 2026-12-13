//! The ground trainer on the graphics card, written directly against WebGPU (the `wgpu` API) with hand-written WGSL kernels: no tensor
//! library, no kernel auto-tuning. The maths is `birdseye_core::convnet` (the same convolutions, loss and Adam), so the CPU reference
//! and these kernels can be compared number for number (`self_test`).
//!
//! Why not the deep-learning library's wgpu backend for this: its convolution and matrix-product kernels are chosen by benchmarking
//! every candidate on the user's card (on the web all candidates run, ten times each, without waiting in between), and one slow
//! candidate on a card that the system resets after about two seconds of work gives "the device is poisoned". Here every dispatch is a
//! small, known kernel, one training step is one submission of about 5 dispatches per layer, and the loss is read back after every
//! step, so the card's queue never holds more than one step.
use birdseye_core::convnet::{
    act_scale, bias_correction, mask_denom_co, offsets, param_count, side, skip_channels, Layer,
    Loss, BETA1, BETA2, EPSILON,
};
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;

/// Threads per workgroup of every kernel.
const GROUP: u32 = 64;

/// The values every kernel gets (a uniform buffer of 16 words).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Uni {
    b: u32,
    cin: u32,
    cout: u32,
    p: u32,
    w_off: u32,
    b_off: u32,
    flag: u32,
    n: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
    /// dilation of the convolution taps (conv kernels only)
    dil: u32,
}

impl Uni {
    fn bytes(&self) -> Vec<u8> {
        let w = [
            self.b,
            self.cin,
            self.cout,
            self.p,
            self.w_off,
            self.b_off,
            self.flag,
            self.n,
            self.f0.to_bits(),
            self.f1.to_bits(),
            self.f2.to_bits(),
            self.f3.to_bits(),
            self.dil,
            0,
            0,
            0,
        ];
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

const PRELUDE: &str = "
struct U { b: u32, cin: u32, cout: u32, p: u32, w_off: u32, b_off: u32, flag: u32, n: u32, f0: f32, f1: f32, f2: f32, f3: f32, dil: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> u: U;
";

/// y = relu(conv3x3(x) + bias): one thread per output element.
const FWD: &str = "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> par: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = g.x;
  if (idx >= u.n) { return; }
  let p = u.p;
  let ox = idx % p; let oy = (idx / p) % p; let o = (idx / (p * p)) % u.cout; let b = idx / (p * p * u.cout);
  var s = par[u.b_off + o];
  for (var i = 0u; i < u.cin; i++) {
    for (var ky = 0u; ky < 3u; ky++) {
      let iy = i32(oy) + (i32(ky) - 1) * i32(u.dil);
      if (iy < 0 || iy >= i32(p)) { continue; }
      for (var kx = 0u; kx < 3u; kx++) {
        let ix = i32(ox) + (i32(kx) - 1) * i32(u.dil);
        if (ix < 0 || ix >= i32(p)) { continue; }
        s += x[((b * u.cin + i) * p + u32(iy)) * p + u32(ix)] * par[u.w_off + ((o * u.cin + i) * 3u + ky) * 3u + kx];
      }
    }
  }
  if (u.flag == 1u) { s = max(s, 0.0); }
  y[idx] = s;
}";

/// Loss element and gradient at the output: flag 0 = L1, 1 = L2; f0 = 1 / denominator.
const LOSS: &str = "
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> target_: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> dy: array<f32>;
@group(0) @binding(5) var<storage, read_write> elem: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let j = g.x;
  if (j >= u.n) { return; }
  let pp = u.p * u.p;
  let m = mask[(j / (u.cout * pp)) * pp + j % pp];
  let d = pred[j] - target_[j];
  var l = abs(d);
  var gr = select(select(0.0, -1.0, d < 0.0), 1.0, d > 0.0);
  if (u.flag == 1u) { l = d * d; gr = 2.0 * d; }
  elem[j] = l * m * u.f0;
  dy[j] = gr * m * u.f0;
}";

/// Sum of the loss elements (one workgroup).
const SUM: &str = "
@group(0) @binding(1) var<storage, read> elem: array<f32>;
@group(0) @binding(2) var<storage, read_write> total: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) l: vec3<u32>) {
  var s = 0.0;
  for (var j = l.x; j < u.n; j += 256u) { s += elem[j]; }
  part[l.x] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h = h / 2u) {
    if (l.x < h) { part[l.x] += part[l.x + h]; }
    workgroupBarrier();
  }
  if (l.x == 0u) { total[0] = part[0]; }
}";

/// Gradient at the layer's input (flag 1: through the ReLU of the previous layer, using its output `xact`).
const BWD_IN: &str = "
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> par: array<f32>;
@group(0) @binding(3) var<storage, read> xact: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = g.x;
  if (idx >= u.n) { return; }
  let p = u.p;
  if (u.flag == 1u && xact[idx] <= 0.0) { dx[idx] = 0.0; return; }
  let ix = idx % p; let iy = (idx / p) % p; let i = (idx / (p * p)) % u.cin; let b = idx / (p * p * u.cin);
  var s = 0.0;
  for (var o = 0u; o < u.cout; o++) {
    for (var ky = 0u; ky < 3u; ky++) {
      let oy = i32(iy) - (i32(ky) - 1) * i32(u.dil);
      if (oy < 0 || oy >= i32(p)) { continue; }
      for (var kx = 0u; kx < 3u; kx++) {
        let ox = i32(ix) - (i32(kx) - 1) * i32(u.dil);
        if (ox < 0 || ox >= i32(p)) { continue; }
        s += dy[((b * u.cout + o) * p + u32(oy)) * p + u32(ox)] * par[u.w_off + ((o * u.cin + i) * 3u + ky) * 3u + kx];
      }
    }
  }
  dx[idx] = s;
}";

/// Gradient of the weights (first `cout*cin*9` threads) and of the biases (the next `cout`).
const BWD_W: &str = "
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = g.x;
  if (idx >= u.n) { return; }
  let p = u.p;
  let nw = u.cout * u.cin * 9u;
  var s = 0.0;
  if (idx < nw) {
    let o = idx / (u.cin * 9u); let i = (idx / 9u) % u.cin; let ky = (idx / 3u) % 3u; let kx = idx % 3u;
    for (var b = 0u; b < u.b; b++) {
      for (var oy = 0u; oy < p; oy++) {
        let iy = i32(oy) + (i32(ky) - 1) * i32(u.dil);
        if (iy < 0 || iy >= i32(p)) { continue; }
        for (var ox = 0u; ox < p; ox++) {
          let ix = i32(ox) + (i32(kx) - 1) * i32(u.dil);
          if (ix < 0 || ix >= i32(p)) { continue; }
          s += dy[((b * u.cout + o) * p + oy) * p + ox] * x[((b * u.cin + i) * p + u32(iy)) * p + u32(ix)];
        }
      }
    }
    grad[u.w_off + idx] = s;
  } else {
    let o = idx - nw;
    for (var b = 0u; b < u.b; b++) {
      for (var k = 0u; k < p * p; k++) { s += dy[(b * u.cout + o) * p * p + k]; }
    }
    grad[u.b_off + o] = s;
  }
}";

/// The WGSL that reads one value of a picture of side `side` (a buffer of `nchan` channels) at the pixel (x, y) of a picture of side `q`:
/// a block average when the source is bigger, a copy of the covering pixel when it is smaller (the same as `convnet::resample`).
fn sample_wgsl(buf: &str, out: &str, side: &str, nchan: &str, ch: &str) -> String {
    format!(
        "
    if ({side} == q) {{
      {out} = {buf}[((b * {nchan} + {ch}) * q + y) * q + x];
    }} else if ({side} > q) {{
      let f = {side} / q;
      var acc = 0.0;
      for (var j = 0u; j < f; j++) {{
        for (var i = 0u; i < f; i++) {{
          acc += {buf}[((b * {nchan} + {ch}) * {side} + y * f + j) * {side} + x * f + i];
        }}
      }}
      {out} = acc / f32(f * f);
    }} else {{
      let f = q / {side};
      {out} = {buf}[((b * {nchan} + {ch}) * {side} + y / f) * {side} + x / f];
    }}"
    )
}

/// The input of a layer that works at another scale or has a skip connection: the previous output (u.cout channels, side u.w_off) and the
/// skip output (the other `u.cin - u.cout` channels, side u.b_off) resampled to the layer's side `u.p`, channels after channels.
fn gather_source() -> String {
    let prev = sample_wgsl("prev", "v", "u.w_off", "u.cout", "c");
    let skip = sample_wgsl("skip_", "v", "u.b_off", "(u.cin - u.cout)", "(c - u.cout)");
    format!(
        "
@group(0) @binding(1) var<storage, read> prev: array<f32>;
@group(0) @binding(2) var<storage, read> skip_: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let idx = g.x;
  if (idx >= u.n) {{ return; }}
  let q = u.p;
  let x = idx % q; let y = (idx / q) % q; let c = (idx / (q * q)) % u.cin; let b = idx / (q * q * u.cin);
  var v = 0.0;
  if (c < u.cout) {{ {prev} }} else {{ {skip} }}
  dst[idx] = v;
}}"
    )
}

/// The gradient of the gather: `g` (u.cin channels of side u.p) goes back to a source picture of u.cout channels and side u.b_off, taking
/// the channels from u.w_off on; flag 1 adds to what is already there.
const SCATTER: &str = "
@group(0) @binding(1) var<storage, read> g_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> dest: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = g.x;
  if (idx >= u.n) { return; }
  let ds = u.b_off; let q = u.p;
  let x = idx % ds; let y = (idx / ds) % ds; let c = (idx / (ds * ds)) % u.cout; let b = idx / (ds * ds * u.cout);
  let base = (b * u.cin + u.w_off + c) * q * q;
  var v = 0.0;
  if (ds == q) {
    v = g_in[base + y * q + x];
  } else if (ds > q) {
    let f = ds / q;
    v = g_in[base + (y / f) * q + x / f] / f32(f * f);
  } else {
    let f = q / ds;
    for (var j = 0u; j < f; j++) {
      for (var i = 0u; i < f; i++) { v += g_in[base + (y * f + j) * q + x * f + i]; }
    }
  }
  if (u.flag == 1u) { dest[idx] = dest[idx] + v; } else { dest[idx] = v; }
}";

/// The ReLU's gradient: zero where the layer's output was not positive.
const RELU_MASK: &str = "
@group(0) @binding(1) var<storage, read> act: array<f32>;
@group(0) @binding(2) var<storage, read_write> dy: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let k = g.x;
  if (k >= u.n) { return; }
  if (act[k] <= 0.0) { dy[k] = 0.0; }
}";

/// Adam: f0 = learning rate, f1 / f2 = bias corrections of the first and second moment, f3 = epsilon; the betas are the constants of
/// `birdseye_core::convnet`.
fn adam_source() -> String {
    format!(
        "
@group(0) @binding(1) var<storage, read_write> par: array<f32>;
@group(0) @binding(2) var<storage, read> grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> mom: array<f32>;
@group(0) @binding(4) var<storage, read_write> vel: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let k = g.x;
  if (k >= u.n) {{ return; }}
  let gr = grad[k];
  let m = {BETA1:?} * mom[k] + (1.0 - {BETA1:?}) * gr;
  let v = {BETA2:?} * vel[k] + (1.0 - {BETA2:?}) * gr * gr;
  mom[k] = m;
  vel[k] = v;
  par[k] = par[k] - u.f0 * (m * u.f1) / (sqrt(v * u.f2) + u.f3);
}}"
    )
}

/// A one-shot signal a callback sets and a task awaits.
#[derive(Default)]
pub struct Shared {
    done: Option<Result<(), String>>,
    waker: Option<Waker>,
}
#[derive(Clone, Default)]
pub struct Signal(Arc<Mutex<Shared>>);

impl Signal {
    pub fn fire(&self, r: Result<(), String>) {
        let mut s = self.0.lock().expect("signal");
        s.done = Some(r);
        if let Some(w) = s.waker.take() {
            w.wake();
        }
    }
}
impl Future for Signal {
    type Output = Result<(), String>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut s = self.0.lock().expect("signal");
        match s.done.take() {
            Some(r) => Poll::Ready(r),
            None => {
                s.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// One compute kernel with its bind group.
struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    threads: u32,
}

/// The net, its optimizer and every buffer on the graphics card.
pub struct GpuNet {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layers: Vec<Layer>,
    b: usize,
    p: usize,
    params: wgpu::Buffer,
    input: wgpu::Buffer,
    target: wgpu::Buffer,
    mask: wgpu::Buffer,
    forward: Vec<Pass>,
    loss: Pass,
    sum: Pass,
    backward: Vec<Pass>,
    adam: Pass,
    total: wgpu::Buffer,
    read_loss: wgpu::Buffer,
    read_params: wgpu::Buffer,
    steps: Cell<u32>,
    lost: Arc<Mutex<Option<String>>>,
    pub adapter: String,
}

fn err<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{what}: {e:?}")
}

impl GpuNet {
    /// Starts the graphics card and uploads the start weights (flat, `convnet::offsets` order).
    pub async fn new(layers: &[Layer], b: usize, p: usize, start: &[f32]) -> Result<Self, String> {
        if start.len() != param_count(layers) {
            return Err(format!(
                "{} start weights for a net of {}",
                start.len(),
                param_count(layers)
            ));
        }
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(err("no WebGPU adapter"))?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("trainer"),
                ..Default::default()
            })
            .await
            .map_err(err("WebGPU device"))?;
        // a lost device is reported with the system's own reason, never answered with another backend
        let lost = Arc::new(Mutex::new(None));
        let l2 = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            *l2.lock().expect("lost") = Some(format!("graphics device lost ({reason:?}): {msg}"));
        });

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buf = |label: &str, floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (floats.max(1) * 4) as u64,
                usage: storage,
                mapped_at_creation: false,
            })
        };
        let n_par = param_count(layers);
        let (pp, ln) = (p * p, layers.len());
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &start
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            usage: storage,
        });
        let grad = buf("grad", n_par);
        let (mom, vel) = (buf("m", n_par), buf("v", n_par));
        // activations: acts[0] is the input, acts[l + 1] the output of layer l (at that layer's scale); dacts are their gradients
        let act_floats = |l: usize| {
            if l == 0 {
                b * layers[0].cin * pp
            } else {
                let q = side(p, layers[l - 1].scale);
                b * layers[l - 1].cout * q * q
            }
        };
        let acts: Vec<wgpu::Buffer> = (0..=ln).map(|l| buf("act", act_floats(l))).collect();
        let dacts: Vec<Option<wgpu::Buffer>> = (0..=ln)
            .map(|l| (l > 0).then(|| buf("dact", act_floats(l))))
            .collect();
        // a layer that works at another scale than the previous one, or has a skip connection, reads a gathered copy
        let gathers =
            |i: usize| i > 0 && (layers[i].skip > 0 || layers[i].scale != act_scale(layers, i));
        let gathered: Vec<Option<wgpu::Buffer>> = (0..ln)
            .map(|i| {
                gathers(i).then(|| {
                    let q = side(p, layers[i].scale);
                    buf("gathered input", b * layers[i].cin * q * q)
                })
            })
            .collect();
        let dinp_floats = (1..ln)
            .map(|i| {
                let q = side(p, layers[i].scale);
                b * layers[i].cin * q * q
            })
            .max()
            .unwrap_or(0);
        let dinp = buf("input gradient", dinp_floats);
        let co = layers[ln - 1].cout;
        let target = buf("target", b * co * pp);
        let mask = buf("mask", b * pp);
        let elem = buf("loss elements", b * co * pp);
        let total = buf("loss", 1);
        let read = |label: &str, floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (floats * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let read_loss = read("read loss", 1);
        let read_params = read("read params", n_par);

        let pipeline = |name: &str, body: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(format!("{PRELUDE}{body}").into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pass =
            |pl: &wgpu::ComputePipeline, uni: Uni, bufs: &[&wgpu::Buffer], threads: usize| {
                let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("uniform"),
                    contents: &uni.bytes(),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
                let mut entries = vec![wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }];
                for (k, bf) in bufs.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry {
                        binding: k as u32 + 1,
                        resource: bf.as_entire_binding(),
                    });
                }
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pl.get_bind_group_layout(0),
                    entries: &entries,
                });
                Pass {
                    pipeline: pl.clone(),
                    group,
                    uniform,
                    threads: threads as u32,
                }
            };

        let (fwd_pl, loss_pl, sum_pl, bin_pl, bw_pl) = (
            pipeline("conv forward", FWD),
            pipeline("loss", LOSS),
            pipeline("sum", SUM),
            pipeline("conv backward input", BWD_IN),
            pipeline("conv backward weights", BWD_W),
        );
        let adam_pl = pipeline("adam", &adam_source());
        let (gather_pl, scatter_pl, mask_pl) = (
            pipeline("gather", &gather_source()),
            pipeline("scatter", SCATTER),
            pipeline("relu mask", RELU_MASK),
        );
        let offs = offsets(layers);
        let layer_uni = |l: usize, n: usize, flag: u32| Uni {
            b: b as u32,
            cin: layers[l].cin as u32,
            cout: layers[l].cout as u32,
            p: side(p, layers[l].scale) as u32,
            w_off: offs[l].0 as u32,
            b_off: offs[l].1 as u32,
            flag,
            n: n as u32,
            dil: layers[l].dil as u32,
            ..Default::default()
        };
        // the buffer layer `i` convolves: its gathered copy, or the previous output itself
        let x_buf = |i: usize| gathered[i].as_ref().unwrap_or(&acts[i]);
        let mut forward = Vec::new();
        for l in 0..ln {
            let q = side(p, layers[l].scale);
            if let Some(inp) = &gathered[l] {
                let skip_src = if layers[l].skip > 0 {
                    &acts[layers[l].skip]
                } else {
                    &acts[l]
                };
                let (cp, cs) = (
                    layers[l].cin - skip_channels(layers, l),
                    skip_channels(layers, l),
                );
                debug_assert_eq!(cp + cs, layers[l].cin);
                let n = b * layers[l].cin * q * q;
                forward.push(pass(
                    &gather_pl,
                    Uni {
                        b: b as u32,
                        cin: layers[l].cin as u32,
                        cout: cp as u32,
                        p: q as u32,
                        w_off: side(p, act_scale(layers, l)) as u32,
                        b_off: if layers[l].skip > 0 {
                            side(p, layers[layers[l].skip - 1].scale) as u32
                        } else {
                            1
                        },
                        n: n as u32,
                        ..Default::default()
                    },
                    &[&acts[l], skip_src, inp],
                    n,
                ));
            }
            let n = b * layers[l].cout * q * q;
            forward.push(pass(
                &fwd_pl,
                layer_uni(l, n, u32::from(layers[l].relu)),
                &[x_buf(l), &params, &acts[l + 1]],
                n,
            ));
        }
        let n_out = b * co * pp;
        let dy_out = dacts[ln].as_ref().expect("output gradient");
        let loss = pass(
            &loss_pl,
            Uni {
                b: b as u32,
                p: p as u32,
                cout: co as u32,
                n: n_out as u32,
                ..Default::default()
            },
            &[&acts[ln], &target, &mask, dy_out, &elem],
            n_out,
        );
        let sum = pass(
            &sum_pl,
            Uni {
                n: n_out as u32,
                ..Default::default()
            },
            &[&elem, &total],
            256,
        );
        let mut backward = Vec::new();
        // a gradient buffer is written (not added to) by the first layer that reaches it
        let mut written = vec![false; ln + 1];
        written[ln] = true;
        for l in (0..ln).rev() {
            let q = side(p, layers[l].scale);
            let dy = dacts[l + 1].as_ref().expect("gradient");
            if layers[l].relu {
                let n = b * layers[l].cout * q * q;
                backward.push(pass(
                    &mask_pl,
                    Uni {
                        n: n as u32,
                        ..Default::default()
                    },
                    &[&acts[l + 1], dy],
                    n,
                ));
            }
            let nw = layers[l].weights() + layers[l].cout;
            backward.push(pass(
                &bw_pl,
                layer_uni(l, nw, 0),
                &[dy, x_buf(l), &grad],
                nw,
            ));
            if l == 0 {
                continue;
            }
            let n = b * layers[l].cin * q * q;
            if gathered[l].is_none() && !written[l] {
                // nothing to resample and nobody added to this gradient yet: the convolution writes it directly
                let dx = dacts[l].as_ref().expect("gradient");
                backward.push(pass(
                    &bin_pl,
                    layer_uni(l, n, 0),
                    &[dy, &params, &acts[l], dx],
                    n,
                ));
                written[l] = true;
                continue;
            }
            backward.push(pass(
                &bin_pl,
                layer_uni(l, n, 0),
                &[dy, &params, &acts[l], &dinp],
                n,
            ));
            let cs = skip_channels(layers, l);
            let cp = layers[l].cin - cs;
            let mut scatter = |dest: usize, from: usize, chans: usize, dest_side: usize| {
                let dn = b * chans * dest_side * dest_side;
                backward.push(pass(
                    &scatter_pl,
                    Uni {
                        b: b as u32,
                        cin: layers[l].cin as u32,
                        cout: chans as u32,
                        p: q as u32,
                        w_off: from as u32,
                        b_off: dest_side as u32,
                        flag: u32::from(written[dest]),
                        n: dn as u32,
                        ..Default::default()
                    },
                    &[&dinp, dacts[dest].as_ref().expect("gradient")],
                    dn,
                ));
                written[dest] = true;
            };
            scatter(l, 0, cp, side(p, act_scale(layers, l)));
            if layers[l].skip > 0 {
                let k = layers[l].skip;
                scatter(k, cp, cs, side(p, layers[k - 1].scale));
            }
        }
        let adam = pass(
            &adam_pl,
            Uni {
                n: n_par as u32,
                ..Default::default()
            },
            &[&params, &grad, &mom, &vel],
            n_par,
        );
        for ps in forward.iter().chain(&backward).chain([&loss, &adam]) {
            let groups = ps.threads.div_ceil(GROUP);
            if groups > 65_535 {
                return Err(format!(
                    "a kernel needs {groups} workgroups (more than the 65,535 a card allows): use a smaller batch or picture"
                ));
            }
        }
        let input = acts.into_iter().next().expect("input buffer");
        Ok(Self {
            device,
            queue,
            layers: layers.to_vec(),
            b,
            p,
            params,
            input,
            target,
            mask,
            forward,
            loss,
            sum,
            backward,
            adam,
            total,
            read_loss,
            read_params,
            steps: Cell::new(0),
            lost,
            adapter: adapter_name,
        })
    }

    /// An error with the system's reason when the card was reset (the reason arrives with the lost-device callback).
    fn explain(&self, e: String) -> String {
        match self.lost.lock().expect("lost").as_ref() {
            Some(reason) => format!("{reason} ({e})"),
            None => e,
        }
    }

    fn run(&self, enc: &mut wgpu::CommandEncoder, passes: &[&Pass]) {
        for ps in passes {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_pipeline(&ps.pipeline);
            cp.set_bind_group(0, &ps.group, &[]);
            cp.dispatch_workgroups(ps.threads.div_ceil(GROUP).max(1), 1, 1);
        }
    }

    /// Waits until the buffer is mapped, hands the floats to `f`, unmaps.
    async fn read<T>(&self, buf: &wgpu::Buffer, f: impl FnOnce(&[f32]) -> T) -> Result<T, String> {
        let sig = Signal::default();
        let s2 = sig.clone();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            s2.fire(r.map_err(|e| format!("{e:?}")))
        });
        // the browser calls back from its event loop; a native device only calls back while it is polled
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| self.explain(format!("{e:?}")))?;
        sig.await.map_err(|e| self.explain(e))?;
        let out = {
            let view = buf
                .slice(..)
                .get_mapped_range()
                .map_err(|e| self.explain(format!("{e:?}")))?;
            let floats: Vec<f32> = view
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            f(&floats)
        };
        buf.unmap();
        Ok(out)
    }

    /// One training step on one batch: input (b x cin x p x p), target (b x 3 x p x p), mask (b x p x p). Returns the loss before the update.
    /// The step is one submission and is waited for, so nothing else is queued on the card.
    pub async fn step(
        &self,
        data: (&[f32], &[f32], &[f32]),
        kind: Loss,
        lr: f32,
    ) -> Result<f32, String> {
        let (x, t, m) = data;
        let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        self.queue.write_buffer(&self.input, 0, &bytes(x));
        self.queue.write_buffer(&self.target, 0, &bytes(t));
        self.queue.write_buffer(&self.mask, 0, &bytes(m));
        let co = self.layers.last().map_or(3, |l| l.cout);
        let denom = mask_denom_co(m, co);
        let mut lu = Uni {
            b: self.b as u32,
            p: self.p as u32,
            cout: co as u32,
            n: (self.b * co * self.p * self.p) as u32,
            flag: u32::from(kind == Loss::L2),
            f0: 1.0 / denom,
            ..Default::default()
        };
        self.queue.write_buffer(&self.loss.uniform, 0, &lu.bytes());
        self.steps.set(self.steps.get() + 1);
        let (c1, c2) = bias_correction(self.steps.get());
        lu = Uni {
            n: param_count(&self.layers) as u32,
            f0: lr,
            f1: c1,
            f2: c2,
            f3: EPSILON,
            ..Default::default()
        };
        self.queue.write_buffer(&self.adam.uniform, 0, &lu.bytes());

        let mut enc = self.device.create_command_encoder(&Default::default());
        self.run(&mut enc, &self.forward.iter().collect::<Vec<_>>());
        self.run(&mut enc, &[&self.loss, &self.sum]);
        enc.copy_buffer_to_buffer(&self.total, 0, &self.read_loss, 0, 4);
        self.run(&mut enc, &self.backward.iter().collect::<Vec<_>>());
        self.run(&mut enc, &[&self.adam]);
        self.queue.submit([enc.finish()]);
        self.read(&self.read_loss, |f| f[0]).await
    }

    /// The weights, read back (flat, `convnet::offsets` order).
    pub async fn weights(&self) -> Result<Vec<f32>, String> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(
            &self.params,
            0,
            &self.read_params,
            0,
            (param_count(&self.layers) * 4) as u64,
        );
        self.queue.submit([enc.finish()]);
        self.read(&self.read_params, <[f32]>::to_vec).await
    }
}
