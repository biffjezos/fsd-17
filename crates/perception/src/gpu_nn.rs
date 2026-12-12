//! Runs a planned network (`fsd_nn::plan::Plan`) on the graphics card with hand-written WGSL kernels: no tensor library, no kernel
//! auto-tuning. Every operator is one known kernel; the work is cut into submissions of bounded size that are waited for one after the
//! other, so the card is never handed seconds of work in one go (the system resets a card that does not answer for about two seconds,
//! which the deep-learning library's auto-tuning triggered: "the device is poisoned").
//!
//! Buffers: one per weight, activations reuse each other's buffers once their last reader has run (a reshape is the same buffer).
use crate::gpu_train::Signal;
use fsd_nn::ops::{bstrides, Bin, Op, Un};
use fsd_nn::plan::{Plan, Src};
use fsd_nn::tensor::strides;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

/// Threads per workgroup.
const GROUP: u32 = 64;
/// Workgroups along x of a dispatch (more go to y), so x * GROUP is the row length of the 2D grid used by `gi` in the kernels.
const WG_X: u32 = 4096;
/// A submission holds at most this many multiply-adds (about a few ms on a card, seconds only on the slowest software adapter).
const BUDGET_MACS: f64 = 120e6;
/// ... and at most this many dispatches.
const BUDGET_PASSES: usize = 48;
const WORDS: usize = 24;

fn err<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{what}: {e:?}")
}

const PRELUDE: &str = "
struct U { v: array<vec4<u32>, 6> }
@group(0) @binding(0) var<uniform> u: U;
fn ui(i: u32) -> u32 { return u.v[i / 4u][i % 4u]; }
fn uf(i: u32) -> f32 { return bitcast<f32>(ui(i)); }
fn gi(g: vec3<u32>) -> u32 { return g.y * 262144u + g.x; }
";

/// The kernels. Word 0 of every uniform is the number of threads that have work.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    Conv,
    ConvT,
    MatMul,
    Transpose,
    Binary,
    Unary,
    Softmax,
    LayerNorm,
    ReduceMean,
    Resize,
    Slice,
    Concat,
}

const ALL_KINDS: [Kind; 12] = [
    Kind::Conv,
    Kind::ConvT,
    Kind::MatMul,
    Kind::Transpose,
    Kind::Binary,
    Kind::Unary,
    Kind::Softmax,
    Kind::LayerNorm,
    Kind::ReduceMean,
    Kind::Resize,
    Kind::Slice,
    Kind::Concat,
];

fn source(k: Kind) -> &'static str {
    match k {
        // words: 2 cin, 3 h, 4 w, 5 cout, 6 oh, 7 ow, 8 kh, 9 kw, 10 sh, 11 sw, 12 ph, 13 pw, 14 dh, 15 dw, 16 group, 17 has bias
        Kind::Conv => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let cin = ui(2u); let h = ui(3u); let wd = ui(4u); let cout = ui(5u); let oh = ui(6u); let ow = ui(7u);
  let kh = ui(8u); let kw = ui(9u); let sh = ui(10u); let sw = ui(11u);
  let ph = i32(ui(12u)); let pw = i32(ui(13u)); let dh = ui(14u); let dw = ui(15u); let group = ui(16u);
  let ox = idx % ow; let oy = (idx / ow) % oh; let oc = (idx / (ow * oh)) % cout; let b = idx / (ow * oh * cout);
  let cg = cin / group; let g0 = oc / (cout / group);
  var s = 0.0;
  if (ui(17u) == 1u) { s = bias[oc]; }
  for (var icg = 0u; icg < cg; icg++) {
    let xb = (b * cin + g0 * cg + icg) * h * wd;
    let wb = (oc * cg + icg) * kh * kw;
    for (var ky = 0u; ky < kh; ky++) {
      let iy = i32(oy * sh + ky * dh) - ph;
      if (iy < 0 || iy >= i32(h)) { continue; }
      for (var kx = 0u; kx < kw; kx++) {
        let ix = i32(ox * sw + kx * dw) - pw;
        if (ix < 0 || ix >= i32(wd)) { continue; }
        s += x[xb + u32(iy) * wd + u32(ix)] * w[wb + ky * kw + kx];
      }
    }
  }
  y[idx] = s;
}"
        }
        // words: 2 cin, 3 h, 4 w, 5 cout, 6 kh, 7 kw (= stride), 8 has bias
        Kind::ConvT => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let cin = ui(2u); let h = ui(3u); let wd = ui(4u); let cout = ui(5u); let kh = ui(6u); let kw = ui(7u);
  let ow = wd * kw; let oh = h * kh;
  let ox = idx % ow; let oy = (idx / ow) % oh; let oc = (idx / (ow * oh)) % cout; let b = idx / (ow * oh * cout);
  let iy = oy / kh; let ky = oy % kh; let ix = ox / kw; let kx = ox % kw;
  var s = 0.0;
  if (ui(8u) == 1u) { s = bias[oc]; }
  for (var ic = 0u; ic < cin; ic++) {
    s += x[((b * cin + ic) * h + iy) * wd + ix] * w[((ic * cout + oc) * kh + ky) * kw + kx];
  }
  y[idx] = s;
}"
        }
        // words: 2 m, 3 n, 4 k, 5..7 batch dims, 8..10 a batch strides, 11..13 b batch strides, 14 a row stride, 15 a k stride,
        // 16 b k stride, 17 b column stride, 18 has c, 19 c row stride, 20 c column stride, 21 alpha, 22 beta
        Kind::MatMul => {
            "
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> c: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let m = ui(2u); let n = ui(3u); let k = ui(4u);
  let row = wg.y * 16u + l.y; let col = wg.x * 16u + l.x;
  let bt = wg.z;
  let i2 = bt % ui(7u); let i1 = (bt / ui(7u)) % ui(6u); let i0 = bt / (ui(7u) * ui(6u));
  let ao = i0 * ui(8u) + i1 * ui(9u) + i2 * ui(10u);
  let bo = i0 * ui(11u) + i1 * ui(12u) + i2 * ui(13u);
  let sam = ui(14u); let sak = ui(15u); let sbk = ui(16u); let sbn = ui(17u);
  var s = 0.0;
  for (var t = 0u; t < k; t += 16u) {
    var av = 0.0;
    if (row < m && t + l.x < k) { av = a[ao + row * sam + (t + l.x) * sak]; }
    ta[l.y * 16u + l.x] = av;
    var bv = 0.0;
    if (t + l.y < k && col < n) { bv = b[bo + (t + l.y) * sbk + col * sbn]; }
    tb[l.y * 16u + l.x] = bv;
    workgroupBarrier();
    for (var q = 0u; q < 16u; q++) { s += ta[l.y * 16u + q] * tb[q * 16u + l.x]; }
    workgroupBarrier();
  }
  if (row < m && col < n) {
    s = s * uf(21u);
    if (ui(18u) == 1u) { s += uf(22u) * c[row * ui(19u) + col * ui(20u)]; }
    y[(bt * m + row) * n + col] = s;
  }
}"
        }
        // words: 2..5 output dims, 6..9 input strides in output order
        Kind::Transpose => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  var r = idx; var off = 0u;
  for (var d = 3; d >= 0; d--) {
    let dim = ui(2u + u32(d));
    off += (r % dim) * ui(6u + u32(d));
    r = r / dim;
  }
  y[idx] = x[off];
}"
        }
        // words: 2 op, 3..6 output dims, 7..10 a strides, 11..14 b strides
        Kind::Binary => {
            "
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  var r = idx; var ao = 0u; var bo = 0u;
  for (var d = 3; d >= 0; d--) {
    let dim = ui(3u + u32(d));
    let i = r % dim;
    ao += i * ui(7u + u32(d));
    bo += i * ui(11u + u32(d));
    r = r / dim;
  }
  let p = a[ao]; let q = b[bo];
  var v = 0.0;
  switch (ui(2u)) {
    case 0u: { v = p + q; }
    case 1u: { v = p - q; }
    case 2u: { v = p * q; }
    case 3u: { v = p / q; }
    default: { if (q == 2.0) { v = p * p; } else { v = pow(p, q); } }
  }
  y[idx] = v;
}"
        }
        // words: 2 op
        Kind::Unary => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
fn erf_(x: f32) -> f32 {
  let z = abs(x);
  let t = 1.0 / (1.0 + 0.5 * z);
  let poly = -z * z - 1.2655122 + t * (1.0000237 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.135204 + t * (1.4885159 + t * (-0.8221522 + t * 0.17087277))))))));
  let r = 1.0 - t * exp(poly);
  if (x >= 0.0) { return r; }
  return -r;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let v = x[idx];
  var o = 0.0;
  switch (ui(2u)) {
    case 0u: { o = sqrt(v); }
    case 1u: { o = erf_(v); }
    case 2u: { o = max(v, 0.0); }
    default: { o = 1.0 / (1.0 + exp(-v)); }
  }
  y[idx] = o;
}"
        }
        // words: 2 row length
        Kind::Softmax => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let n = ui(2u); let base = idx * n;
  var mx = x[base];
  for (var i = 1u; i < n; i++) { mx = max(mx, x[base + i]); }
  var s = 0.0;
  for (var i = 0u; i < n; i++) { let e = exp(x[base + i] - mx); y[base + i] = e; s += e; }
  for (var i = 0u; i < n; i++) { y[base + i] = y[base + i] / s; }
}"
        }
        // words: 2 row length, 3 epsilon
        Kind::LayerNorm => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> bi: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let n = ui(2u); let base = idx * n;
  var mean = 0.0;
  for (var i = 0u; i < n; i++) { mean += x[base + i]; }
  mean = mean / f32(n);
  var v = 0.0;
  for (var i = 0u; i < n; i++) { let d = x[base + i] - mean; v += d * d; }
  let inv = 1.0 / sqrt(v / f32(n) + uf(3u));
  for (var i = 0u; i < n; i++) { y[base + i] = (x[base + i] - mean) * inv * sc[i] + bi[i]; }
}"
        }
        // words: 2 row length
        Kind::ReduceMean => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let n = ui(2u); let base = idx * n;
  var s = 0.0;
  for (var i = 0u; i < n; i++) { s += x[base + i]; }
  y[idx] = s / f32(n);
}"
        }
        // words: 2 height, 3 width, 4 out height, 5 out width, 6 align corners
        Kind::Resize => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
fn src(o: u32, osz: u32, isz: u32) -> f32 {
  if (ui(6u) == 1u) {
    if (osz == 1u) { return 0.0; }
    return f32(o) * f32(isz - 1u) / f32(osz - 1u);
  }
  return max((f32(o) + 0.5) * f32(isz) / f32(osz) - 0.5, 0.0);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let ih = ui(2u); let iw = ui(3u); let oh = ui(4u); let ow = ui(5u);
  let ox = idx % ow; let oy = (idx / ow) % oh; let p = idx / (ow * oh);
  let sy = src(oy, oh, ih); let sx = src(ox, ow, iw);
  let fyl = floor(sy); let fxl = floor(sx);
  let y0 = min(u32(fyl), ih - 1u); let x0 = min(u32(fxl), iw - 1u);
  let y1 = min(y0 + 1u, ih - 1u); let x1 = min(x0 + 1u, iw - 1u);
  let fy = sy - fyl; let fx = sx - fxl;
  let base = p * ih * iw;
  let top = x[base + y0 * iw + x0] * (1.0 - fx) + x[base + y0 * iw + x1] * fx;
  let bot = x[base + y1 * iw + x0] * (1.0 - fx) + x[base + y1 * iw + x1] * fx;
  y[idx] = top * (1.0 - fy) + bot * fy;
}"
        }
        // words: 2..5 output dims, 6..9 input strides (already times the step), 10 input offset
        Kind::Slice => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  var r = idx; var off = ui(10u);
  for (var d = 3; d >= 0; d--) {
    let dim = ui(2u + u32(d));
    off += (r % dim) * ui(6u + u32(d));
    r = r / dim;
  }
  y[idx] = x[off];
}"
        }
        // words: 2 input axis length, 3 inner size, 4 output axis length, 5 offset along the output axis (one pass per input)
        Kind::Concat => {
            "
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = gi(g);
  if (idx >= ui(0u)) { return; }
  let ain = ui(2u); let inner = ui(3u);
  let i = idx % inner; let a = (idx / inner) % ain; let o = idx / (inner * ain);
  y[(o * ui(4u) + ui(5u) + a) * inner + i] = x[idx];
}"
        }
    }
}

/// The uniform of one pass.
#[derive(Default)]
struct Words([u32; WORDS]);
impl Words {
    fn u(&mut self, i: usize, v: usize) -> &mut Self {
        self.0[i] = v as u32;
        self
    }
    fn f(&mut self, i: usize, v: f32) -> &mut Self {
        self.0[i] = v.to_bits();
        self
    }
    fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// Where a pass reads and writes: weight buffers or activation buffers.
#[derive(Clone, Copy, Debug)]
enum Buf {
    Weight(usize),
    Act(usize),
}

/// One dispatch, described before the card is involved.
struct Draft {
    kind: Kind,
    words: Words,
    reads: Vec<Buf>,
    write: usize,
    threads: usize,
    /// the dispatch grid when the kernel is not one thread per output element
    grid: Option<(u32, u32, u32)>,
    macs: f64,
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    wg: (u32, u32, u32),
    macs: f64,
}

fn pad4(v: &[usize], fill: usize) -> [usize; 4] {
    let mut o = [fill; 4];
    let off = 4 - v.len();
    o[off..].copy_from_slice(v);
    o
}

/// The dispatches of one step, or an error that names what is not supported.
fn draft_step(
    plan: &Plan,
    si: usize,
    buf_of: &[usize],
    cost: impl Fn(&Op, &[Vec<usize>], &[usize]) -> f64,
) -> Result<Vec<Draft>, String> {
    let step = &plan.steps[si];
    let shape_of = |s: &Src| -> Vec<usize> {
        match s {
            Src::Const(c) => plan.consts[*c].shape.clone(),
            Src::Value(v) => plan.value_shapes[*v].clone(),
        }
    };
    let rd = |s: &Src| -> Buf {
        match s {
            Src::Const(c) => Buf::Weight(*c),
            Src::Value(v) => Buf::Act(buf_of[*v]),
        }
    };
    let shapes: Vec<Vec<usize>> = step.inputs.iter().map(&shape_of).collect();
    let out = &step.out_shape;
    let write = buf_of[step.out];
    let n_out: usize = out.iter().product();
    let macs = cost(&step.op, &shapes, out);
    let mut w = Words::default();
    let mk = |kind, words: Words, reads: Vec<Buf>, threads: usize, macs| Draft {
        kind,
        words,
        reads,
        write,
        threads,
        grid: None,
        macs,
    };
    Ok(match &step.op {
        Op::Reshape { .. } => vec![],
        Op::Conv {
            group: 1,
            stride: [1, 1],
            pad: [0, 0, 0, 0],
            dil: [1, 1],
        } if shapes[1][2] == 1 && shapes[1][3] == 1 => {
            // a 1x1 convolution is a matrix product per picture: out[cout, pixels] = w[cout, cin] * x[cin, pixels]
            let (x, wt) = (&shapes[0], &shapes[1]);
            let (cout, cin, px) = (wt[0], wt[1], x[2] * x[3]);
            w.u(0, n_out)
                .u(2, cout)
                .u(3, px)
                .u(4, cin)
                .u(5, 1)
                .u(6, 1)
                .u(7, x[0])
                .u(13, cin * px)
                .u(14, cin)
                .u(15, 1)
                .u(16, px)
                .u(17, 1)
                .f(21, 1.0)
                .f(22, 1.0);
            let mut reads = vec![rd(&step.inputs[1]), rd(&step.inputs[0])];
            if let Some(bias) = step.inputs.get(2) {
                w.u(18, 1).u(19, 1).u(20, 0);
                reads.push(rd(bias));
            } else {
                reads.push(Buf::Weight(usize::MAX));
            }
            let mut d = mk(Kind::MatMul, w, reads, n_out, macs);
            d.grid = Some((
                px.div_ceil(16) as u32,
                cout.div_ceil(16) as u32,
                x[0] as u32,
            ));
            vec![d]
        }
        Op::Conv {
            group,
            stride,
            pad,
            dil,
        } => {
            let (x, wt) = (&shapes[0], &shapes[1]);
            w.u(0, n_out)
                .u(2, x[1])
                .u(3, x[2])
                .u(4, x[3])
                .u(5, wt[0])
                .u(6, out[2])
                .u(7, out[3])
                .u(8, wt[2])
                .u(9, wt[3])
                .u(10, stride[0])
                .u(11, stride[1])
                .u(12, pad[0])
                .u(13, pad[1])
                .u(14, dil[0])
                .u(15, dil[1])
                .u(16, *group)
                .u(17, usize::from(step.inputs.len() > 2));
            let mut reads = vec![rd(&step.inputs[0]), rd(&step.inputs[1])];
            reads.push(step.inputs.get(2).map_or(Buf::Weight(usize::MAX), rd));
            vec![mk(Kind::Conv, w, reads, n_out, macs)]
        }
        Op::ConvTranspose { stride } => {
            let (x, wt) = (&shapes[0], &shapes[1]);
            w.u(0, n_out)
                .u(2, x[1])
                .u(3, x[2])
                .u(4, x[3])
                .u(5, wt[1])
                .u(6, stride[0])
                .u(7, stride[1])
                .u(8, usize::from(step.inputs.len() > 2));
            let mut reads = vec![rd(&step.inputs[0]), rd(&step.inputs[1])];
            reads.push(step.inputs.get(2).map_or(Buf::Weight(usize::MAX), rd));
            vec![mk(Kind::ConvT, w, reads, n_out, macs)]
        }
        Op::Gemm {
            trans_a,
            trans_b,
            alpha,
            beta,
        } => {
            let (a, b) = (&shapes[0], &shapes[1]);
            let (m, n) = (out[0], out[1]);
            let k = if *trans_a { a[0] } else { a[1] };
            let (sam, sak) = if *trans_a { (1, a[1]) } else { (a[1], 1) };
            let (sbk, sbn) = if *trans_b { (1, b[1]) } else { (b[1], 1) };
            w.u(0, n_out)
                .u(2, m)
                .u(3, n)
                .u(4, k)
                .u(5, 1)
                .u(6, 1)
                .u(7, 1)
                .u(14, sam)
                .u(15, sak)
                .u(16, sbk)
                .u(17, sbn)
                .f(21, *alpha)
                .f(22, *beta);
            let mut reads = vec![rd(&step.inputs[0]), rd(&step.inputs[1])];
            if let Some(c) = step.inputs.get(2) {
                let cs = shape_of(c);
                let (cm, cn) = match cs.as_slice() {
                    [1] | [1, 1] => (0, 0),
                    [l] if *l == n => (0, 1),
                    [1, l] if *l == n => (0, 1),
                    [r, l] if *r == m && *l == n => (n, 1),
                    _ => return Err(format!("Gemm bias of shape {cs:?} for {m}x{n}")),
                };
                w.u(18, 1).u(19, cm).u(20, cn);
                reads.push(rd(c));
            } else {
                reads.push(Buf::Weight(usize::MAX));
            }
            let mut d = mk(Kind::MatMul, w, reads, n_out, macs);
            d.grid = Some((n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1));
            vec![d]
        }
        Op::MatMul => {
            let (a, b) = (&shapes[0], &shapes[1]);
            let (m, k, n) = (a[a.len() - 2], a[a.len() - 1], b[b.len() - 1]);
            let batch = &out[..out.len() - 2];
            if batch.len() > 3 {
                return Err("MatMul with more than three batch dimensions".into());
            }
            let bd = pad4(batch, 1);
            let (sa, sb) = (
                bstrides(&a[..a.len() - 2], batch),
                bstrides(&b[..b.len() - 2], batch),
            );
            let pad3 = |s: &[usize], mul: usize| -> [usize; 3] {
                let mut o = [0; 3];
                for (i, v) in s.iter().enumerate() {
                    o[3 - s.len() + i] = v * mul;
                }
                o
            };
            let (sa, sb) = (pad3(&sa, m * k), pad3(&sb, k * n));
            w.u(0, n_out).u(2, m).u(3, n).u(4, k);
            for i in 0..3 {
                w.u(5 + i, bd[1 + i]).u(8 + i, sa[i]).u(11 + i, sb[i]);
            }
            w.u(14, k).u(15, 1).u(16, n).u(17, 1).f(21, 1.0).f(22, 1.0);
            let reads = vec![
                rd(&step.inputs[0]),
                rd(&step.inputs[1]),
                Buf::Weight(usize::MAX),
            ];
            let nb: usize = batch.iter().product();
            if nb > 65535 {
                return Err("MatMul with more than 65535 matrices".into());
            }
            let mut d = mk(Kind::MatMul, w, reads, n_out, macs);
            d.grid = Some((n.div_ceil(16) as u32, m.div_ceil(16) as u32, nb as u32));
            vec![d]
        }
        Op::Transpose { perm } => {
            let x = &shapes[0];
            let st = strides(x);
            let dims = pad4(out, 1);
            let ins: Vec<usize> = perm.iter().map(|&p| st[p]).collect();
            let ins = pad4(&ins, 0);
            w.u(0, n_out);
            for i in 0..4 {
                w.u(2 + i, dims[i]).u(6 + i, ins[i]);
            }
            vec![mk(
                Kind::Transpose,
                w,
                vec![rd(&step.inputs[0])],
                n_out,
                macs,
            )]
        }
        Op::Binary(kind) => {
            if shapes.iter().any(|s| s.len() > 4) {
                return Err("a binary operator on more than four dimensions".into());
            }
            let dims = pad4(out, 1);
            let sa = pad4(&bstrides(&shapes[0], out), 0);
            let sb = pad4(&bstrides(&shapes[1], out), 0);
            w.u(0, n_out).u(
                2,
                match kind {
                    Bin::Add => 0,
                    Bin::Sub => 1,
                    Bin::Mul => 2,
                    Bin::Div => 3,
                    Bin::Pow => 4,
                },
            );
            for i in 0..4 {
                w.u(3 + i, dims[i]).u(7 + i, sa[i]).u(11 + i, sb[i]);
            }
            vec![mk(
                Kind::Binary,
                w,
                vec![rd(&step.inputs[0]), rd(&step.inputs[1])],
                n_out,
                macs,
            )]
        }
        Op::Unary(u) => {
            w.u(0, n_out).u(
                2,
                match u {
                    Un::Sqrt => 0,
                    Un::Erf => 1,
                    Un::Relu => 2,
                    Un::Sigmoid => 3,
                },
            );
            vec![mk(Kind::Unary, w, vec![rd(&step.inputs[0])], n_out, macs)]
        }
        Op::Softmax { axis } => {
            if *axis + 1 != shapes[0].len() {
                return Err("Softmax is supported over the last axis".into());
            }
            let len = shapes[0][*axis];
            w.u(0, n_out / len).u(2, len);
            vec![mk(
                Kind::Softmax,
                w,
                vec![rd(&step.inputs[0])],
                n_out / len,
                macs,
            )]
        }
        Op::LayerNorm { eps } => {
            if step.inputs.len() != 3 {
                return Err("LayerNormalization needs scale and bias".into());
            }
            let len = *shapes[0].last().unwrap_or(&1);
            w.u(0, n_out / len).u(2, len).f(3, *eps);
            let reads = step.inputs.iter().map(rd).collect();
            vec![mk(Kind::LayerNorm, w, reads, n_out / len, macs)]
        }
        Op::ReduceMean { axes, .. } => {
            if axes.as_slice() != [shapes[0].len() - 1] {
                return Err("ReduceMean is supported over the last axis".into());
            }
            let len = *shapes[0].last().unwrap_or(&1);
            w.u(0, n_out).u(2, len);
            vec![mk(
                Kind::ReduceMean,
                w,
                vec![rd(&step.inputs[0])],
                n_out,
                macs,
            )]
        }
        Op::Resize {
            h,
            w: ow,
            align_corners,
        } => {
            let x = &shapes[0];
            w.u(0, n_out)
                .u(2, x[2])
                .u(3, x[3])
                .u(4, *h)
                .u(5, *ow)
                .u(6, usize::from(*align_corners));
            vec![mk(Kind::Resize, w, vec![rd(&step.inputs[0])], n_out, macs)]
        }
        Op::Slice { ranges } => {
            let x = &shapes[0];
            if x.len() > 4 {
                return Err("Slice on more than four dimensions".into());
            }
            let st = strides(x);
            let mut stride: Vec<usize> = st.clone();
            let mut off = 0;
            for &(a, start, _, step_) in ranges {
                stride[a] = st[a] * step_;
                off += start * st[a];
            }
            let dims = pad4(out, 1);
            let stv = pad4(&stride, 0);
            w.u(0, n_out).u(10, off);
            for i in 0..4 {
                w.u(2 + i, dims[i]).u(6 + i, stv[i]);
            }
            vec![mk(Kind::Slice, w, vec![rd(&step.inputs[0])], n_out, macs)]
        }
        Op::Concat { axis } => {
            let outer: usize = out[..*axis].iter().product();
            let inner: usize = out[*axis + 1..].iter().product();
            let mut off = 0;
            let mut drafts = vec![];
            for (i, s) in shapes.iter().enumerate() {
                let mut w = Words::default();
                let n_in = outer * s[*axis] * inner;
                w.u(0, n_in)
                    .u(2, s[*axis])
                    .u(3, inner)
                    .u(4, out[*axis])
                    .u(5, off);
                off += s[*axis];
                drafts.push(mk(Kind::Concat, w, vec![rd(&step.inputs[i])], n_in, 0.0));
            }
            drafts
        }
        Op::Const(_) | Op::Gather | Op::CastInt => {
            return Err("an integer operator is left in the network".into())
        }
    })
}

/// A started graphics device (shared by every network of the page).
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: String,
    /// kept so a canvas can become a surface of the same device (the Render view draws its triangles on it)
    pub instance: wgpu::Instance,
    pub adapter_handle: wgpu::Adapter,
    lost: Arc<Mutex<Option<String>>>,
}

impl Gpu {
    /// Starts the card: the high performance adapter, the browser's default limits.
    pub async fn start() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(err("no WebGPU adapter"))?;
        let name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("networks"),
                ..Default::default()
            })
            .await
            .map_err(err("WebGPU device"))?;
        let lost = Arc::new(Mutex::new(None));
        let l2 = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            *l2.lock().expect("lost") = Some(format!("graphics device lost ({reason:?}): {msg}"));
            // the browser took the card away (not our own doing): say so now, on the status bar and in the status line
            wasm_bindgen_futures::spawn_local(crate::card_lost_notice());
        });
        Ok(Self {
            device,
            queue,
            adapter: name,
            instance,
            adapter_handle: adapter,
            lost,
        })
    }

    /// The browser's own reason when the card was lost (taken away by the system, a driver reset, memory), else None.
    pub fn lost(&self) -> Option<String> {
        self.lost.lock().expect("lost").clone()
    }

    /// An error with the system's own reason when the card was lost.
    pub fn explain(&self, e: String) -> String {
        match self.lost.lock().expect("lost").as_ref() {
            Some(reason) => format!("{reason} ({e})"),
            None => e,
        }
    }
}

/// A network on the card.
pub struct GpuRunner {
    gpu: Arc<Gpu>,
    passes: Vec<Pass>,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    read: wgpu::Buffer,
    in_len: usize,
    out_len: usize,
    /// the activation buffers (every distinct size is kept for the life of the runner)
    pub activation_floats: usize,
    pub weight_floats: usize,
}

impl GpuRunner {
    /// Uploads the weights and builds every dispatch of the plan.
    pub fn new(gpu: Arc<Gpu>, plan: &Plan) -> Result<Self, String> {
        let dev = &gpu.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        // which buffer holds which value: reshapes share, buffers are reused after the last reader
        let nvals = plan.value_shapes.len();
        let mut last: Vec<Option<usize>> = vec![None; nvals];
        for (k, s) in plan.steps.iter().enumerate() {
            for i in &s.inputs {
                if let Src::Value(v) = i {
                    last[*v] = Some(k);
                }
            }
        }
        last[plan.output] = Some(usize::MAX);
        let len_of = |v: usize| plan.value_shapes[v].iter().product::<usize>();
        let mut sizes: Vec<usize> = vec![len_of(0)];
        let mut refs: Vec<usize> = vec![1];
        let mut free: Vec<usize> = vec![];
        let mut buf_of = vec![usize::MAX; nvals];
        buf_of[0] = 0;
        for (k, s) in plan.steps.iter().enumerate() {
            let is_alias =
                matches!(s.op, Op::Reshape { .. }) && matches!(s.inputs[0], Src::Value(_));
            if is_alias {
                let Src::Value(v) = s.inputs[0] else {
                    unreachable!()
                };
                buf_of[s.out] = buf_of[v];
                refs[buf_of[v]] += 1;
            } else {
                let want = len_of(s.out);
                let id = match free.iter().position(|&b| sizes[b] == want) {
                    Some(p) => free.swap_remove(p),
                    None => {
                        sizes.push(want);
                        refs.push(0);
                        sizes.len() - 1
                    }
                };
                refs[id] = 1;
                buf_of[s.out] = id;
            }
            for i in &s.inputs {
                if let Src::Value(v) = i {
                    if last[*v] == Some(k) {
                        refs[buf_of[*v]] -= 1;
                        if refs[buf_of[*v]] == 0 {
                            free.push(buf_of[*v]);
                        }
                    }
                }
            }
            // a value nobody reads is free at once
            if last[s.out].is_none() {
                refs[buf_of[s.out]] -= 1;
                if refs[buf_of[s.out]] == 0 {
                    free.push(buf_of[s.out]);
                }
            }
        }
        let acts: Vec<wgpu::Buffer> = sizes
            .iter()
            .map(|&n| {
                dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("activation"),
                    size: (n.max(1) * 4) as u64,
                    usage: storage,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let dummy = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("no bias"),
            size: 16,
            usage: storage,
            mapped_at_creation: false,
        });
        // weights: only those a step reads, uploaded once
        let mut weights: Vec<Option<wgpu::Buffer>> = (0..plan.consts.len()).map(|_| None).collect();
        let mut weight_floats = 0;
        for s in &plan.steps {
            for i in &s.inputs {
                if let Src::Const(c) = i {
                    if weights[*c].is_none() {
                        let t = &plan.consts[*c];
                        let bytes: Vec<u8> = t.f()?.iter().flat_map(|v| v.to_le_bytes()).collect();
                        weight_floats += t.len();
                        weights[*c] =
                            Some(dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("weight"),
                                contents: &bytes,
                                usage: storage,
                            }));
                    }
                }
            }
        }
        let pipelines: Vec<(Kind, wgpu::ComputePipeline)> = ALL_KINDS
            .iter()
            .map(|&k| {
                let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("kernel"),
                    source: wgpu::ShaderSource::Wgsl(format!("{PRELUDE}{}", source(k)).into()),
                });
                (
                    k,
                    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("kernel"),
                        layout: None,
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    }),
                )
            })
            .collect();
        let mut passes = vec![];
        for si in 0..plan.steps.len() {
            let drafts = draft_step(plan, si, &buf_of, |op, shapes, out| {
                let refs: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
                fsd_nn::ops::cost(op, &refs, out)
            })
            .map_err(|e| format!("step {si} ({:?}): {e}", plan.steps[si].op_name()))?;
            for d in drafts {
                let pipeline = &pipelines
                    .iter()
                    .find(|(k, _)| *k == d.kind)
                    .ok_or("kernel missing")?
                    .1;
                let uniform = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("uniform"),
                    contents: &d.words.bytes(),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let mut entries = vec![wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }];
                let resolve = |b: Buf| -> &wgpu::Buffer {
                    match b {
                        Buf::Weight(usize::MAX) => &dummy,
                        Buf::Weight(c) => weights[c].as_ref().expect("weight uploaded"),
                        Buf::Act(a) => &acts[a],
                    }
                };
                for (k, r) in d.reads.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry {
                        binding: k as u32 + 1,
                        resource: resolve(*r).as_entire_binding(),
                    });
                }
                entries.push(wgpu::BindGroupEntry {
                    binding: d.reads.len() as u32 + 1,
                    resource: acts[d.write].as_entire_binding(),
                });
                let group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                let groups = (d.threads as u32).div_ceil(GROUP).max(1);
                passes.push(Pass {
                    pipeline: pipeline.clone(),
                    group,
                    wg: d
                        .grid
                        .unwrap_or((groups.min(WG_X), groups.div_ceil(WG_X), 1)),
                    macs: d.macs.max(d.threads as f64 / 8.0),
                });
            }
        }
        let out_len = len_of(plan.output);
        let read = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read output"),
            size: (out_len * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let activation_floats = sizes.iter().sum();
        let (input, output) = (acts[0].clone(), acts[buf_of[plan.output]].clone());
        Ok(Self {
            gpu,
            passes,
            input,
            output,
            read,
            in_len: sizes[0],
            out_len,
            activation_floats,
            weight_floats,
        })
    }

    /// Number of dispatches and of submissions one run takes.
    pub fn counts(&self) -> (usize, usize) {
        (self.passes.len(), self.chunks().len())
    }

    /// Passes grouped into submissions.
    fn chunks(&self) -> Vec<std::ops::Range<usize>> {
        let mut out = vec![];
        let (mut start, mut macs) = (0, 0.0);
        for (i, p) in self.passes.iter().enumerate() {
            if i > start && (macs + p.macs > BUDGET_MACS || i - start >= BUDGET_PASSES) {
                out.push(start..i);
                start = i;
                macs = 0.0;
            }
            macs += p.macs;
        }
        out.push(start..self.passes.len());
        out
    }

    /// Runs the network once. Each submission is waited for before the next one is handed to the card.
    pub async fn run(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        let gpu = &self.gpu;
        if input.len() != self.in_len {
            return Err(format!(
                "{} input values for a network of {}",
                input.len(),
                self.in_len
            ));
        }
        let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.queue.write_buffer(&self.input, 0, &bytes);
        let chunks = self.chunks();
        for (ci, r) in chunks.iter().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for p in &self.passes[r.clone()] {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cp.set_pipeline(&p.pipeline);
                cp.set_bind_group(0, &p.group, &[]);
                cp.dispatch_workgroups(p.wg.0, p.wg.1, p.wg.2);
            }
            if ci + 1 == chunks.len() {
                enc.copy_buffer_to_buffer(
                    &self.output,
                    0,
                    &self.read,
                    0,
                    (self.out_len * 4) as u64,
                );
            }
            gpu.queue.submit([enc.finish()]);
            let sig = Signal::default();
            let s2 = sig.clone();
            gpu.queue.on_submitted_work_done(move || s2.fire(Ok(())));
            sig.await.map_err(|e| gpu.explain(e))?;
        }
        let sig = Signal::default();
        let s2 = sig.clone();
        self.read
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                s2.fire(r.map_err(|e| format!("{e:?}")))
            });
        sig.await.map_err(|e| gpu.explain(e))?;
        let out = {
            let view = self
                .read
                .slice(..)
                .get_mapped_range()
                .map_err(|e| gpu.explain(format!("{e:?}")))?;
            view.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        self.read.unmap();
        Ok(out)
    }
}
