//! The ground trainer's net as plain arithmetic: a stack of 3x3 "same" convolutions (ReLU after every layer but the last), a masked L1 or
//! L2 loss and Adam. It is the exact mathematical description that the WebGPU kernels (`crates/perception/src/gpu_train.rs`) are ported
//! from: the browser self-test runs the same data through both and compares the weights, and the unit tests here check the gradients
//! against finite differences. Everything is NCHW, batch `b`, square pictures of side `p`.

/// One convolution layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub cin: usize,
    pub cout: usize,
    /// ReLU after the convolution (every layer but the last)
    pub relu: bool,
    /// Dilation: the taps of the 3x3 kernel are `dil` pixels apart (1 = an ordinary convolution), so a stack sees a wide area cheaply
    pub dil: usize,
}

impl Layer {
    pub fn weights(&self) -> usize {
        self.cout * self.cin * 9
    }
}

/// Where each layer's weights and biases live in one flat parameter vector: `[w0, b0, w1, b1, ...]`.
pub fn offsets(layers: &[Layer]) -> Vec<(usize, usize)> {
    let mut at = 0;
    layers
        .iter()
        .map(|l| {
            let o = (at, at + l.weights());
            at += l.weights() + l.cout;
            o
        })
        .collect()
}

/// Number of parameters of the whole stack.
pub fn param_count(layers: &[Layer]) -> usize {
    layers.iter().map(|l| l.weights() + l.cout).sum()
}

/// Loss between the net's output and the target, per element, weighted by the mask (b x p x p, shared by the three colour channels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    L1,
    L2,
}

/// The activations of every layer: `acts[0]` is the input, `acts[l + 1]` the output of layer `l`.
pub fn forward(layers: &[Layer], params: &[f32], x: &[f32], b: usize, p: usize) -> Vec<Vec<f32>> {
    let mut acts = vec![x.to_vec()];
    for (l, (w_off, b_off)) in layers.iter().zip(offsets(layers)) {
        let input = acts.last().expect("the input is there");
        let mut y = vec![0.0f32; b * l.cout * p * p];
        for bb in 0..b {
            for o in 0..l.cout {
                for oy in 0..p {
                    for ox in 0..p {
                        let mut s = params[b_off + o];
                        for i in 0..l.cin {
                            for ky in 0..3 {
                                let iy = oy as i64 + (ky as i64 - 1) * l.dil as i64;
                                if iy < 0 || iy >= p as i64 {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let ix = ox as i64 + (kx as i64 - 1) * l.dil as i64;
                                    if ix < 0 || ix >= p as i64 {
                                        continue;
                                    }
                                    s += input
                                        [((bb * l.cin + i) * p + iy as usize) * p + ix as usize]
                                        * params[w_off + ((o * l.cin + i) * 3 + ky) * 3 + kx];
                                }
                            }
                        }
                        y[((bb * l.cout + o) * p + oy) * p + ox] =
                            if l.relu { s.max(0.0) } else { s };
                    }
                }
            }
        }
        acts.push(y);
    }
    acts
}

/// The loss (sum over the masked elements divided by `denom`) and its gradient with respect to the output.
pub fn loss_and_dy(
    kind: Loss,
    out: &[f32],
    target: &[f32],
    mask: &[f32],
    denom: f32,
    p: usize,
) -> (f32, Vec<f32>) {
    let mut total = 0.0;
    // output channels per pixel: three colours, or four with a depth channel
    let co = (out.len() / mask.len().max(1)).max(1);
    let dy = out
        .iter()
        .zip(target)
        .enumerate()
        .map(|(j, (&o, &t))| {
            let m = mask[j / (co * p * p) * p * p + j % (p * p)];
            let d = o - t;
            let (l, g) = match kind {
                Loss::L1 => (
                    d.abs(),
                    if d > 0.0 {
                        1.0
                    } else if d < 0.0 {
                        -1.0
                    } else {
                        0.0
                    },
                ),
                Loss::L2 => (d * d, 2.0 * d),
            };
            total += l * m / denom;
            g * m / denom
        })
        .collect();
    (total, dy)
}

/// Gradient of the loss with respect to every parameter, from the activations and the gradient at the output.
pub fn backward(
    layers: &[Layer],
    params: &[f32],
    acts: &[Vec<f32>],
    dy_out: Vec<f32>,
    b: usize,
    p: usize,
) -> Vec<f32> {
    let offs = offsets(layers);
    let mut grad = vec![0.0f32; param_count(layers)];
    let mut dy = dy_out;
    for li in (0..layers.len()).rev() {
        let l = layers[li];
        let (w_off, b_off) = offs[li];
        let x = &acts[li];
        for bb in 0..b {
            for o in 0..l.cout {
                for oy in 0..p {
                    for ox in 0..p {
                        let g = dy[((bb * l.cout + o) * p + oy) * p + ox];
                        if g == 0.0 {
                            continue;
                        }
                        grad[b_off + o] += g;
                        for i in 0..l.cin {
                            for ky in 0..3 {
                                let iy = oy as i64 + (ky as i64 - 1) * l.dil as i64;
                                if iy < 0 || iy >= p as i64 {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let ix = ox as i64 + (kx as i64 - 1) * l.dil as i64;
                                    if ix < 0 || ix >= p as i64 {
                                        continue;
                                    }
                                    grad[w_off + ((o * l.cin + i) * 3 + ky) * 3 + kx] += g * x
                                        [((bb * l.cin + i) * p + iy as usize) * p + ix as usize];
                                }
                            }
                        }
                    }
                }
            }
        }
        if li == 0 {
            break;
        }
        // gradient at the layer's input, through the previous layer's ReLU
        let mut dx = vec![0.0f32; b * l.cin * p * p];
        for bb in 0..b {
            for i in 0..l.cin {
                for iy in 0..p {
                    for ix in 0..p {
                        let at = ((bb * l.cin + i) * p + iy) * p + ix;
                        if layers[li - 1].relu && x[at] <= 0.0 {
                            continue;
                        }
                        let mut s = 0.0;
                        for o in 0..l.cout {
                            for ky in 0..3 {
                                let oy = iy as i64 - (ky as i64 - 1) * l.dil as i64;
                                if oy < 0 || oy >= p as i64 {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let ox = ix as i64 - (kx as i64 - 1) * l.dil as i64;
                                    if ox < 0 || ox >= p as i64 {
                                        continue;
                                    }
                                    s += dy
                                        [((bb * l.cout + o) * p + oy as usize) * p + ox as usize]
                                        * params[w_off + ((o * l.cin + i) * 3 + ky) * 3 + kx];
                                }
                            }
                        }
                        dx[at] = s;
                    }
                }
            }
        }
        dy = dx;
    }
    grad
}

/// Adam (beta 0.9 / 0.999, epsilon 1e-5, no weight decay: the values of the CPU trainer).
pub const BETA1: f32 = 0.9;
pub const BETA2: f32 = 0.999;
pub const EPSILON: f32 = 1e-5;

/// The factors of step number `t` (1-based): `1 / (1 - beta1^t)` and `1 / (1 - beta2^t)`.
pub fn bias_correction(t: u32) -> (f32, f32) {
    (
        1.0 / (1.0 - BETA1.powi(t as i32)),
        1.0 / (1.0 - BETA2.powi(t as i32)),
    )
}

/// Adam state and update on the CPU.
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
}

impl Adam {
    pub fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    pub fn step(&mut self, params: &mut [f32], grad: &[f32], lr: f32) {
        self.t += 1;
        let (c1, c2) = bias_correction(self.t);
        for k in 0..params.len() {
            self.m[k] = BETA1 * self.m[k] + (1.0 - BETA1) * grad[k];
            self.v[k] = BETA2 * self.v[k] + (1.0 - BETA2) * grad[k] * grad[k];
            params[k] -= lr * (self.m[k] * c1) / ((self.v[k] * c2).sqrt() + EPSILON);
        }
    }
}

/// One training step on the CPU: the loss before the update.
#[allow(clippy::too_many_arguments)]
pub fn train_step(
    layers: &[Layer],
    params: &mut [f32],
    adam: &mut Adam,
    (x, target, mask): (&[f32], &[f32], &[f32]),
    kind: Loss,
    lr: f32,
    b: usize,
    p: usize,
) -> f32 {
    let denom = mask_denom_co(mask, layers.last().map_or(3, |l| l.cout));
    let acts = forward(layers, params, x, b, p);
    let (loss, dy) = loss_and_dy(kind, acts.last().expect("a layer"), target, mask, denom, p);
    let grad = backward(layers, params, &acts, dy, b, p);
    adam.step(params, &grad, lr);
    loss
}

/// The number the loss is divided by: three colour values per masked cell (at least 1).
pub fn mask_denom(mask: &[f32]) -> f32 {
    mask_denom_co(mask, 3)
}

/// The same for a net with `co` output channels (4 = colour and depth).
pub fn mask_denom_co(mask: &[f32], co: usize) -> f32 {
    (mask.iter().filter(|&&m| m > 0.0).count() as f32 * co as f32).max(1.0)
}

/// A small deterministic generator for the tests and the browser self-test (no random-number library).
pub struct Lcg(pub u64);

impl Lcg {
    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// A test problem: layers, start weights (scaled uniform) and a patch set whose target is a fixed smooth function of the input plus the mask.
pub fn toy_problem(
    layers: &[Layer],
    b: usize,
    p: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = Lcg(seed);
    let cin = layers[0].cin;
    // each layer starts at a scale that keeps the signal size (uniform, standard deviation about 1 / sqrt(fan-in)): wide nets do not blow up
    let mut params = Vec::with_capacity(param_count(layers));
    for l in layers {
        let scale = 1.7 / ((l.cin * 9) as f32).sqrt();
        params.extend((0..l.weights()).map(|_| r.uniform() * scale));
        params.extend((0..l.cout).map(|_| r.uniform() * 0.05));
    }
    let x: Vec<f32> = (0..b * cin * p * p).map(|_| r.uniform()).collect();
    let co = layers.last().map_or(3, |l| l.cout);
    let target: Vec<f32> = (0..b * co * p * p)
        .map(|j| {
            let (bb, c, pix) = (j / (co * p * p), j / (p * p) % co, j % (p * p));
            0.5 * x[(bb * cin + c % cin) * p * p + pix] + 0.2
        })
        .collect();
    let mask: Vec<f32> = (0..b * p * p)
        .map(|j| if j % 7 == 3 { 0.0 } else { 1.0 })
        .collect();
    (params, x, target, mask)
}

/// The same maths as `forward`, `backward` and `train_step` above, but with every convolution as a matrix product (im2col, the packed
/// kernels of `fsd-nn`): the CPU trainer and the page's painting use this one. The plain loops above stay as the reference the tests and
/// the browser self-test compare with.
pub mod fast {
    use super::*;
    use fsd_nn::gemm::{pack_strided, sgemm};

    /// `col[k][px]` with `k = ci * 9 + ky * 3 + kx`: the input plane of channel `ci` shifted by the tap, zero outside the picture.
    fn im2col(x: &[f32], cin: usize, p: usize, dil: usize, col: &mut [f32]) {
        for ci in 0..cin {
            for ky in 0..3 {
                for kx in 0..3 {
                    let row = &mut col[(ci * 9 + ky * 3 + kx) * p * p..][..p * p];
                    for oy in 0..p {
                        let dst = &mut row[oy * p..(oy + 1) * p];
                        let iy = oy as i64 + (ky as i64 - 1) * dil as i64;
                        if iy < 0 || iy >= p as i64 {
                            dst.fill(0.0);
                            continue;
                        }
                        let src = &x[(ci * p + iy as usize) * p..][..p];
                        for (ox, d) in dst.iter_mut().enumerate() {
                            let ix = ox as i64 + (kx as i64 - 1) * dil as i64;
                            *d = if ix < 0 || ix >= p as i64 {
                                0.0
                            } else {
                                src[ix as usize]
                            };
                        }
                    }
                }
            }
        }
    }

    /// The transpose of `im2col`: adds every column entry back to the input position it was read from.
    fn col2im(dcol: &[f32], cin: usize, p: usize, dil: usize, dx: &mut [f32]) {
        for ci in 0..cin {
            for ky in 0..3 {
                for kx in 0..3 {
                    let row = &dcol[(ci * 9 + ky * 3 + kx) * p * p..][..p * p];
                    for oy in 0..p {
                        let iy = oy as i64 + (ky as i64 - 1) * dil as i64;
                        if iy < 0 || iy >= p as i64 {
                            continue;
                        }
                        let dst = &mut dx[(ci * p + iy as usize) * p..][..p];
                        for (ox, &g) in row[oy * p..(oy + 1) * p].iter().enumerate() {
                            let ix = ox as i64 + (kx as i64 - 1) * dil as i64;
                            if ix >= 0 && ix < p as i64 {
                                dst[ix as usize] += g;
                            }
                        }
                    }
                }
            }
        }
    }

    /// The output of one layer for `b` pictures.
    fn layer(l: Layer, w: &[f32], bias: &[f32], x: &[f32], b: usize, p: usize) -> Vec<f32> {
        let (px, kk) = (p * p, l.cin * 9);
        let mut y = vec![0.0f32; b * l.cout * px];
        let mut col = vec![0.0f32; kk * px];
        for bb in 0..b {
            im2col(
                &x[bb * l.cin * px..(bb + 1) * l.cin * px],
                l.cin,
                p,
                l.dil,
                &mut col,
            );
            let packed = pack_strided(kk, px, &col, px, 1);
            let out = &mut y[bb * l.cout * px..(bb + 1) * l.cout * px];
            sgemm(l.cout, px, kk, w, kk, &packed, out);
            for (o, plane) in out.chunks_mut(px).enumerate() {
                for v in plane {
                    *v += bias[o];
                    if l.relu {
                        *v = v.max(0.0);
                    }
                }
            }
        }
        y
    }

    fn parts(l: Layer, params: &[f32], (w_off, b_off): (usize, usize)) -> (&[f32], &[f32]) {
        (
            &params[w_off..w_off + l.weights()],
            &params[b_off..b_off + l.cout],
        )
    }

    /// The activations of every layer (see `super::forward`).
    pub fn forward(
        layers: &[Layer],
        params: &[f32],
        x: &[f32],
        b: usize,
        p: usize,
    ) -> Vec<Vec<f32>> {
        let mut acts = vec![x.to_vec()];
        for (&l, o) in layers.iter().zip(offsets(layers)) {
            let (w, bias) = parts(l, params, o);
            let y = layer(l, w, bias, acts.last().expect("the input is there"), b, p);
            acts.push(y);
        }
        acts
    }

    /// Only the output of the last layer (what painting and scoring need): no activation is kept past its use.
    pub fn infer(layers: &[Layer], params: &[f32], x: &[f32], b: usize, p: usize) -> Vec<f32> {
        let mut cur = x.to_vec();
        for (&l, o) in layers.iter().zip(offsets(layers)) {
            let (w, bias) = parts(l, params, o);
            cur = layer(l, w, bias, &cur, b, p);
        }
        cur
    }

    /// The gradient of every parameter (see `super::backward`).
    pub fn backward(
        layers: &[Layer],
        params: &[f32],
        acts: &[Vec<f32>],
        dy_out: Vec<f32>,
        b: usize,
        p: usize,
    ) -> Vec<f32> {
        let px = p * p;
        let offs = offsets(layers);
        let mut grad = vec![0.0f32; param_count(layers)];
        let mut dy = dy_out;
        for li in (0..layers.len()).rev() {
            let l = layers[li];
            let (w_off, b_off) = offs[li];
            let kk = l.cin * 9;
            let w = &params[w_off..w_off + l.weights()];
            // through this layer's ReLU: no gradient where it gave 0
            if l.relu {
                for (g, &y) in dy.iter_mut().zip(&acts[li + 1]) {
                    if y <= 0.0 {
                        *g = 0.0;
                    }
                }
            }
            for bb in 0..b {
                for (o, plane) in dy[bb * l.cout * px..(bb + 1) * l.cout * px]
                    .chunks(px)
                    .enumerate()
                {
                    grad[b_off + o] += plane.iter().sum::<f32>();
                }
            }
            // w transposed (kk x cout), the left matrix of the input gradient
            let mut wt = vec![0.0f32; kk * l.cout];
            for o in 0..l.cout {
                for k in 0..kk {
                    wt[k * l.cout + o] = w[o * kk + k];
                }
            }
            let mut dx = vec![0.0f32; if li > 0 { b * l.cin * px } else { 0 }];
            let mut col = vec![0.0f32; kk * px];
            let mut gw = vec![0.0f32; l.cout * kk];
            let mut dcol = vec![0.0f32; if li > 0 { kk * px } else { 0 }];
            for bb in 0..b {
                let dy_img = &dy[bb * l.cout * px..(bb + 1) * l.cout * px];
                im2col(
                    &acts[li][bb * l.cin * px..(bb + 1) * l.cin * px],
                    l.cin,
                    p,
                    l.dil,
                    &mut col,
                );
                // weights: dy (cout x px) times col transposed (px x kk)
                let packed = pack_strided(px, kk, &col, 1, px);
                sgemm(l.cout, kk, px, dy_img, px, &packed, &mut gw);
                for (g, v) in grad[w_off..w_off + l.weights()].iter_mut().zip(&gw) {
                    *g += v;
                }
                if li > 0 {
                    // input: w transposed (kk x cout) times dy (cout x px), then back onto the picture
                    let packed = pack_strided(l.cout, px, dy_img, px, 1);
                    sgemm(kk, px, l.cout, &wt, l.cout, &packed, &mut dcol);
                    col2im(
                        &dcol,
                        l.cin,
                        p,
                        l.dil,
                        &mut dx[bb * l.cin * px..(bb + 1) * l.cin * px],
                    );
                }
            }
            dy = dx;
        }
        grad
    }

    /// One Adam step (see `super::train_step`): the loss before the update.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step(
        layers: &[Layer],
        params: &mut [f32],
        adam: &mut Adam,
        (x, target, mask): (&[f32], &[f32], &[f32]),
        kind: Loss,
        lr: f32,
        b: usize,
        p: usize,
    ) -> f32 {
        let denom = mask_denom_co(mask, layers.last().map_or(3, |l| l.cout));
        let acts = forward(layers, params, x, b, p);
        let (loss, dy) = loss_and_dy(kind, acts.last().expect("a layer"), target, mask, denom, p);
        let grad = backward(layers, params, &acts, dy, b, p);
        adam.step(params, &grad, lr);
        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYERS: [Layer; 3] = [
        Layer {
            cin: 3,
            cout: 4,
            relu: true,
            dil: 1,
        },
        Layer {
            cin: 4,
            cout: 4,
            relu: true,
            dil: 1,
        },
        Layer {
            cin: 4,
            cout: 3,
            relu: false,
            dil: 1,
        },
    ];

    fn loss_of(
        kind: Loss,
        params: &[f32],
        data: &(Vec<f32>, Vec<f32>, Vec<f32>),
        b: usize,
        p: usize,
    ) -> f32 {
        let acts = forward(&LAYERS, params, &data.0, b, p);
        loss_and_dy(
            kind,
            acts.last().unwrap(),
            &data.1,
            &data.2,
            mask_denom(&data.2),
            p,
        )
        .0
    }

    /// The analytic gradient equals the finite-difference gradient (central differences on a sample of parameters).
    #[test]
    fn gradients_match_finite_differences() {
        let (b, p) = (2, 5);
        let (params, x, t, m) = toy_problem(&LAYERS, b, p, 7);
        let data = (x, t, m);
        for kind in [Loss::L1, Loss::L2] {
            let acts = forward(&LAYERS, &params, &data.0, b, p);
            let (_, dy) = loss_and_dy(
                kind,
                acts.last().unwrap(),
                &data.1,
                &data.2,
                mask_denom(&data.2),
                p,
            );
            let grad = backward(&LAYERS, &params, &acts, dy, b, p);
            let mut worst: f32 = 0.0;
            for k in (0..params.len()).step_by(5) {
                let h = 1e-3;
                let (mut a, mut c) = (params.clone(), params.clone());
                a[k] += h;
                c[k] -= h;
                let num =
                    (loss_of(kind, &a, &data, b, p) - loss_of(kind, &c, &data, b, p)) / (2.0 * h);
                worst = worst.max((num - grad[k]).abs());
            }
            assert!(
                worst < 2e-3,
                "{kind:?}: gradient differs from finite differences by {worst}"
            );
        }
    }

    /// A net with four outputs (three colours and a depth) trains, and the fast path gives the same numbers as the plain loops.
    // Limits written before: the loss falls by at least 30 % in 40 steps, and the fast path's weights are within 1e-4 of the plain
    // path's after 5 steps.
    #[test]
    fn a_net_with_a_depth_output_trains_and_the_fast_path_agrees() {
        let layers = [
            Layer {
                cin: 3,
                cout: 4,
                relu: true,
                dil: 1,
            },
            Layer {
                cin: 4,
                cout: 4,
                relu: true,
                dil: 2,
            },
            Layer {
                cin: 4,
                cout: 4,
                relu: false,
                dil: 1,
            },
        ];
        let (b, p) = (2, 8);
        let (start, x, t, m) = toy_problem(&layers, b, p, 5);
        assert_eq!(t.len(), b * 4 * p * p);
        let (mut pa, mut pb) = (start.clone(), start.clone());
        let (mut aa, mut ab) = (Adam::new(pa.len()), Adam::new(pb.len()));
        for _ in 0..5 {
            train_step(
                &layers,
                &mut pa,
                &mut aa,
                (&x, &t, &m),
                Loss::L2,
                3e-3,
                b,
                p,
            );
            fast::train_step(
                &layers,
                &mut pb,
                &mut ab,
                (&x, &t, &m),
                Loss::L2,
                3e-3,
                b,
                p,
            );
        }
        let worst = pa
            .iter()
            .zip(&pb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "fast and plain differ by {worst}");
        let mut params = start;
        let mut adam = Adam::new(params.len());
        let first = train_step(
            &layers,
            &mut params,
            &mut adam,
            (&x, &t, &m),
            Loss::L2,
            3e-3,
            b,
            p,
        );
        let mut last = first;
        for _ in 0..40 {
            last = train_step(
                &layers,
                &mut params,
                &mut adam,
                (&x, &t, &m),
                Loss::L2,
                3e-3,
                b,
                p,
            );
        }
        assert!(
            last < 0.7 * first,
            "the loss did not fall: {first} -> {last}"
        );
    }

    /// Adam on a toy problem makes the loss fall.
    #[test]
    fn training_lowers_the_loss() {
        let (b, p) = (2, 6);
        let (mut params, x, t, m) = toy_problem(&LAYERS, b, p, 3);
        let mut adam = Adam::new(params.len());
        let first = train_step(
            &LAYERS,
            &mut params,
            &mut adam,
            (&x, &t, &m),
            Loss::L1,
            3e-3,
            b,
            p,
        );
        let mut last = first;
        for _ in 0..150 {
            last = train_step(
                &LAYERS,
                &mut params,
                &mut adam,
                (&x, &t, &m),
                Loss::L1,
                3e-3,
                b,
                p,
            );
        }
        assert!(last < 0.5 * first, "loss {first} -> {last}");
    }
    #[test]
    fn fast_path_equals_the_plain_loops() {
        let (b, p) = (3, 9);
        let (params, x, target, mask) = toy_problem(&LAYERS, b, p, 11);
        let a = forward(&LAYERS, &params, &x, b, p);
        let f = fast::forward(&LAYERS, &params, &x, b, p);
        for (u, v) in a.iter().zip(&f) {
            let worst = u
                .iter()
                .zip(v)
                .map(|(s, t)| (s - t).abs())
                .fold(0.0, f32::max);
            assert!(worst < 1e-4, "activations differ by {worst}");
        }
        assert_eq!(fast::infer(&LAYERS, &params, &x, b, p), *f.last().unwrap());
        let denom = mask_denom(&mask);
        for kind in [Loss::L1, Loss::L2] {
            let (l1, dy) = loss_and_dy(kind, a.last().unwrap(), &target, &mask, denom, p);
            let g1 = backward(&LAYERS, &params, &a, dy.clone(), b, p);
            let g2 = fast::backward(&LAYERS, &params, &f, dy, b, p);
            let scale = g1.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            let worst = g1
                .iter()
                .zip(&g2)
                .map(|(s, t)| (s - t).abs())
                .fold(0.0, f32::max);
            assert!(
                worst < 1e-4 * scale.max(1.0),
                "{kind:?}: gradients differ by {worst} (largest {scale}, loss {l1})"
            );
        }
        // ten Adam steps on both ends in the same weights
        let (mut pa, mut pb) = (params.clone(), params);
        let (mut aa, mut ab) = (Adam::new(pa.len()), Adam::new(pb.len()));
        for _ in 0..10 {
            let la = train_step(
                &LAYERS,
                &mut pa,
                &mut aa,
                (&x, &target, &mask),
                Loss::L1,
                3e-3,
                b,
                p,
            );
            let lb = fast::train_step(
                &LAYERS,
                &mut pb,
                &mut ab,
                (&x, &target, &mask),
                Loss::L1,
                3e-3,
                b,
                p,
            );
            assert!(
                (la - lb).abs() < 1e-4 * la.abs().max(1.0),
                "loss {la} against {lb}"
            );
        }
        let worst = pa
            .iter()
            .zip(&pb)
            .map(|(s, t)| (s - t).abs())
            .fold(0.0, f32::max);
        assert!(worst < 1e-3, "weights differ by {worst}");
    }

    /// Dilated taps: the plain loops match finite differences and the fast path matches the plain loops.
    #[test]
    fn dilated_layers_are_consistent() {
        let layers = [
            Layer {
                cin: 3,
                cout: 4,
                relu: true,
                dil: 1,
            },
            Layer {
                cin: 4,
                cout: 4,
                relu: true,
                dil: 2,
            },
            Layer {
                cin: 4,
                cout: 4,
                relu: true,
                dil: 3,
            },
            Layer {
                cin: 4,
                cout: 3,
                relu: false,
                dil: 1,
            },
        ];
        let (b, p) = (2, 11);
        let (params, x, t, m) = toy_problem(&layers, b, p, 5);
        let denom = mask_denom(&m);
        let a = forward(&layers, &params, &x, b, p);
        let f = fast::forward(&layers, &params, &x, b, p);
        for (u, v) in a.iter().zip(&f) {
            let w = u
                .iter()
                .zip(v)
                .map(|(s, t)| (s - t).abs())
                .fold(0.0, f32::max);
            assert!(w < 1e-4, "activations differ by {w}");
        }
        let (_, dy) = loss_and_dy(Loss::L2, a.last().unwrap(), &t, &m, denom, p);
        let g1 = backward(&layers, &params, &a, dy.clone(), b, p);
        let g2 = fast::backward(&layers, &params, &f, dy, b, p);
        let w = g1
            .iter()
            .zip(&g2)
            .map(|(s, t)| (s - t).abs())
            .fold(0.0, f32::max);
        assert!(w < 1e-4, "gradients differ by {w}");
        let loss = |q: &[f32]| {
            let acts = forward(&layers, q, &x, b, p);
            loss_and_dy(Loss::L2, acts.last().unwrap(), &t, &m, denom, p).0
        };
        let mut worst: f32 = 0.0;
        for k in (0..params.len()).step_by(7) {
            let h = 1e-3;
            let (mut u, mut v) = (params.clone(), params.clone());
            u[k] += h;
            v[k] -= h;
            worst = worst.max(((loss(&u) - loss(&v)) / (2.0 * h) - g1[k]).abs());
        }
        assert!(worst < 2e-3, "finite differences differ by {worst}");
    }
}
