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
                                let iy = oy as i64 + ky as i64 - 1;
                                if iy < 0 || iy >= p as i64 {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let ix = ox as i64 + kx as i64 - 1;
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
    let dy = out
        .iter()
        .zip(target)
        .enumerate()
        .map(|(j, (&o, &t))| {
            let m = mask[j / (3 * p * p) * p * p + j % (p * p)];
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
                                let iy = oy as i64 + ky as i64 - 1;
                                if iy < 0 || iy >= p as i64 {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let ix = ox as i64 + kx as i64 - 1;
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
                                let oy = iy as i64 - ky as i64 + 1;
                                if oy < 0 || oy >= p as i64 {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let ox = ix as i64 - kx as i64 + 1;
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
    let denom = mask_denom(mask);
    let acts = forward(layers, params, x, b, p);
    let (loss, dy) = loss_and_dy(kind, acts.last().expect("a layer"), target, mask, denom, p);
    let grad = backward(layers, params, &acts, dy, b, p);
    adam.step(params, &grad, lr);
    loss
}

/// The number the loss is divided by: three colour values per masked cell (at least 1).
pub fn mask_denom(mask: &[f32]) -> f32 {
    (mask.iter().filter(|&&m| m > 0.0).count() as f32 * 3.0).max(1.0)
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
    let target: Vec<f32> = (0..b * 3 * p * p)
        .map(|j| {
            let (bb, c, pix) = (j / (3 * p * p), j / (p * p) % 3, j % (p * p));
            0.5 * x[(bb * cin + c % cin) * p * p + pix] + 0.2
        })
        .collect();
    let mask: Vec<f32> = (0..b * p * p)
        .map(|j| if j % 7 == 3 { 0.0 } else { 1.0 })
        .collect();
    (params, x, target, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYERS: [Layer; 3] = [
        Layer {
            cin: 3,
            cout: 4,
            relu: true,
        },
        Layer {
            cin: 4,
            cout: 4,
            relu: true,
        },
        Layer {
            cin: 4,
            cout: 3,
            relu: false,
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
}
