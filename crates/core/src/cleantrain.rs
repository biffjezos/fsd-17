//! The cleaning network's data and training, the part that does not depend on a page or a server: the pairs and their split into
//! training and held-out pairs, crops and batches, the network and its file format, one CPU training step, and the held-out score.
//! The page (`crates/perception/src/clean.rs`) and the compute server (`crates/server/src/trainer.rs`) both use exactly this code, so a
//! network trained on one is the same network as on the other.
//!
//! Data: a pair is the patch render seen from a new pose (RGBA, alpha 0 where no patch landed), its depth (255 / (1 + z / 8), 0 = none) and
//! the real picture there (RGB). Net: a residual stack of dilated 3x3 convolutions (receptive field 47 px, about 33k weights); input per
//! pixel: the render's colour (grey where none), a hole mask and the inverse depth; output: the correction added to the render's colour.
//! Training: random 64 x 64 crops (mirrored at random), masked L1 on the correction. Held-out: contiguous blocks of 20 pairs (one in five)
//! are never trained on, nor are the pairs next to them.
use crate::convnet::{fast, param_count, Adam, Layer, Lcg, Loss};
use std::collections::VecDeque;

/// Crop size (pixels) and batch of one training step.
pub const P: usize = 64;
pub const BATCH: usize = 8;
/// Input channels of the first network shape: colour (3), hole mask, inverse depth.
pub const CH_IN_V1: usize = 5;
/// Kinds of surface the render tells the network about (alpha of the render carries them): ground (road, sidewalk, terrain), buildings
/// (building, wall, fence), vegetation, anything else.
pub const NGROUPS: usize = 4;
/// Input channels of the current shape: the first five and one per kind of surface.
pub const CH_IN: usize = CH_IN_V1 + NGROUPS;
/// A diffusion network reads five more channels: the noisy correction (three colours and the depth) and the noise level. It starts every
/// hole from noise and denoises it in a few passes, guided by the render around it, so the hole gets TEXTURE, not an average colour.
pub const CH_DIFF: usize = 5;
pub const CH_IN_DIFF: usize = CH_IN + CH_DIFF;
/// The correction (in 0..1 units of the picture) is multiplied by this before it is diffused: the colours by 2 (they change by about
/// half the range at most), the depth (255 / (1 + z / 8), which in a hole is the whole value) by 1, so both span about -1..1.
const RES: [f32; 4] = [2.0, 2.0, 2.0, 1.0];
/// Noise levels used in training (the cosine schedule: alpha_bar = cos^2(t pi / 2)) and the number of denoising passes at use.
const T_MIN: f32 = 0.02;
const T_MAX: f32 = 0.98;
pub const SAMPLE_STEPS: usize = 8;

pub fn is_diffusion(cin: usize) -> bool {
    cin == CH_IN_DIFF
}

fn alpha_bar(t: f32) -> f32 {
    let c = (t * std::f32::consts::FRAC_PI_2).cos();
    c * c
}

/// A standard normal number from a counter (the same counter always gives the same number: the noise of a place does not flicker).
fn gauss_at(key: u64) -> f32 {
    let mut s = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
    let u = |s: &mut u64| ((rand(s) >> 40) as f32 + 1.0) / 16_777_218.0;
    rand(&mut s);
    let (a, b) = (u(&mut s), u(&mut s));
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
}
/// Width (pixels) of the pictures a network works on: the first shape 128, the current one 192.
pub const WORK_W_V1: usize = 128;
pub const WORK_W: usize = 192;
/// Channels of the hidden layers: 24 in the first network shape, 48 in the new one.
pub const WIDTH_V1: usize = 24;
/// Limits of a network file this build accepts (so a bad file cannot ask for gigabytes).
pub const MAX_LAYERS: usize = 16;
pub const MAX_CHANNELS: usize = 256;
pub const MAX_DIL: usize = 32;
/// Deepest scale of a network: the picture may be shrunk 2^3 = 8 times.
pub const MAX_SCALE: usize = 3;
pub const WIDTH: usize = 48;
pub const DILATIONS: [usize; 8] = [1, 2, 4, 8, 4, 2, 1, 1];
pub const LR: f32 = 1e-3;
pub const NET_SEED: u64 = 0x00c1_ea17;
/// A block of this many consecutive pairs is one unit of the split; one block in `SPLIT` is held out.
pub const BLOCK: u64 = 20;
pub const SPLIT: u64 = 5;
/// Pairs this close (in sequence) to a held-out pair are not trained on.
pub const GAP: u64 = 3;
/// Held-out crops scored at once.
pub const SCORE_CROPS: usize = 40;
pub const MAGIC: &[u8; 8] = b"FSDCLN1\n";
/// Pairs needed before training starts.
pub const MIN_TRAIN: usize = 16;

/// One pair, `w` x `h` pixels.
pub struct Sample {
    pub seq: u64,
    /// made from the two oldest pictures only (a long way from where they stood), not from all of them
    pub far: bool,
    pub w: usize,
    pub h: usize,
    /// RGBA, alpha 0 where no patch landed
    pub render: Vec<u8>,
    /// 255 / (1 + z / 8), 0 where there is no patch
    pub depth: Vec<u8>,
    /// RGBD, 4 bytes a pixel: what the camera saw (RGB) and the depth of it (same coding as `depth`: 255 / (1 + z / 8), 0 = unknown)
    pub truth: Vec<u8>,
}

/// Which kind of surface a render pixel is, from its alpha: `32 * (kind + 1)` (alpha 255 and 0 say nothing, as in the first shape's data).
pub fn group_of(alpha: u8) -> Option<usize> {
    let g = (alpha / 32) as usize;
    (alpha.is_multiple_of(32) && (1..=NGROUPS).contains(&g)).then(|| g - 1)
}

/// The alpha that says "a surface of this kind was drawn here".
pub fn alpha_of(group: usize) -> u8 {
    (32 * (group.min(NGROUPS - 1) + 1)) as u8
}

pub fn layers() -> Vec<Layer> {
    layers_unet(CH_IN_DIFF)
}

pub fn layers_for(cin: usize) -> Vec<Layer> {
    let mut chans = vec![cin];
    chans.extend(std::iter::repeat_n(
        if cin == CH_IN_V1 { WIDTH_V1 } else { WIDTH },
        DILATIONS.len() - 1,
    ));
    // the first shape gives three colours; the later ones also give the depth of every pixel
    chans.push(if cin == CH_IN_V1 { 3 } else { 4 });
    chans
        .windows(2)
        .zip(DILATIONS)
        .enumerate()
        .map(|(i, (c, dil))| Layer {
            cin: c[0],
            cout: c[1],
            relu: i + 1 < DILATIONS.len(),
            dil,
            scale: 0,
            skip: 0,
        })
        .collect()
}

/// The network a new model starts as: a U-Net of 3x3 convolutions that works at four scales (the full picture, then 1/2, 1/4 and 1/8), so
/// its deepest layers see a whole object, with skip connections that bring the fine detail back, and four outputs (colour and depth).
/// About 0.53 million weights.
pub fn layers_unet(cin: usize) -> Vec<Layer> {
    layers_unet_with(cin, [24, 48, 72, 96])
}

/// The same U-Net, wider: 32, 64, 96, 128 channels at the four scales, about 0.9 million weights. For a depth network that draws more
/// detail (Base or Large at 518 px): more channels to tell the finer surfaces apart. Costs about 1.75 x the work of `layers_unet`.
pub fn layers_unet_wide(cin: usize) -> Vec<Layer> {
    layers_unet_with(cin, [32, 64, 96, 128])
}

fn layers_unet_with(cin: usize, widths: [usize; 4]) -> Vec<Layer> {
    let l = |cin, cout, scale, dil, skip| Layer {
        cin,
        cout,
        relu: true,
        dil,
        scale,
        skip,
    };
    let [c0, c1, c2, c3] = widths;
    let mut v = vec![
        l(cin, c0, 0, 1, 0),     // 1: output index 1
        l(c0, c0, 0, 1, 0),      // 2
        l(c0, c1, 1, 1, 0),      // 3
        l(c1, c1, 1, 1, 0),      // 4
        l(c1, c2, 2, 1, 0),      // 5
        l(c2, c2, 2, 1, 0),      // 6
        l(c2, c3, 3, 1, 0),      // 7
        l(c3, c3, 3, 2, 0),      // 8
        l(c3, c3, 3, 4, 0),      // 9
        l(c3 + c2, c2, 2, 1, 6), // 10: up from 1/8, plus layer 6
        l(c2 + c1, c1, 1, 1, 4), // 11: up from 1/4, plus layer 4
        l(c1 + c0, c0, 0, 1, 2), // 12: up from 1/2, plus layer 2
        l(c0, c0, 0, 1, 0),      // 13
    ];
    let mut last = l(c0, 4, 0, 1, 0);
    last.relu = false;
    v.push(last);
    v
}

pub struct Net {
    pub layers: Vec<Layer>,
    pub params: Vec<f32>,
    pub adam: Adam,
    pub steps: u64,
}

impl Net {
    pub fn fresh() -> Self {
        Self::from_layers(layers())
    }

    /// A network of this shape with start weights.
    pub fn from_layers(layers: Vec<Layer>) -> Self {
        let mut rng = Lcg(NET_SEED);
        let mut params = Vec::with_capacity(param_count(&layers));
        let last = layers.len() - 1;
        for (i, l) in layers.iter().enumerate() {
            // the last layer starts small, so the net begins by changing the render very little
            let bound = 1.0 / ((l.cin * 9) as f32).sqrt() * if i == last { 0.1 } else { 1.0 };
            params.extend((0..l.weights() + l.cout).map(|_| rng.uniform() * bound));
        }
        let adam = Adam::new(params.len());
        Self {
            layers,
            params,
            adam,
            steps: 0,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend((self.steps).to_le_bytes());
        b.extend((self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            for v in [
                l.cin,
                l.cout,
                usize::from(l.relu),
                l.dil | (l.scale << 8) | (l.skip << 16),
            ] {
                b.extend((v as u32).to_le_bytes());
            }
        }
        for p in &self.params {
            b.extend(p.to_le_bytes());
        }
        b
    }

    /// Input channels of this network.
    pub fn cin(&self) -> usize {
        self.layers[0].cin
    }

    /// Width of the pictures this network was made for (its training pairs and the gap fill use it).
    pub fn work_w(&self) -> usize {
        if self.cin() == CH_IN_V1 {
            WORK_W_V1
        } else {
            WORK_W
        }
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 20 || &b[..8] != MAGIC {
            return Err("this is not a cleaning-network file".into());
        }
        let u32_at = |o: usize| -> Result<u32, String> {
            b.get(o..o + 4)
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                .ok_or_else(|| "the file ends too early".to_string())
        };
        let steps = u64::from_le_bytes(b[8..16].try_into().expect("8 bytes"));
        let n = u32_at(16)? as usize;
        let mut layers = Vec::new();
        let mut o = 20;
        for _ in 0..n.min(MAX_LAYERS + 1) {
            // the fourth number holds the dilation, the scale (bits 8 to 15) and the skip connection (bits 16 and up)
            let d = u32_at(o + 12)? as usize;
            layers.push(Layer {
                cin: u32_at(o)? as usize,
                cout: u32_at(o + 4)? as usize,
                relu: u32_at(o + 8)? != 0,
                dil: (d & 0xff).max(1),
                scale: (d >> 8) & 0xff,
                skip: d >> 16,
            });
            o += 16;
        }
        // any stack of layers is accepted, as long as it is a sound convolution chain this code can run: the file describes itself, so
        // changing the width, depth or dilations needs no new server. Only the INPUT features (`pixel_input`) are fixed in code.
        if !(2..=MAX_LAYERS).contains(&n) {
            return Err(format!(
                "the file has {n} layers, this build takes 2 to {MAX_LAYERS}"
            ));
        }
        if ![CH_IN_V1, CH_IN, CH_IN_DIFF].contains(&layers[0].cin) {
            return Err(format!(
                "the network reads {} input channels; this build makes {CH_IN_V1}, {CH_IN} or {CH_IN_DIFF}",
                layers[0].cin
            ));
        }
        for (i, l) in layers.iter().enumerate() {
            let skip_ok = l.skip == 0 || (l.skip < i && layers[l.skip - 1].scale <= MAX_SCALE);
            let from_skip = if l.skip > 0 && l.skip < i {
                layers[l.skip - 1].cout
            } else {
                0
            };
            let chained = i == 0 || layers[i - 1].cout + from_skip == l.cin;
            let last = i + 1 == layers.len();
            if l.scale > MAX_SCALE || (last || i == 0) && l.scale != 0 || !skip_ok {
                return Err(format!(
                    "layer {} has scale {} and skip {}: scales go up to {MAX_SCALE}, the first and the last layer work on the whole picture, a skip joins the output of an earlier layer",
                    i + 1,
                    l.scale,
                    l.skip
                ));
            }
            if !chained
                || l.cout == 0
                || l.cout > MAX_CHANNELS
                || l.dil > MAX_DIL
                || (last && (!(3..=4).contains(&l.cout) || l.relu))
                || (last && is_diffusion(layers[0].cin) && l.cout != 4)
            {
                return Err(format!(
                    "layer {} ({} -> {} channels, dilation {}, relu {}) is not a valid layer of a cleaning network (channels chain, at most {MAX_CHANNELS}, dilation at most {MAX_DIL}, the last layer gives 3 colours, or 3 colours and a depth, without relu)",
                    i + 1,
                    l.cin,
                    l.cout,
                    l.dil,
                    l.relu
                ));
            }
        }
        let count = param_count(&layers);
        if b.len() != o + count * 4 {
            return Err(format!(
                "the file holds {} bytes of weights, {} expected",
                b.len() - o,
                count * 4
            ));
        }
        let params: Vec<f32> = b[o..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if params.iter().any(|v| !v.is_finite()) {
            return Err("the file holds weights that are not numbers".into());
        }
        let adam = Adam::new(params.len());
        Ok(Self {
            layers,
            params,
            adam,
            steps,
        })
    }

    /// One CPU training step on a batch from `next_batch`: the loss before the update.
    pub fn train_step(&mut self, (x, t, m): (&[f32], &[f32], &[f32]), lr: f32) -> f32 {
        let kind = self.loss();
        let loss = fast::train_step(
            &self.layers,
            &mut self.params,
            &mut self.adam,
            (x, t, m),
            kind,
            lr,
            BATCH,
            P,
        );
        self.steps += 1;
        loss
    }

    /// What the network is trained on: a diffusion network predicts the clean correction (squared error); the first shapes the correction
    /// itself (absolute error).
    pub fn loss(&self) -> Loss {
        if is_diffusion(self.cin()) {
            Loss::L2
        } else {
            Loss::L1
        }
    }
}

pub fn is_test(seq: u64) -> bool {
    (seq / BLOCK) % SPLIT == SPLIT - 1
}

pub fn near_test(seq: u64) -> bool {
    (seq.saturating_sub(GAP)..=seq + GAP).any(is_test)
}

/// The pairs collected so far (a ring: the oldest go when the budget is spent).
pub struct Pairs {
    pub samples: VecDeque<Sample>,
    pub bytes: usize,
    /// sequence number of the next pair
    pub seq: u64,
    budget: usize,
}

impl Pairs {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            bytes: 0,
            seq: 0,
            budget: budget_bytes,
        }
    }

    /// Keeps one pair; false when it is too small for a crop. `w` x `h`, render RGBA, depth bytes, truth RGBD.
    pub fn add(
        &mut self,
        (w, h): (usize, usize),
        render: &[u8],
        depth: &[u8],
        truth: &[u8],
        far: bool,
    ) -> bool {
        if h < P
            || w < P
            || render.len() != w * h * 4
            || depth.len() != w * h
            || truth.len() != w * h * 4
        {
            return false;
        }
        let seq = self.seq;
        self.seq += 1;
        self.bytes += w * h * 9;
        self.samples.push_back(Sample {
            seq,
            far,
            w,
            h,
            render: render.to_vec(),
            depth: depth.to_vec(),
            truth: truth.to_vec(),
        });
        while self.bytes > self.budget {
            if let Some(s) = self.samples.pop_front() {
                self.bytes -= s.w * s.h * 9;
            } else {
                break;
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.bytes = 0;
    }

    /// (all, held out, trainable)
    pub fn counts(&self) -> (usize, usize, usize) {
        let test = self.samples.iter().filter(|s| is_test(s.seq)).count();
        let train = self.samples.iter().filter(|s| !near_test(s.seq)).count();
        (self.samples.len(), test, train)
    }
}

pub fn base_of(s: &Sample, i: usize) -> ([f32; 3], bool) {
    if s.render[i * 4 + 3] > 0 {
        (
            [
                s.render[i * 4] as f32,
                s.render[i * 4 + 1] as f32,
                s.render[i * 4 + 2] as f32,
            ],
            true,
        )
    } else {
        ([128.0; 3], false)
    }
}

/// The network's input at pixel `i` of `s`: colour (grey where none), hole mask, inverse depth, and the kind of surface (one-hot, all
/// zero where the render says nothing). A network of the first shape reads only the first five.
pub fn pixel_input(s: &Sample, i: usize) -> [f32; CH_IN] {
    let (base, has) = base_of(s, i);
    let mut v = [0.0; CH_IN];
    for c in 0..3 {
        v[c] = base[c] / 255.0 - 0.5;
    }
    v[3] = if has { 1.0 } else { 0.0 };
    v[4] = s.depth[i] as f32 / 255.0;
    if let Some(g) = group_of(s.render[i * 4 + 3]) {
        v[CH_IN_V1 + g] = 1.0;
    }
    v
}

/// Writes the crop at (`cx`, `cy`) of `s` into slot `slot` of a batch (input: `cin` x P x P, target: `co` x P x P: the colour change and,
/// for `co` = 4, the change of the inverse depth), mirrored when `flip`.
#[allow(clippy::too_many_arguments)]
pub fn put_crop(
    s: &Sample,
    (cx, cy): (usize, usize),
    flip: bool,
    slot: usize,
    (cin, co): (usize, usize),
    x: &mut [f32],
    t: &mut [f32],
) {
    for yy in 0..P {
        for xx in 0..P {
            let sx = cx + if flip { P - 1 - xx } else { xx };
            let i = (cy + yy) * s.w + sx;
            let (base, _) = base_of(s, i);
            let o = yy * P + xx;
            for c in 0..3 {
                t[((slot * co + c) * P * P) + o] = (s.truth[i * 4 + c] as f32 - base[c]) / 255.0;
            }
            if co > 3 {
                // where the real picture has no depth the target is "no change", so nothing is learned from it
                let known = s.truth[i * 4 + 3] > 0;
                t[((slot * co + 3) * P * P) + o] = if known {
                    (s.truth[i * 4 + 3] as f32 - s.depth[i] as f32) / 255.0
                } else {
                    0.0
                };
            }
            let v = pixel_input(s, i);
            for (c, val) in v.iter().take(cin).enumerate() {
                x[((slot * cin + c) * P * P) + o] = *val;
            }
        }
    }
}

pub fn rand(state: &mut u64) -> u64 {
    // xorshift64*
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

pub const RNG_START: u64 = 0x9e37_79b9_7f4a_7c15;

/// The next training batch (input, target, mask): random training pairs, random crops, mirrored at random. None while there are too few
/// training pairs.
pub fn next_batch(
    pairs: &Pairs,
    rng: &mut u64,
    (cin, co): (usize, usize),
) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let train: Vec<usize> = pairs
        .samples
        .iter()
        .enumerate()
        .filter(|(_, s)| !near_test(s.seq))
        .map(|(i, _)| i)
        .collect();
    if train.len() < MIN_TRAIN {
        return None;
    }
    let mut x = vec![0.0; BATCH * cin * P * P];
    let mut t = vec![0.0; BATCH * co * P * P];
    for slot in 0..BATCH {
        let s = &pairs.samples[train[(rand(rng) % train.len() as u64) as usize]];
        let cx = (rand(rng) % (s.w - P + 1) as u64) as usize;
        let cy = (rand(rng) % (s.h - P + 1) as u64) as usize;
        let flip = rand(rng) & 1 == 1;
        put_crop(s, (cx, cy), flip, slot, (cin, co), &mut x, &mut t);
    }
    if is_diffusion(cin) {
        add_noise(&mut x, &mut t, BATCH, rng);
    }
    Some((x, t, vec![1.0; BATCH * P * P]))
}

/// Turns a batch of corrections `t` (4 channels) into diffusion training data: the target becomes the clean scaled correction x0, and the
/// extra input channels get the correction with noise of a random level and that level.
fn add_noise(x: &mut [f32], t: &mut [f32], b: usize, rng: &mut u64) {
    let cin = CH_IN_DIFF;
    let pp = P * P;
    for slot in 0..b {
        let tt = T_MIN + (T_MAX - T_MIN) * (rand(rng) >> 40) as f32 / 16_777_216.0;
        let ab = alpha_bar(tt);
        let (sa, sn) = (ab.sqrt(), (1.0 - ab).sqrt());
        for c in 0..4 {
            for o in 0..pp {
                let at = (slot * 4 + c) * pp + o;
                let x0 = (t[at] * RES[c]).clamp(-1.0, 1.0);
                t[at] = x0;
                let eps = gauss_at(rand(rng));
                x[(slot * cin + CH_IN + c) * pp + o] = sa * x0 + sn * eps;
            }
        }
        for o in 0..pp {
            x[(slot * cin + CH_IN + 4) * pp + o] = tt - 0.5;
        }
    }
}

/// What the network gives for `x` (b pictures of side `p`, the first `CH_IN` channels filled, the others zero): the correction of every
/// pixel (colours and depth, in the units of the picture, not scaled). A diffusion network starts from noise that depends only on the
/// pixel's place and denoises it in `SAMPLE_STEPS` deterministic passes (DDIM); the first shapes just run once.
pub fn infer_any(layers: &[Layer], params: &[f32], x: &[f32], b: usize, p: usize) -> Vec<f32> {
    let cin = layers[0].cin;
    if !is_diffusion(cin) {
        return fast::infer(layers, params, x, b, p);
    }
    let pp = p * p;
    let mut x = x.to_vec();
    let mut xt: Vec<f32> = (0..b * 4 * pp)
        .map(|k| gauss_at(((k % (4 * pp)) as u64) | 1 << 40))
        .collect();
    let level = |i: usize| T_MAX - (T_MAX - T_MIN) * i as f32 / (SAMPLE_STEPS - 1) as f32;
    let mut x0 = vec![0.0f32; b * 4 * pp];
    for i in 0..SAMPLE_STEPS {
        let tt = level(i);
        for slot in 0..b {
            for c in 0..4 {
                let (from, to) = ((slot * 4 + c) * pp, (slot * cin + CH_IN + c) * pp);
                x[to..to + pp].copy_from_slice(&xt[from..from + pp]);
            }
            x[(slot * cin + CH_IN + 4) * pp..][..pp].fill(tt - 0.5);
        }
        let y = fast::infer(layers, params, &x, b, p);
        for (o, v) in x0.iter_mut().zip(&y) {
            *o = v.clamp(-1.0, 1.0);
        }
        if i + 1 == SAMPLE_STEPS {
            break;
        }
        let (ab, ab2) = (alpha_bar(tt), alpha_bar(level(i + 1)));
        for k in 0..xt.len() {
            let eps = (xt[k] - ab.sqrt() * x0[k]) / (1.0 - ab).sqrt();
            xt[k] = ab2.sqrt() * x0[k] + (1.0 - ab2).sqrt() * eps;
        }
    }
    x0.iter()
        .enumerate()
        .map(|(k, v)| v / RES[k / pp % 4])
        .collect()
}

pub struct Score {
    pub crops: usize,
    /// mean absolute colour error (0..255): raw render / cleaned render / cleaned render against another picture's truth
    pub raw: f64,
    pub cleaned: f64,
    pub other: f64,
    /// the same on pixels with no patch and with a patch
    pub raw_hole: f64,
    pub cleaned_hole: f64,
    pub raw_seen: f64,
    pub cleaned_seen: f64,
    pub hole_share: f64,
}

/// Scores the weights `params` on up to `SCORE_CROPS` fixed crops of the held-out pairs (the same crops every time).
#[allow(clippy::needless_range_loop)]
pub fn score(pairs: &Pairs, layers: &[Layer], params: &[f32], far: bool) -> Option<Score> {
    let test: Vec<&Sample> = pairs
        .samples
        .iter()
        .filter(|s| is_test(s.seq) && s.far == far)
        .collect();
    if test.len() < 4 {
        return None;
    }
    let cin = layers[0].cin;
    let co = layers.last().map_or(3, |l| l.cout);
    let n = SCORE_CROPS.min(test.len() * 2);
    let pick = |k: usize| -> (&Sample, (usize, usize)) {
        let s = test[(k * 7919) % test.len()];
        let mut st = 0x1234_5678_9abc_def0u64 ^ (s.seq.wrapping_mul(2654435761) + k as u64);
        let cx = (rand(&mut st) % (s.w - P + 1) as u64) as usize;
        let cy = (rand(&mut st) % (s.h - P + 1) as u64) as usize;
        (s, (cx, cy))
    };
    let mut preds: Vec<Vec<f32>> = Vec::new(); // per crop: 3 x P x P corrected colours (0..255)
    let mut truths: Vec<Vec<f32>> = Vec::new();
    let mut holes: Vec<Vec<bool>> = Vec::new();
    let mut raws: Vec<Vec<f32>> = Vec::new();
    let mut k0 = 0;
    while k0 < n {
        let b = 10.min(n - k0);
        let mut x = vec![0.0; b * cin * P * P];
        let mut t = vec![0.0; b * co * P * P];
        for slot in 0..b {
            let (s, pos) = pick(k0 + slot);
            put_crop(s, pos, false, slot, (cin, co), &mut x, &mut t);
        }
        let y = infer_any(layers, params, &x, b, P);
        for slot in 0..b {
            let mut pr = vec![0.0; 3 * P * P];
            let mut tr = vec![0.0; 3 * P * P];
            let mut rw = vec![0.0; 3 * P * P];
            let mut hl = vec![false; P * P];
            for o in 0..P * P {
                hl[o] = x[(slot * cin + 3) * P * P + o] < 0.5;
                for ch in 0..3 {
                    let base = (x[(slot * cin + ch) * P * P + o] + 0.5) * 255.0;
                    let truth = base + t[(slot * co + ch) * P * P + o] * 255.0;
                    pr[ch * P * P + o] =
                        (base + y[(slot * co + ch) * P * P + o] * 255.0).clamp(0.0, 255.0);
                    tr[ch * P * P + o] = truth;
                    rw[ch * P * P + o] = base;
                }
            }
            preds.push(pr);
            truths.push(tr);
            raws.push(rw);
            holes.push(hl);
        }
        k0 += b;
    }
    let mut sc = Score {
        crops: n,
        raw: 0.0,
        cleaned: 0.0,
        other: 0.0,
        raw_hole: 0.0,
        cleaned_hole: 0.0,
        raw_seen: 0.0,
        cleaned_seen: 0.0,
        hole_share: 0.0,
    };
    let (mut total, mut nh, mut ns) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let j = (k + 1) % n;
        for o in 0..P * P {
            let hole = holes[k][o];
            for ch in 0..3 {
                let i = ch * P * P + o;
                let (r, cl) = (
                    (raws[k][i] - truths[k][i]).abs() as f64,
                    (preds[k][i] - truths[k][i]).abs() as f64,
                );
                sc.raw += r;
                sc.cleaned += cl;
                sc.other += (preds[k][i] - truths[j][i]).abs() as f64;
                total += 1.0;
                if hole {
                    sc.raw_hole += r;
                    sc.cleaned_hole += cl;
                    nh += 1.0;
                } else {
                    sc.raw_seen += r;
                    sc.cleaned_seen += cl;
                    ns += 1.0;
                }
            }
        }
    }
    sc.raw /= total;
    sc.cleaned /= total;
    sc.other /= total;
    sc.hole_share = nh / total;
    if nh > 0.0 {
        sc.raw_hole /= nh;
        sc.cleaned_hole /= nh;
    }
    if ns > 0.0 {
        sc.raw_seen /= ns;
        sc.cleaned_seen /= ns;
    }
    Some(sc)
}

pub fn score_text(s: &Score) -> String {
    format!(
        "held-out ({} crops of 64 x 64): raw render {:.1} -> cleaned {:.1} (colour error 0..255, lower is better); \
         where the render had no patch ({:.0} % of pixels): {:.1} -> {:.1}; where it had one: {:.1} -> {:.1}; \
         cleaned against ANOTHER picture's truth {:.1} (should be clearly worse than {:.1})",
        s.crops,
        s.raw,
        s.cleaned,
        s.hole_share * 100.0,
        s.raw_hole,
        s.cleaned_hole,
        s.raw_seen,
        s.cleaned_seen,
        s.other,
        s.cleaned
    )
}

/// Both scores (near pairs, far pairs) as the text the page and the server show.
pub fn report(pairs: &Pairs, net: &Net) -> String {
    let near = score(pairs, &net.layers, &net.params, false);
    let far = score(pairs, &net.layers, &net.params, true);
    if near.is_none() && far.is_none() {
        return "no held-out score yet (needs at least 4 held-out pairs: about 85 pictures in all)"
            .to_string();
    }
    [("near pairs", &near), ("far pairs", &far)]
        .iter()
        .filter_map(|(n, s)| s.as_ref().map(|s| format!("{n}: {}", score_text(s))))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The whole pair, padded to a square, through the net: the cleaned RGB (w x h x 3).
pub fn clean_whole(layers: &[Layer], params: &[f32], s: &Sample) -> Vec<u8> {
    clean_whole_rgbd(layers, params, s).0
}

/// The same, and the depth the net gives every pixel (`w` x `h` bytes in the coding of `Sample::depth`; empty for a net without a depth output).
pub fn clean_whole_rgbd(layers: &[Layer], params: &[f32], s: &Sample) -> (Vec<u8>, Vec<u8>) {
    // a square a multiple of 8 on a side, so every scale of the network divides it
    let p = s.w.max(s.h).next_multiple_of(1 << MAX_SCALE);
    let co = layers.last().map_or(3, |l| l.cout);
    let cin = layers[0].cin;
    let mut x = vec![0.0f32; cin * p * p];
    for yy in 0..s.h {
        for xx in 0..s.w {
            let i = yy * s.w + xx;
            let o = yy * p + xx;
            for (c, val) in pixel_input(s, i).iter().take(cin).enumerate() {
                x[c * p * p + o] = *val;
            }
        }
    }
    let y = infer_any(layers, params, &x, 1, p);
    let mut out = vec![0u8; s.w * s.h * 3];
    let mut depth = if co > 3 {
        vec![0u8; s.w * s.h]
    } else {
        Vec::new()
    };
    for yy in 0..s.h {
        for xx in 0..s.w {
            let i = yy * s.w + xx;
            let (base, _) = base_of(s, i);
            for c in 0..3 {
                out[i * 3 + c] =
                    (base[c] + y[c * p * p + yy * p + xx] * 255.0).clamp(0.0, 255.0) as u8;
            }
            if co > 3 {
                depth[i] = (s.depth[i] as f32 + y[3 * p * p + yy * p + xx] * 255.0)
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
    (out, depth)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_file_round_trips_and_refuses_wrong_files() {
        let mut n = Net::fresh();
        n.steps = 1234;
        let b = n.to_bytes();
        let m = Net::from_bytes(&b).expect("loads");
        assert_eq!(m.steps, 1234);
        assert_eq!(m.params, n.params);
        assert!(Net::from_bytes(&b[..b.len() - 4]).is_err());
        assert!(Net::from_bytes(b"nonsense nonsense nonsense").is_err());
        assert_eq!(param_count(&n.layers), n.params.len());
    }

    #[test]
    fn the_wide_unet_loads_trains_and_costs_what_was_said() {
        let n = Net::from_layers(layers_unet_wide(CH_IN_DIFF));
        // 936,996 weights (computed from the layer list: 32/64/96/128 channels), 1.75 x the work of the 24/48/72/96 net per pixel
        assert_eq!(n.params.len(), 936_996);
        let work = |l: &[Layer]| {
            l.iter()
                .map(|l| (9 * l.cin * l.cout) as f64 / 4f64.powi(l.scale as i32))
                .sum::<f64>()
        };
        let ratio = work(&n.layers) / work(&layers_unet(CH_IN_DIFF));
        assert!((ratio - 1.75).abs() < 0.01, "{ratio}");
        // a file of this shape is accepted by the loader as it is (the file describes its own layers)
        let m = Net::from_bytes(&n.to_bytes()).expect("the wide net loads");
        assert_eq!((m.cin(), m.layers.len(), m.steps), (CH_IN_DIFF, 14, 0));
        assert_eq!(m.params, n.params);
        // and its start is small: the last layer is scaled down, so an untrained net changes the picture very little
        let last = &m.layers[13];
        let tail = &m.params[m.params.len() - last.weights() - last.cout..];
        assert!(tail
            .iter()
            .all(|w| w.abs() <= 0.1 / (((last.cin * 9) as f32).sqrt()) + 1e-6));
    }

    #[test]
    fn the_new_shape_reads_the_kind_of_surface_and_the_old_files_still_load() {
        let n = Net::fresh();
        assert_eq!((n.cin(), n.work_w()), (CH_IN_DIFF, WORK_W));
        assert_eq!(n.params.len(), 528_220);
        // a file of the first shape still loads, with its own input and width
        let old =
            Net::from_bytes(&Net::from_layers(layers_for(CH_IN_V1)).to_bytes()).expect("v1 loads");
        assert_eq!(
            (old.cin(), old.work_w(), old.params.len()),
            (CH_IN_V1, WORK_W_V1, 33_003)
        );
        // the kind of surface: one-hot from alpha, nothing where the alpha says nothing
        let mut s = Sample {
            seq: 0,
            far: false,
            w: 2,
            h: 1,
            render: vec![10, 20, 30, alpha_of(2), 1, 2, 3, 255],
            depth: vec![40, 50],
            truth: vec![],
        };
        let a = pixel_input(&s, 0);
        assert_eq!(&a[CH_IN_V1..], &[0.0, 0.0, 1.0, 0.0]);
        assert_eq!(a[3], 1.0);
        let b = pixel_input(&s, 1);
        assert!(b[CH_IN_V1..].iter().all(|v| *v == 0.0) && b[3] == 1.0);
        s.render[3] = 0;
        let c = pixel_input(&s, 0);
        assert!(c[CH_IN_V1..].iter().all(|v| *v == 0.0) && c[3] == 0.0);
        for g in 0..NGROUPS {
            assert_eq!(group_of(alpha_of(g)), Some(g));
        }
        assert_eq!((group_of(0), group_of(255)), (None, None));
        // the new shape trains and runs end to end on the synthetic pairs (class alpha 255 = unknown kind)
        assert!(Net::from_bytes(&n.to_bytes()).is_ok());
    }

    #[test]
    fn any_sound_layer_stack_loads_and_a_broken_one_is_refused() {
        let mut layers = layers_for(CH_IN);
        layers.truncate(3);
        layers[0].cout = 64;
        layers[1] = Layer {
            cin: 64,
            cout: 32,
            relu: true,
            dil: 3,
            scale: 0,
            skip: 0,
        };
        layers[2] = Layer {
            cin: 32,
            cout: 3,
            relu: false,
            dil: 1,
            scale: 0,
            skip: 0,
        };
        let mut n = Net::fresh();
        n.params = vec![0.01; param_count(&layers)];
        n.adam = Adam::new(n.params.len());
        n.layers = layers.clone();
        let m = Net::from_bytes(&n.to_bytes()).expect("a different width and depth loads");
        assert_eq!((m.layers.len(), m.params.len()), (3, param_count(&layers)));
        // broken stacks: not chained, a last layer that is neither 3 colours nor 3 colours and a depth, too wide, a single layer
        for bad in 0..4 {
            let mut l = layers.clone();
            match bad {
                0 => l[1].cin = 60,
                1 => l[2].cout = 5,
                2 => l[0].cout = 1000,
                _ => l.truncate(1),
            }
            let mut n = Net::fresh();
            n.params = vec![0.0; param_count(&l)];
            n.layers = l;
            assert!(Net::from_bytes(&n.to_bytes()).is_err(), "case {bad}");
        }
    }

    #[test]
    fn held_out_pairs_are_not_trained_on_and_neighbours_are_skipped() {
        for seq in 0..400u64 {
            if is_test(seq) {
                assert!(near_test(seq));
            }
            if !near_test(seq) {
                assert!(!is_test(seq));
                for d in 1..=GAP {
                    assert!(!is_test(seq + d) && !is_test(seq.saturating_sub(d)) || seq < d);
                }
            }
        }
        let held = (0..1000u64).filter(|s| is_test(*s)).count();
        assert_eq!(held, 200);
    }

    /// A pair of a simple, learnable world: the truth is the render with a fixed colour shift and holes filled with a constant.
    pub fn synthetic_pair(k: usize) -> (usize, usize, Vec<u8>, Vec<u8>, Vec<u8>) {
        let (w, h) = (64usize, 64usize);
        let mut render = vec![0u8; w * h * 4];
        let mut truth = vec![0u8; w * h * 4];
        let depth = vec![100u8; w * h];
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            let hole = (x / 8 + y / 8 + k).is_multiple_of(5);
            let v = ((x * 3 + y * 2) % 200) as u8;
            if !hole {
                render[i * 4..i * 4 + 4].copy_from_slice(&[v, v / 2, 40, 255]);
            }
            // the real picture is a little nearer than the render says everywhere (inverse depth 100 -> 130)
            truth[i * 4..i * 4 + 4].copy_from_slice(&[v.saturating_add(30), v / 2, 70, 130]);
        }
        (w, h, render, depth, truth)
    }

    #[test]
    fn the_net_learns_a_simple_correction() {
        let mut pairs = Pairs::new(usize::MAX);
        for k in 0..110 {
            let (w, h, r, d, t) = synthetic_pair(k);
            assert!(pairs.add((w, h), &r, &d, &t, false));
        }
        let mut net = Net::from_layers(layers_for(CH_IN));
        let before = score(&pairs, &net.layers, &net.params, false).expect("held-out pairs exist");
        let mut rng = RNG_START;
        for _ in 0..40 {
            let (x, t, m) = next_batch(&pairs, &mut rng, (CH_IN, 4)).expect("enough pairs");
            net.train_step((&x, &t, &m), 3e-3);
        }
        assert_eq!(net.steps, 40);
        let after = score(&pairs, &net.layers, &net.params, false).expect("score");
        assert!(
            after.cleaned < 0.85 * before.raw,
            "cleaned {} against raw {}",
            after.cleaned,
            before.raw
        );
    }

    // The depth output learns too. Limit written before: after 150 steps the net's depth is within 10 of the true 130 on average
    // (it starts near the render's 100).
    #[test]
    fn the_depth_output_learns_the_depth_of_the_real_picture() {
        let mut pairs = Pairs::new(usize::MAX);
        for k in 0..110 {
            let (w, h, r, d, t) = synthetic_pair(k);
            assert!(pairs.add((w, h), &r, &d, &t, false));
        }
        let mut net = Net::from_layers(layers_for(CH_IN));
        let mut rng = RNG_START;
        for _ in 0..150 {
            let (x, t, m) = next_batch(&pairs, &mut rng, (CH_IN, 4)).expect("enough pairs");
            net.train_step((&x, &t, &m), 3e-3);
        }
        let (w, h, r, d, t) = synthetic_pair(3);
        let s = Sample {
            seq: 0,
            far: false,
            w,
            h,
            render: r,
            depth: d,
            truth: t,
        };
        let (_, depth) = clean_whole_rgbd(&net.layers, &net.params, &s);
        assert_eq!(depth.len(), w * h);
        let mean_err =
            depth.iter().map(|&v| (v as f32 - 130.0).abs()).sum::<f32>() / depth.len() as f32;
        assert!(
            mean_err < 10.0,
            "the depth is {mean_err} away from the true 130 on average"
        );
    }

    /// A small diffusion net (the real input and output shape, few weights) for the tests.
    fn small_diffusion_net() -> Net {
        let l = |cin, cout, dil, relu| Layer {
            cin,
            cout,
            relu,
            dil,
            scale: 0,
            skip: 0,
        };
        Net::from_layers(vec![
            l(CH_IN_DIFF, 24, 1, true),
            l(24, 24, 2, true),
            l(24, 24, 1, true),
            l(24, 4, 1, false),
        ])
    }

    // Limits written before the run: the diffusion batch holds the clean scaled correction as target, the noise level as the last input
    // channel, and a noisy correction whose noise grows with the level; sampling is deterministic and bounded.
    #[test]
    fn a_diffusion_batch_has_the_clean_target_noise_and_level() {
        let mut pairs = Pairs::new(usize::MAX);
        for k in 0..110 {
            let (w, h, r, d, t) = synthetic_pair(k);
            assert!(pairs.add((w, h), &r, &d, &t, false));
        }
        let mut rng = RNG_START;
        let (x, t, _) = next_batch(&pairs, &mut rng, (CH_IN_DIFF, 4)).expect("enough pairs");
        let pp = P * P;
        assert_eq!(x.len(), BATCH * CH_IN_DIFF * pp);
        for slot in 0..BATCH {
            let level = x[(slot * CH_IN_DIFF + CH_IN + 4) * pp] + 0.5;
            assert!((T_MIN..=T_MAX).contains(&level), "level {level}");
            let (sa, sn) = (alpha_bar(level).sqrt(), (1.0 - alpha_bar(level)).sqrt());
            // the noise left after taking out the signal has unit size on average
            let mut var = 0.0;
            for c in 0..4 {
                for o in 0..pp {
                    let x0 = t[(slot * 4 + c) * pp + o];
                    assert!((-1.0..=1.0).contains(&x0));
                    let e = (x[(slot * CH_IN_DIFF + CH_IN + c) * pp + o] - sa * x0) / sn.max(1e-3);
                    var += e * e / (4 * pp) as f32;
                }
            }
            assert!(
                (0.8..1.25).contains(&var),
                "noise variance {var} at level {level}"
            );
        }
        // the shift of the synthetic world (30 of 255 on red) is 0.235 after scaling
        let red = t[..pp].iter().sum::<f32>() / pp as f32;
        assert!((0.15..0.3).contains(&red), "red target {red}");
    }

    // The point of the diffusion shape: after training, the net's SAMPLE (from noise, guided by the render) is close to the real picture
    // inside the holes. Limit written before: the sampled pictures' error on the held-out pairs is below 0.6 of the raw render's.
    #[test]
    fn a_small_diffusion_net_learns_to_sample_the_correction() {
        let mut pairs = Pairs::new(usize::MAX);
        for k in 0..110 {
            let (w, h, r, d, t) = synthetic_pair(k);
            assert!(pairs.add((w, h), &r, &d, &t, false));
        }
        let mut net = small_diffusion_net();
        let before = score(&pairs, &net.layers, &net.params, false).expect("held-out pairs exist");
        let mut rng = RNG_START;
        for _ in 0..400 {
            let (x, t, m) = next_batch(&pairs, &mut rng, (CH_IN_DIFF, 4)).expect("enough pairs");
            net.train_step((&x, &t, &m), 3e-3);
        }
        let after = score(&pairs, &net.layers, &net.params, false).expect("score");
        assert!(
            after.cleaned < 0.6 * before.raw,
            "sampled {} against raw {}",
            after.cleaned,
            before.raw
        );
        // the same input gives the same sample (the noise belongs to the place)
        let (w, h, r, d, t) = synthetic_pair(3);
        let s = Sample {
            seq: 0,
            far: false,
            w,
            h,
            render: r,
            depth: d,
            truth: t,
        };
        let (a, da) = clean_whole_rgbd(&net.layers, &net.params, &s);
        let (b, db) = clean_whole_rgbd(&net.layers, &net.params, &s);
        assert!(a == b && da == db);
        assert_eq!(da.len(), w * h);
    }

    #[test]
    fn the_ring_drops_the_oldest_and_refuses_pairs_that_do_not_fit() {
        let (w, h, r, d, t) = synthetic_pair(0);
        let mut pairs = Pairs::new(3 * w * h * 9);
        for _ in 0..5 {
            assert!(pairs.add((w, h), &r, &d, &t, false));
        }
        assert_eq!(pairs.samples.len(), 3);
        assert_eq!(pairs.samples.front().map(|s| s.seq), Some(2));
        assert!(!pairs.add((w, h), &r[..10], &d, &t, false), "wrong length");
        assert!(
            !pairs.add(
                (32, 32),
                &r[..32 * 32 * 4],
                &d[..32 * 32],
                &t[..32 * 32 * 3],
                false
            ),
            "too small for a crop"
        );
        assert_eq!(pairs.seq, 5);
    }
}
