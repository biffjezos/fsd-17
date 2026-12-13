//! The cleaning network's trainer on a CUDA card. The kernels are those of `fsd-gputrain` (WGSL) written in CUDA C (`kernels.cu`), compiled
//! by NVRTC when the net is made; the order of the passes, the buffers and the maths are the same as there and as in
//! `birdseye_core::convnet`, which is what the tests compare with.
//!
//! The CUDA driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so.12`) are loaded at run time. A machine without them gets an error that names
//! the missing library; nothing else trains instead.
//!
//! The passes are generic over `Dev` (allocate, copy, launch). `Cuda` is the card; the tests run the same passes on `Host`, the kernels
//! compiled with a C++ compiler and run on the CPU, so the kernels and their order are checked without a card.
use birdseye_core::convnet::{
    act_scale, bias_correction, mask_denom_co, offsets, param_count, side, skip_channels, Layer,
    Loss, BETA1, BETA2, EPSILON,
};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

/// The CUDA C source with the Adam constants of `convnet` put in.
pub fn kernel_source() -> String {
    include_str!("kernels.cu")
        .replace("@BETA1@", &format!("{BETA1:?}f"))
        .replace("@BETA2@", &format!("{BETA2:?}f"))
}

/// Threads per block of every kernel.
pub const BLOCK: u32 = 256;

/// The values every kernel gets, by value (the same 16 words as the WGSL uniform).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Uni {
    pub b: u32,
    pub cin: u32,
    pub cout: u32,
    pub p: u32,
    pub w_off: u32,
    pub b_off: u32,
    pub flag: u32,
    pub n: u32,
    pub f0: f32,
    pub f1: f32,
    pub f2: f32,
    pub f3: f32,
    pub dil: u32,
    pub pad: [u32; 3],
}
// SAFETY: plain old data, 64 bytes, the same layout as `struct U` in kernels.cu
unsafe impl DeviceRepr for Uni {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Fwd,
    Loss,
    SumPart,
    BwdIn,
    BwdW,
    Gather,
    Scatter,
    ReluMask,
    Adam,
}

impl Kernel {
    pub const ALL: [Kernel; 9] = [
        Kernel::Fwd,
        Kernel::Loss,
        Kernel::SumPart,
        Kernel::BwdIn,
        Kernel::BwdW,
        Kernel::Gather,
        Kernel::Scatter,
        Kernel::ReluMask,
        Kernel::Adam,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Fwd => "fwd",
            Kernel::Loss => "loss",
            Kernel::SumPart => "sum_part",
            Kernel::BwdIn => "bwd_in",
            Kernel::BwdW => "bwd_w",
            Kernel::Gather => "gather",
            Kernel::Scatter => "scatter",
            Kernel::ReluMask => "relu_mask",
            Kernel::Adam => "adam",
        }
    }
}

/// Where the passes run: memory, copies and launches. Every error is a text; none is answered with another device.
pub trait Dev {
    type Buf;
    fn alloc(&self, floats: usize) -> Result<Self::Buf, String>;
    fn upload(&self, buf: &mut Self::Buf, data: &[f32]) -> Result<(), String>;
    fn download(&self, buf: &Self::Buf) -> Result<Vec<f32>, String>;
    /// `threads` threads of kernel `k` with the values `u` and up to five buffers (None = null).
    fn launch(
        &self,
        k: Kernel,
        threads: u32,
        u: &Uni,
        bufs: [Option<&Self::Buf>; 5],
    ) -> Result<(), String>;
}

fn text<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{what}: {e:?}")
}

/// Runs a call that loads a CUDA library: the loader panics with its list of names when the library is missing; the answer is the first
/// line of that text, without the panic report.
fn loading<T>(what: &str, f: impl FnOnce() -> T + std::panic::UnwindSafe) -> Result<T, String> {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(f);
    std::panic::set_hook(hook);
    r.map_err(|p| {
        let why = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        let first = why.split(" - searched").next().unwrap_or(&why);
        format!("{what} not available: {}", first.trim())
    })
}

/// A CUDA card.
pub struct Cuda {
    stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, CudaFunction>,
    pub name: String,
}

impl Cuda {
    /// Opens card `ordinal` and compiles the kernels for it.
    pub fn new(ordinal: usize) -> Result<Self, String> {
        let ctx = loading("CUDA driver", || CudaContext::new(ordinal))?
            .map_err(text(&format!("CUDA card {ordinal}")))?;
        let name = ctx.name().map_err(text("CUDA card name"))?;
        // one stream, in order: no event bookkeeping between buffers
        // SAFETY: only this stream uses the buffers
        unsafe { ctx.disable_event_tracking() };
        let ptx = loading("NVRTC", || cudarc::nvrtc::compile_ptx(kernel_source()))?
            .map_err(text("CUDA kernels do not compile"))?;
        let module = ctx.load_module(ptx).map_err(text("CUDA module"))?;
        let mut funcs = HashMap::new();
        for k in Kernel::ALL {
            funcs.insert(
                k.name(),
                module
                    .load_function(k.name())
                    .map_err(text(&format!("CUDA kernel {}", k.name())))?,
            );
        }
        Ok(Self {
            stream: ctx.default_stream(),
            funcs,
            name,
        })
    }
}

impl Dev for Cuda {
    type Buf = CudaSlice<f32>;

    fn alloc(&self, floats: usize) -> Result<Self::Buf, String> {
        self.stream
            .alloc_zeros::<f32>(floats.max(1))
            .map_err(text("CUDA memory"))
    }

    fn upload(&self, buf: &mut Self::Buf, data: &[f32]) -> Result<(), String> {
        let mut view = buf.slice_mut(..data.len());
        self.stream
            .memcpy_htod(data, &mut view)
            .map_err(text("CUDA copy to the card"))
    }

    fn download(&self, buf: &Self::Buf) -> Result<Vec<f32>, String> {
        self.stream.clone_dtoh(buf).map_err(text("CUDA copy back"))
    }

    fn launch(
        &self,
        k: Kernel,
        threads: u32,
        u: &Uni,
        bufs: [Option<&Self::Buf>; 5],
    ) -> Result<(), String> {
        let f = &self.funcs[k.name()];
        let null: u64 = 0;
        let mut b = self.stream.launch_builder(f);
        b.arg(u);
        for s in bufs {
            match s {
                Some(s) => b.arg(s),
                None => b.arg(&null),
            };
        }
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (threads.div_ceil(BLOCK).max(1), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the buffers are sized by `CudaNet::new` for exactly the index ranges the kernels read and write
        unsafe { b.launch(cfg) }
            .map(|_| ())
            .map_err(text(&format!("CUDA launch of {}", k.name())))
    }
}

/// One kernel with its values and buffers (indices into the net's buffer list).
struct Pass {
    kernel: Kernel,
    uni: Uni,
    bufs: [Option<usize>; 5],
    threads: u32,
}

/// The net, its optimizer and every buffer on the device.
pub struct CudaNet<D: Dev> {
    dev: D,
    layers: Vec<Layer>,
    b: usize,
    p: usize,
    bufs: Vec<D::Buf>,
    params: usize,
    input: usize,
    target: usize,
    mask: usize,
    partial: usize,
    forward: Vec<Pass>,
    loss: Pass,
    sum: Pass,
    backward: Vec<Pass>,
    adam: Pass,
    steps: u32,
}

impl CudaNet<Cuda> {
    /// Opens the first CUDA card and uploads the start weights (flat, `convnet::offsets` order).
    pub fn on_card(layers: &[Layer], b: usize, p: usize, start: &[f32]) -> Result<Self, String> {
        Self::new(Cuda::new(0)?, layers, b, p, start)
    }
    /// The card's name.
    pub fn adapter(&self) -> &str {
        &self.dev.name
    }
}

impl<D: Dev> CudaNet<D> {
    pub fn new(
        dev: D,
        layers: &[Layer],
        b: usize,
        p: usize,
        start: &[f32],
    ) -> Result<Self, String> {
        if start.len() != param_count(layers) {
            return Err(format!(
                "{} start weights for a net of {}",
                start.len(),
                param_count(layers)
            ));
        }
        let n_par = param_count(layers);
        let (pp, ln) = (p * p, layers.len());
        let mut bufs: Vec<D::Buf> = Vec::new();
        let mut add = |floats: usize| -> Result<usize, String> {
            bufs.push(dev.alloc(floats)?);
            Ok(bufs.len() - 1)
        };
        let params = add(n_par)?;
        let (grad, mom, vel) = (add(n_par)?, add(n_par)?, add(n_par)?);
        // acts[0] is the input, acts[l + 1] the output of layer l (at that layer's scale); dacts are their gradients
        let act_floats = |l: usize| {
            if l == 0 {
                b * layers[0].cin * pp
            } else {
                let q = side(p, layers[l - 1].scale);
                b * layers[l - 1].cout * q * q
            }
        };
        let mut acts = Vec::new();
        for l in 0..=ln {
            acts.push(add(act_floats(l))?);
        }
        let mut dacts: Vec<Option<usize>> = Vec::new();
        for l in 0..=ln {
            dacts.push(if l > 0 {
                Some(add(act_floats(l))?)
            } else {
                None
            });
        }
        let gathers =
            |i: usize| i > 0 && (layers[i].skip > 0 || layers[i].scale != act_scale(layers, i));
        let mut gathered: Vec<Option<usize>> = Vec::new();
        for (i, l) in layers.iter().enumerate() {
            gathered.push(if gathers(i) {
                let q = side(p, l.scale);
                Some(add(b * l.cin * q * q)?)
            } else {
                None
            });
        }
        let dinp_floats = (1..ln)
            .map(|i| {
                let q = side(p, layers[i].scale);
                b * layers[i].cin * q * q
            })
            .max()
            .unwrap_or(0);
        let dinp = add(dinp_floats)?;
        let co = layers[ln - 1].cout;
        let target = add(b * co * pp)?;
        let mask = add(b * pp)?;
        let elem = add(b * co * pp)?;
        let partial = add(256)?;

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
        let x_buf = |i: usize| gathered[i].unwrap_or(acts[i]);
        let pass = |kernel: Kernel, uni: Uni, bufs: &[usize], threads: usize| {
            let mut slots = [None; 5];
            for (k, s) in bufs.iter().enumerate() {
                slots[k] = Some(*s);
            }
            Pass {
                kernel,
                uni,
                bufs: slots,
                threads: threads as u32,
            }
        };

        let mut forward = Vec::new();
        for l in 0..ln {
            let q = side(p, layers[l].scale);
            if let Some(inp) = gathered[l] {
                let skip_src = if layers[l].skip > 0 {
                    acts[layers[l].skip]
                } else {
                    acts[l]
                };
                let cs = skip_channels(layers, l);
                let cp = layers[l].cin - cs;
                let n = b * layers[l].cin * q * q;
                forward.push(pass(
                    Kernel::Gather,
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
                    &[acts[l], skip_src, inp],
                    n,
                ));
            }
            let n = b * layers[l].cout * q * q;
            forward.push(pass(
                Kernel::Fwd,
                layer_uni(l, n, u32::from(layers[l].relu)),
                &[x_buf(l), params, acts[l + 1]],
                n,
            ));
        }
        let n_out = b * co * pp;
        let dy_out = dacts[ln].expect("output gradient");
        let loss = pass(
            Kernel::Loss,
            Uni {
                b: b as u32,
                p: p as u32,
                cout: co as u32,
                n: n_out as u32,
                ..Default::default()
            },
            &[acts[ln], target, mask, dy_out, elem],
            n_out,
        );
        let sum = pass(
            Kernel::SumPart,
            Uni {
                n: n_out as u32,
                ..Default::default()
            },
            &[elem, partial],
            256,
        );
        let mut backward = Vec::new();
        // a gradient buffer is written (not added to) by the first layer that reaches it
        let mut written = vec![false; ln + 1];
        written[ln] = true;
        for l in (0..ln).rev() {
            let q = side(p, layers[l].scale);
            let dy = dacts[l + 1].expect("gradient");
            if layers[l].relu {
                let n = b * layers[l].cout * q * q;
                backward.push(pass(
                    Kernel::ReluMask,
                    Uni {
                        n: n as u32,
                        ..Default::default()
                    },
                    &[acts[l + 1], dy],
                    n,
                ));
            }
            let nw = layers[l].weights() + layers[l].cout;
            backward.push(pass(
                Kernel::BwdW,
                layer_uni(l, nw, 0),
                &[dy, x_buf(l), grad],
                nw,
            ));
            if l == 0 {
                continue;
            }
            let n = b * layers[l].cin * q * q;
            if gathered[l].is_none() && !written[l] {
                let dx = dacts[l].expect("gradient");
                backward.push(pass(
                    Kernel::BwdIn,
                    layer_uni(l, n, 0),
                    &[dy, params, acts[l], dx],
                    n,
                ));
                written[l] = true;
                continue;
            }
            backward.push(pass(
                Kernel::BwdIn,
                layer_uni(l, n, 0),
                &[dy, params, acts[l], dinp],
                n,
            ));
            let cs = skip_channels(layers, l);
            let cp = layers[l].cin - cs;
            let mut scatter = |dest: usize, from: usize, chans: usize, dest_side: usize| {
                let dn = b * chans * dest_side * dest_side;
                backward.push(pass(
                    Kernel::Scatter,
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
                    &[dinp, dacts[dest].expect("gradient")],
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
            Kernel::Adam,
            Uni {
                n: n_par as u32,
                ..Default::default()
            },
            &[params, grad, mom, vel],
            n_par,
        );
        let input = acts[0];
        let mut net = Self {
            dev,
            layers: layers.to_vec(),
            b,
            p,
            bufs,
            params,
            input,
            target,
            mask,
            partial,
            forward,
            loss,
            sum,
            backward,
            adam,
            steps: 0,
        };
        net.dev
            .upload(&mut net.bufs[params], start)
            .map_err(|e| format!("start weights: {e}"))?;
        Ok(net)
    }

    fn run(&self, p: &Pass) -> Result<(), String> {
        let mut slots: [Option<&D::Buf>; 5] = [None, None, None, None, None];
        for (k, s) in p.bufs.iter().enumerate() {
            slots[k] = s.map(|i| &self.bufs[i]);
        }
        self.dev.launch(p.kernel, p.threads, &p.uni, slots)
    }

    /// One training step on one batch: input (b x cin x p x p), target (b x 3 x p x p), mask (b x p x p). Returns the loss before the update.
    /// The step is waited for (the loss is copied back), so the card never holds more than one.
    pub fn step(
        &mut self,
        data: (&[f32], &[f32], &[f32]),
        kind: Loss,
        lr: f32,
    ) -> Result<f32, String> {
        let (x, t, m) = data;
        self.dev.upload(&mut self.bufs[self.input], x)?;
        self.dev.upload(&mut self.bufs[self.target], t)?;
        self.dev.upload(&mut self.bufs[self.mask], m)?;
        let co = self.layers.last().map_or(3, |l| l.cout);
        let denom = mask_denom_co(m, co);
        self.loss.uni.flag = u32::from(kind == Loss::L2);
        self.loss.uni.f0 = 1.0 / denom;
        self.steps += 1;
        let (c1, c2) = bias_correction(self.steps);
        self.adam.uni.f0 = lr;
        self.adam.uni.f1 = c1;
        self.adam.uni.f2 = c2;
        self.adam.uni.f3 = EPSILON;
        for ps in &self.forward {
            self.run(ps)?;
        }
        self.run(&self.loss)?;
        self.run(&self.sum)?;
        for ps in &self.backward {
            self.run(ps)?;
        }
        self.run(&self.adam)?;
        let parts = self.dev.download(&self.bufs[self.partial])?;
        Ok(parts.iter().sum())
    }

    /// The weights, read back (flat, `convnet::offsets` order).
    pub fn weights(&self) -> Result<Vec<f32>, String> {
        let mut w = self.dev.download(&self.bufs[self.params])?;
        w.truncate(param_count(&self.layers));
        Ok(w)
    }

    /// The batch size and picture side this net was made for.
    pub fn shape(&self) -> (usize, usize) {
        (self.b, self.p)
    }
}
