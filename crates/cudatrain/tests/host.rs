//! The kernels (kernels.cu) and the order of the passes, run on the CPU: the CUDA C is compiled with `c++` behind a small prelude that
//! gives it the thread and block variables, and driven by the same `CudaNet` that drives a card. Each training step is compared with
//! `birdseye_core::convnet::train_step` (the reference the Vulkan kernels are checked against too).
//!
//! Limits written before the first run: the loss of every step within 1e-4 (relative) of the reference, and after the last step the
//! largest weight difference within 2e-4 of the largest weight.
use birdseye_core::cleantrain::layers_unet;
use birdseye_core::convnet::{self, toy_problem, Adam, Layer, Loss};
use fsd_cudatrain::{kernel_source, CudaNet, Dev, Kernel, Uni, BLOCK};
use std::cell::UnsafeCell;
use std::path::PathBuf;

type Launch =
    unsafe extern "C" fn(i32, u32, u32, Uni, *mut f32, *mut f32, *mut f32, *mut f32, *mut f32);

struct Host {
    run: Launch,
}

/// The two tests run on two threads of one process: the library is built and loaded once, and its thread variables are per thread.
static LIB: std::sync::OnceLock<(libloading::Library, Launch)> = std::sync::OnceLock::new();

struct HostBuf(UnsafeCell<Vec<f32>>);

fn build_host() -> Host {
    let (_, run) = LIB.get_or_init(compile_host);
    Host { run: *run }
}

fn compile_host() -> (libloading::Library, Launch) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cuda-host");
    std::fs::create_dir_all(&dir).unwrap();
    let mut cases = String::new();
    for (i, k) in Kernel::ALL.iter().enumerate() {
        cases += &format!("case {i}: {}(u,A,B,C,D,E); break;\n", k.name());
    }
    let src = format!(
        "#include <math.h>\n\
         struct dim3_ {{ unsigned x, y, z; }};\n\
         static thread_local dim3_ blockIdx, blockDim, threadIdx;\n\
         #define __global__\n#define __device__\n\
         {}\n\
         extern \"C\" void run_kernel(int which, unsigned grid, unsigned block, U u, float* A, float* B, float* C, float* D, float* E) {{\n\
           blockDim.x = block;\n\
           for (unsigned bi = 0; bi < grid; bi++) for (unsigned ti = 0; ti < block; ti++) {{\n\
             blockIdx.x = bi; threadIdx.x = ti;\n\
             switch (which) {{ {cases} }}\n\
           }}\n\
         }}\n",
        kernel_source()
    );
    let cpp = dir.join("kernels_host.cpp");
    let so = dir.join("kernels_host.so");
    std::fs::write(&cpp, src).unwrap();
    let out = std::process::Command::new("c++")
        .args([
            "-O2",
            "-shared",
            "-fPIC",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-o",
        ])
        .arg(&so)
        .arg(&cpp)
        .output()
        .expect("c++ is needed for this test");
    assert!(
        out.status.success(),
        "the kernels do not compile as C++: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // SAFETY: the library is the one just built from kernels.cu
    unsafe {
        let lib = libloading::Library::new(&so).unwrap();
        let run: Launch = *lib.get::<Launch>(b"run_kernel").unwrap();
        (lib, run)
    }
}

impl Dev for Host {
    type Buf = HostBuf;
    fn alloc(&self, floats: usize) -> Result<HostBuf, String> {
        Ok(HostBuf(UnsafeCell::new(vec![0.0; floats.max(1)])))
    }
    fn upload(&self, buf: &mut HostBuf, data: &[f32]) -> Result<(), String> {
        let v = buf.0.get_mut();
        if data.len() > v.len() {
            return Err(format!(
                "{} floats into a buffer of {}",
                data.len(),
                v.len()
            ));
        }
        v[..data.len()].copy_from_slice(data);
        Ok(())
    }
    fn download(&self, buf: &HostBuf) -> Result<Vec<f32>, String> {
        // SAFETY: nothing runs while it is read
        Ok(unsafe { (*buf.0.get()).clone() })
    }
    fn launch(
        &self,
        k: Kernel,
        threads: u32,
        u: &Uni,
        bufs: [Option<&HostBuf>; 5],
    ) -> Result<(), String> {
        let p = |b: Option<&HostBuf>| match b {
            // SAFETY: the pointer is used only inside this call
            Some(b) => unsafe { (*b.0.get()).as_mut_ptr() },
            None => std::ptr::null_mut(),
        };
        let which = Kernel::ALL.iter().position(|x| *x == k).unwrap() as i32;
        // SAFETY: the buffers are sized by `CudaNet::new` for the ranges the kernels touch
        unsafe {
            (self.run)(
                which,
                threads.div_ceil(BLOCK).max(1),
                BLOCK,
                *u,
                p(bufs[0]),
                p(bufs[1]),
                p(bufs[2]),
                p(bufs[3]),
                p(bufs[4]),
            )
        };
        Ok(())
    }
}

fn compare(layers: &[Layer], b: usize, p: usize, steps: u32, kind: Loss, what: &str) {
    let host = build_host();
    let (start, x, t, m) = toy_problem(layers, b, p, 7);
    let mut net = CudaNet::new(host, layers, b, p, &start).expect("net");
    let mut params = start.clone();
    let mut adam = Adam::new(params.len());
    let mut worst_loss = 0.0f32;
    for s in 0..steps {
        let want = convnet::train_step(
            layers,
            &mut params,
            &mut adam,
            (&x, &t, &m),
            kind,
            1e-3,
            b,
            p,
        );
        let got = net.step((&x, &t, &m), kind, 1e-3).expect("step");
        let rel = (got - want).abs() / want.abs().max(1e-6);
        worst_loss = worst_loss.max(rel);
        println!("{what} step {s}: reference {want:.6} kernels {got:.6} (relative {rel:.2e})");
        assert!(
            rel < 1e-4,
            "{what}: the loss of step {s} differs: {got} against {want}"
        );
    }
    let w = net.weights().unwrap();
    let scale = params.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let worst_w = w
        .iter()
        .zip(&params)
        .fold(0.0f32, |a, (g, r)| a.max((g - r).abs()));
    println!(
        "{what}: worst loss gap {worst_loss:.2e}, worst weight gap {worst_w:.2e} of {scale:.3}"
    );
    assert!(
        worst_w <= 2e-4 * scale,
        "{what}: the weights differ by {worst_w}"
    );
}

fn conv(cin: usize, cout: usize, relu: bool, dil: usize) -> Layer {
    Layer {
        cin,
        cout,
        relu,
        dil,
        scale: 0,
        skip: 0,
    }
}

#[test]
fn plain_stack_with_dilation_matches_the_reference() {
    let layers = [
        conv(5, 8, true, 1),
        conv(8, 8, true, 2),
        conv(8, 3, false, 1),
    ];
    compare(&layers, 2, 16, 4, Loss::L1, "plain L1");
    compare(&layers, 2, 16, 4, Loss::L2, "plain L2");
}

#[test]
fn unet_with_scales_and_skips_matches_the_reference() {
    let layers = layers_unet(14);
    compare(&layers, 2, 16, 3, Loss::L2, "u-net L2");
    compare(&layers, 2, 16, 3, Loss::L1, "u-net L1");
}
