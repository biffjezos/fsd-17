//! The card trainer lives in `fsd-gputrain` (shared with the compute server); the browser self-test stays here.
use birdseye_core::convnet::{
    backward, forward, loss_and_dy, mask_denom_co, param_count, toy_problem, Adam, Layer, Loss,
};
pub use fsd_gputrain::{GpuNet, Signal};

/// Browser self-test: the same toy problem trained on the card and by the CPU reference (a net of `width` channels with `extra` more hidden
/// layers, like the trainer's sizes); the report says how far apart the losses and the weights are. `Err` when the loss did not fall or
/// the two disagree by more than `tolerance`.
pub async fn self_test(
    steps: usize,
    tolerance: f32,
    width: usize,
    extra: usize,
    unet: bool,
) -> Result<String, String> {
    if unet {
        // the cleaning network's own shape (scales, skip connections, a depth output), on a small picture
        return run_self_test(
            birdseye_core::cleantrain::layers_unet(6),
            2,
            16,
            steps,
            tolerance,
        )
        .await;
    }
    let mut layers = vec![
        Layer {
            cin: 6,
            cout: width,
            relu: true,
            dil: 1,
            scale: 0,
            skip: 0,
        },
        Layer {
            cin: width,
            cout: width,
            relu: true,
            dil: 2, // dilated taps are part of the self-test
            scale: 0,
            skip: 0,
        },
    ];
    layers.extend((0..extra).map(|k| Layer {
        cin: width,
        cout: width,
        relu: true,
        dil: if k % 2 == 0 { 3 } else { 1 },
        scale: 0,
        skip: 0,
    }));
    layers.push(Layer {
        cin: width,
        cout: 3,
        relu: false,
        dil: 1,
        scale: 0,
        skip: 0,
    });
    run_self_test(layers, 4, 16, steps, tolerance).await
}

async fn run_self_test(
    layers: Vec<Layer>,
    b: usize,
    p: usize,
    steps: usize,
    tolerance: f32,
) -> Result<String, String> {
    let (start, x, t, m) = toy_problem(&layers, b, p, 11);
    let gpu = GpuNet::new(&layers, b, p, &start).await?;
    let mut cpu_params = start.clone();
    let mut adam = Adam::new(cpu_params.len());
    let (mut first, mut last_gpu, mut last_cpu) = (0.0, 0.0, 0.0);
    let mut worst_loss: f32 = 0.0;
    let t0 = crate::now();
    let mut gpu_ms = 0.0;
    for s in 0..steps {
        let kind = if s % 2 == 0 { Loss::L1 } else { Loss::L2 };
        let acts = forward(&layers, &cpu_params, &x, b, p);
        let (loss_cpu, dy) = loss_and_dy(
            kind,
            acts.last().expect("a layer"),
            &t,
            &m,
            mask_denom_co(&m, layers.last().map_or(3, |l| l.cout)),
            p,
        );
        let grad = backward(&layers, &cpu_params, &acts, dy, b, p);
        adam.step(&mut cpu_params, &grad, 3e-3);
        let t1 = crate::now();
        let loss_gpu = gpu.step((&x, &t, &m), kind, 3e-3).await?;
        gpu_ms += crate::now() - t1;
        if s == 0 {
            first = loss_gpu;
        }
        worst_loss = worst_loss.max((loss_gpu - loss_cpu).abs() / loss_cpu.abs().max(1e-6));
        (last_gpu, last_cpu) = (loss_gpu, loss_cpu);
    }
    let w = gpu.weights().await?;
    let worst_w = w
        .iter()
        .zip(&cpu_params)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let good = worst_loss < tolerance && worst_w < tolerance && last_gpu < first;
    let report = format!(
        "{} ({} parameters, adapter '{}'): {steps} steps, loss {first:.4} -> {last_gpu:.4} (reference {last_cpu:.4}), worst relative loss gap {worst_loss:.2e}, worst weight gap {worst_w:.2e}; card {:.1} ms per step, whole test {:.1} s",
        if good { "OK" } else { "FAILED" },
        param_count(&layers),
        gpu.adapter,
        gpu_ms / steps.max(1) as f64,
        (crate::now() - t0) / 1000.0,
    );
    if good {
        Ok(report)
    } else {
        Err(report)
    }
}
