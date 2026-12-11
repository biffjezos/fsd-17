//! `nn_run <model.onnx> <input.f32> <n,c,h,w> <output.f32>`: runs a network on the CPU (a measuring tool for the tests against onnxruntime).
use fsd_nn::{onnx::Model, plan::Plan};
use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 5 {
        return Err("usage: nn_run <model.onnx> <input.f32> <n,c,h,w> <output.f32>".into());
    }
    let bytes = std::fs::read(&a[1]).map_err(|e| e.to_string())?;
    let shape: Vec<usize> = a[3]
        .split(',')
        .map(|v| v.parse().map_err(|_| "bad shape".to_string()))
        .collect::<Result<_, _>>()?;
    let raw = std::fs::read(&a[2]).map_err(|e| e.to_string())?;
    let input: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let t = Instant::now();
    let model = Model::from_bytes(&bytes)?;
    let plan = Plan::new(&model, &shape)?;
    eprintln!(
        "planned in {:?}: {} steps, {} weights, {:.2} GMAC",
        t.elapsed(),
        plan.steps.len(),
        plan.consts.len(),
        plan.work() / 1e9
    );
    let t = Instant::now();
    let out = plan.run(&input)?;
    eprintln!("ran in {:?}, output {:?}", t.elapsed(), out.shape);
    let bytes: Vec<u8> = out.f()?.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[4], bytes).map_err(|e| e.to_string())
}
