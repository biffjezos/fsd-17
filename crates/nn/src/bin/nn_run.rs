//! `nn_run <model.onnx> <input.f32> <n,c,h,w> <output.f32> [weights.safetensors]`: runs a network on the CPU (a measuring tool for the tests against onnxruntime).
use fsd_nn::{onnx::Model, plan::Plan};
use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 5 && a.len() != 6 {
        return Err(
            "usage: nn_run <model.onnx> <input.f32> <n,c,h,w> <output.f32> [weights.safetensors]"
                .into(),
        );
    }
    let bytes = std::fs::read(&a[1]).map_err(|e| e.to_string())?;
    let shape: Vec<usize> = a[3]
        .split(',')
        .map(|v| v.parse().map_err(|_| "bad shape".to_string()))
        .collect::<Result<_, _>>()?;
    let raw = std::fs::read(&a[2]).map_err(|e| e.to_string())?;
    let input: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let t = Instant::now();
    let mut model = Model::from_bytes(&bytes)?;
    if let Some(w) = a.get(5) {
        let wb = std::fs::read(w).map_err(|e| e.to_string())?;
        let n = model.link_weights(&fsd_nn::safetensors::Safetensors::parse(&wb)?)?;
        eprintln!("{n} tensors from {w}");
    }
    let plan = Plan::new(&model, &shape)?;
    eprintln!(
        "planned in {:?}: {} steps, {} weights, {:.2} GMAC",
        t.elapsed(),
        plan.steps.len(),
        plan.consts.len(),
        plan.work() / 1e9
    );
    if std::env::var("OPS").is_ok() {
        for (k, (n, w)) in plan.work_by_op() {
            eprintln!("{k:>14} {n:4} steps {:8.1} MMAC", w / 1e6);
        }
    }
    let t = Instant::now();
    let mut per_op: std::collections::BTreeMap<String, f64> = Default::default();
    let mut each: Vec<(f64, String)> = vec![];
    let start = Instant::now();
    let out = plan.run_timed(&input, &|| start.elapsed().as_secs_f64(), &mut |s, sec| {
        *per_op.entry(s.op_name()).or_default() += sec;
        each.push((sec, format!("{:?} -> {:?}", s.op, s.out_shape)));
    })?;
    if std::env::var("TOP").is_ok() {
        each.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (t, d) in each.iter().take(14) {
            eprintln!(
                "{:7.1} ms  {}",
                t * 1e3,
                d.chars().take(150).collect::<String>()
            );
        }
    }
    if std::env::var("OPS").is_ok() {
        for (k, v) in &per_op {
            eprintln!("{k:>14} {:7.1} ms", v * 1e3);
        }
    }
    eprintln!("ran in {:?}, output {:?}", t.elapsed(), out.shape);
    let bytes: Vec<u8> = out.f()?.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[4], bytes).map_err(|e| e.to_string())
}
