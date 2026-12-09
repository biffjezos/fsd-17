//! Generates the Rust code of the depth network from its ONNX file (fp32 weights: `tools/prepare_models.sh`) and the
//! burnpack weights file that the page downloads.
use burn_onnx::{LoadStrategy, ModelGen};

fn main() {
    let onnx = "model/metric_outdoor_196.onnx";
    println!("cargo:rerun-if-changed={onnx}");
    if !std::path::Path::new(onnx).exists() {
        panic!("{onnx} is missing: run tools/prepare_models.sh first (it writes the fp32 copy of web/models/metric_outdoor_196.onnx)");
    }
    ModelGen::new()
        .input(onnx)
        .out_dir("model/")
        .load_strategy(LoadStrategy::Bytes)
        .run_from_script();
}
