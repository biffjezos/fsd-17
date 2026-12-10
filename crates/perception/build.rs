//! Generates the Rust code of the networks from their ONNX files (`tools/prepare_models.sh`) and the burnpack weights
//! files that the page downloads: the depth network, and the segmentation network in four fixed input sizes.
use burn_onnx::{LoadStrategy, ModelGen};

const MODELS: [&str; 8] = [
    "metric_outdoor_196",
    "metric_outdoor_266",
    "metric_indoor_196",
    "metric_indoor_266",
    "seg_cs_192x384",
    "seg_cs_384x192",
    "seg_cs_384x768",
    "seg_cs_768x384",
];

fn main() {
    for name in MODELS {
        let onnx = format!("model/{name}.onnx");
        println!("cargo:rerun-if-changed={onnx}");
        if !std::path::Path::new(&onnx).exists() {
            panic!("{onnx} is missing: run tools/prepare_models.sh first");
        }
        ModelGen::new()
            .input(&onnx)
            .out_dir("model/")
            .load_strategy(LoadStrategy::Bytes)
            .run_from_script();
    }
}
