use burn_onnx::{LoadStrategy, ModelGen};
fn main() {
    ModelGen::new().input("src/model/metric_indoor_196.onnx").out_dir("model/").load_strategy(LoadStrategy::Bytes).run_from_script();
}
