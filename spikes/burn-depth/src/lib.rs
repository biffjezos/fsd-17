use burn::tensor::{Bytes, Device, Tensor, TensorData};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
pub mod depth196 { include!(concat!(env!("OUT_DIR"), "/model/metric_indoor_196.rs")); }

fn now() -> f64 { web_sys::window().unwrap().performance().unwrap().now() }
async fn fetch(url: &str) -> Result<Vec<u8>, JsValue> {
    let w = web_sys::window().unwrap();
    let r: web_sys::Response = wasm_bindgen_futures::JsFuture::from(w.fetch_with_str(url)).await?.dyn_into()?;
    let b = wasm_bindgen_futures::JsFuture::from(r.array_buffer()?).await?;
    Ok(js_sys::Uint8Array::new(&b).to_vec())
}
fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// backend = "webgpu" | "cpu".  Everything (fetch, model, compare) happens in Rust.
#[wasm_bindgen]
pub async fn run(backend: String) -> Result<String, JsValue> {
    console_error_panic_hook::set_once();
    let t0 = now();
    let device: Device = if backend == "webgpu" {
        Device::wgpu_options().init_async().await.map_err(|e| JsValue::from_str(&format!("wgpu init: {e:?}")))?
    } else { Device::flex() };
    let weights = fetch("metric_indoor_196.bpk").await?; let x = f32s(&fetch("in.f32").await?); let r = f32s(&fetch("out.f32").await?);
    let t1 = now();
    let model = depth196::Model::from_bytes(Bytes::from_bytes_vec(weights), &device);
    let t2 = now();
    let mut log = String::new();
    for run in 0..3 {
        let ts = now();
        let out = model.forward(Tensor::<4>::from_data(TensorData::new(x.clone(), [1, 3, 196, 196]), &device));
        let y: Vec<f32> = out.into_data_async().await.map_err(|e| JsValue::from_str(&format!("{e:?}")))?.to_vec::<f32>().map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
        let te = now();
        let md = y.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        log += &format!("run {run}: {:.0} ms, max abs diff vs onnxruntime {md:.5}\n", te - ts);
    }
    Ok(format!("backend {backend}: init+fetch {:.0} ms, model load {:.0} ms\n{log}", t1 - t0, t2 - t1))
}
