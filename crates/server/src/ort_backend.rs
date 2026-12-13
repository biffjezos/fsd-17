//! ONNX Runtime, loaded from a shared library at run time (`ORT_DYLIB_PATH`), with the execution providers the setting names.
//! This one backend is what makes a card of any maker a setting instead of code: CUDA and TensorRT (NVIDIA), ROCm and MIGraphX (AMD),
//! OpenVINO (Intel), DirectML (any card on Windows), CoreML (Apple). Which of them works depends on the ONNX Runtime build that is
//! installed, so every provider is checked at start and again when each network is built.
//!
//! `FSD_BACKEND=ort:cuda`, `ort:tensorrt,cuda`: a provider that does not start is an error, never a reason to go on with another one or
//! with the CPU. The list is an ORDER inside ONE session (ONNX Runtime gives each operator to the first provider that has it).
//! ONNX Runtime's own CPU code is never used for an operator the providers do not have (an error that names it instead), unless `cpu`
//! itself is in the list. There is no setting to allow it: no fallbacks.
use crate::backend::{Backend, NetSpec, Output, Runner};
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::value::Tensor;
use std::sync::Mutex;

pub const PROVIDERS: [&str; 8] = [
    "cuda", "tensorrt", "rocm", "migraphx", "openvino", "directml", "coreml", "cpu",
];

fn available(name: &str) -> Result<bool, String> {
    let r = match name {
        "cuda" => ep::CUDA::is_available(),
        "tensorrt" => ep::TensorRT::is_available(),
        "rocm" => ep::ROCm::is_available(),
        "migraphx" => ep::MIGraphX::is_available(),
        "openvino" => ep::OpenVINO::is_available(),
        "directml" => ep::DirectML::is_available(),
        "coreml" => ep::CoreML::is_available(),
        "cpu" => ep::CPU::is_available(),
        other => return Err(unknown(other)),
    };
    r.map_err(|e| format!("ONNX Runtime could not say whether {name} is there: {e}"))
}

fn dispatch(name: &str) -> Result<ep::ExecutionProviderDispatch, String> {
    // every provider is registered with `error_on_failure`: ONNX Runtime's own habit is to log a warning and go on without it
    Ok(match name {
        "cuda" => ep::CUDA::default().build().error_on_failure(),
        "tensorrt" => ep::TensorRT::default().build().error_on_failure(),
        "rocm" => ep::ROCm::default().build().error_on_failure(),
        "migraphx" => ep::MIGraphX::default().build().error_on_failure(),
        "openvino" => ep::OpenVINO::default().build().error_on_failure(),
        "directml" => ep::DirectML::default().build().error_on_failure(),
        "coreml" => ep::CoreML::default().build().error_on_failure(),
        "cpu" => ep::CPU::default().build().error_on_failure(),
        other => return Err(unknown(other)),
    })
}

fn unknown(name: &str) -> String {
    format!(
        "'{name}' is not an execution provider this build knows (it knows: {})",
        PROVIDERS.join(", ")
    )
}

/// A card provider may not hand operators to ONNX Runtime's CPU code; only a list that names `cpu` on purpose may run there.
fn forbids_cpu_code(providers: &[String]) -> bool {
    !providers.iter().any(|p| p == "cpu")
}

pub struct OrtBackend {
    providers: Vec<String>,
    library: String,
    _env: ort::environment::Environment,
}

impl OrtBackend {
    pub fn start(providers: &str) -> Result<Self, String> {
        let providers: Vec<String> = providers
            .split(',')
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        if providers.is_empty() {
            return Err(format!(
                "FSD_BACKEND=ort: needs at least one provider ({})",
                PROVIDERS.join(", ")
            ));
        }
        for p in &providers {
            if !PROVIDERS.contains(&p.as_str()) {
                return Err(unknown(p));
            }
        }
        let library = std::env::var("ORT_DYLIB_PATH").map_err(|_| {
            "ORT_DYLIB_PATH is not set: it must name the ONNX Runtime library file (libonnxruntime.so, or the GPU build for a card)"
                .to_string()
        })?;
        let env = ort::init_from(&library)
            .map_err(|e| format!("ONNX Runtime could not be loaded from {library}: {e}"))?
            .with_name("fsd-server")
            .build()
            .map_err(|e| format!("ONNX Runtime did not start: {e}"))?;
        for p in &providers {
            if !available(p)? {
                return Err(format!(
                    "the ONNX Runtime at {library} was not built with the {p} provider (a GPU build of ONNX Runtime is needed, matching the machine's CUDA / ROCm / OpenVINO)"
                ));
            }
        }
        Ok(Self {
            providers,
            library,
            _env: env,
        })
    }
}

struct OrtRunner {
    session: Mutex<Session>,
    shape: Vec<i64>,
}

impl Runner for OrtRunner {
    fn run(&self, input: &[f32]) -> Result<Output, String> {
        let t = Tensor::from_array((self.shape.clone(), input.to_vec()))
            .map_err(|e| format!("the input could not be made: {e}"))?;
        let mut s = self.session.lock().map_err(|_| {
            "a run of this network panicked before; the server must be restarted".to_string()
        })?;
        let out = s
            .run(ort::inputs![t])
            .map_err(|e| format!("ONNX Runtime: {e}"))?;
        let (shape, data) = out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("the answer is not float32: {e}"))?;
        Ok(Output {
            shape: shape.iter().map(|&d| d as usize).collect(),
            data: data.to_vec(),
        })
    }
}

impl Backend for OrtBackend {
    fn id(&self) -> String {
        format!("ort:{}", self.providers.join(","))
    }
    fn describe(&self) -> String {
        format!(
            "ONNX Runtime from {} with providers {}{}",
            self.library,
            self.providers.join(", "),
            if forbids_cpu_code(&self.providers) {
                " (no operator on ONNX Runtime's CPU code)"
            } else {
                ""
            }
        )
    }
    fn prepare(&self, spec: &NetSpec) -> Result<Box<dyn Runner>, String> {
        let onnx = crate::onnx_export::with_weights(&spec.graph, spec.weights.as_deref())?;
        let eps = self
            .providers
            .iter()
            .map(|p| dispatch(p))
            .collect::<Result<Vec<_>, _>>()?;
        let mut b = Session::builder(&self._env)
            .map_err(|e| e.to_string())?
            .with_execution_providers(eps)
            .map_err(|e| format!("a provider could not be registered for {}: {e}", spec.key))?;
        if forbids_cpu_code(&self.providers) {
            b = b
                .with_config_entry("session.disable_cpu_ep_fallback", "1")
                .map_err(|e| e.to_string())?;
        }
        let session = b
            .commit_from_memory(&onnx)
            .map_err(|e| format!("{} could not be built: {e}", spec.key))?;
        Ok(Box::new(OrtRunner {
            session: Mutex::new(session),
            shape: spec.input_shape.iter().map(|&d| d as i64).collect(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::forbids_cpu_code;

    #[test]
    fn cpu_code_is_forbidden_unless_cpu_is_asked_for() {
        let l = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(forbids_cpu_code(&l(&["cuda"])));
        assert!(forbids_cpu_code(&l(&["tensorrt", "cuda"])));
        assert!(!forbids_cpu_code(&l(&["cpu"])));
        assert!(!forbids_cpu_code(&l(&["cuda", "cpu"])));
    }
}
