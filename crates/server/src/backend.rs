//! What a card (or the CPU) has to be able to do, and nothing else: build a runner for one network at one input size, and run it.
//! Everything above this file (the HTTP server, the model catalogue, the answer format) does not know which card runs the work.
//!
//! A new kind of card is ONE new `Backend`: implement the two traits, add one line in `open`. The rules every backend follows:
//!  * it is chosen by the setting `FSD_BACKEND` and by nothing else; when it cannot start, the server does not start (no other backend
//!    takes over, and no backend quietly runs on the CPU when the card it was asked for is missing);
//!  * a network that cannot be built is an error text with the reason, never a silent change of the network or its size.

/// One network at one input size, as files: the graph, the weights it needs (a safetensors checkpoint) and the shape of its input.
pub struct NetSpec {
    /// short name for messages and the cache (`depth-outdoor-small-266`)
    pub key: String,
    /// the bytes of the `.onnx` file
    pub graph: Vec<u8>,
    /// the checkpoint the graph takes its weights from (`fsd.weights` in the graph), when it needs one
    pub weights: Option<Vec<u8>>,
    /// NCHW
    pub input_shape: Vec<usize>,
}

/// What a network answers: a shape and its floats.
pub struct Output {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// A network ready to run on the backend that built it.
pub trait Runner: Send + Sync {
    /// Runs one picture (planar RGB, normalised, `input_shape` values).
    fn run(&self, input: &[f32]) -> Result<Output, String>;
}

pub trait Backend: Send + Sync {
    /// The setting that chose it (`own`, `ort:cuda`).
    fn id(&self) -> String;
    /// One line for the info page: what runs, with versions and devices as far as the backend can say.
    fn describe(&self) -> String;
    fn prepare(&self, spec: &NetSpec) -> Result<Box<dyn Runner>, String>;
}

/// The backends this build knows, for the error text when `FSD_BACKEND` names none of them.
pub fn known() -> String {
    let mut k = vec!["own (the app's own CPU engine)".to_string()];
    #[cfg(feature = "ort")]
    k.push(format!(
        "ort:<provider>[,<provider>...] with providers from: {}",
        crate::ort_backend::PROVIDERS.join(", ")
    ));
    k.join("; ")
}

/// Starts the backend `setting` names. An unknown name, a missing library or a card that does not answer is an error.
pub fn open(setting: &str) -> Result<Box<dyn Backend>, String> {
    let setting = setting.trim();
    if setting == "own" {
        return Ok(Box::new(crate::own::Own));
    }
    #[cfg(feature = "ort")]
    if let Some(eps) = setting.strip_prefix("ort:") {
        return crate::ort_backend::OrtBackend::start(eps).map(|b| Box::new(b) as Box<dyn Backend>);
    }
    Err(format!(
        "FSD_BACKEND is '{setting}', this build knows: {}",
        known()
    ))
}
