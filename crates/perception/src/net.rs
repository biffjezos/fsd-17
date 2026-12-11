//! A network of the page: an ONNX file (`fsd_nn`), planned for one input size, run by the CPU operators or on the graphics card
//! (`gpu_nn`). Depth and segmentation both use it. The choice of the backend is the user's (setting Compute) and is never changed here:
//! a card that cannot be started is an error, not a reason to run on the CPU.
use crate::*;
use fsd_nn::onnx::Model;
use fsd_nn::plan::Plan;
use std::sync::Arc;

enum Engine {
    Cpu(Arc<Plan>),
    #[cfg(feature = "gpu")]
    Gpu(gpu_nn::GpuRunner),
}

pub(crate) struct Net {
    engine: Engine,
}

#[cfg(feature = "gpu")]
thread_local! {
    /// The graphics card, started once per page and shared by every network.
    static CARD: RefCell<Option<Arc<gpu_nn::Gpu>>> = const { RefCell::new(None) };
}

/// The started graphics card (the first caller starts it).
#[cfg(feature = "gpu")]
pub(crate) async fn card() -> Result<Arc<gpu_nn::Gpu>, JsValue> {
    if let Some(c) = CARD.with(|c| c.borrow().clone()) {
        return Ok(c);
    }
    let g = Arc::new(
        gpu_nn::Gpu::start()
            .await
            .map_err(|e| JsValue::from_str(&format!("WebGPU could not start: {e}")))?,
    );
    CARD.with(|c| *c.borrow_mut() = Some(g.clone()));
    Ok(g)
}

/// The ONNX file `name` from the page's package directory (kept in this browser, see `fetch_weights`), parsed.
pub(crate) async fn fetch_model(name: &str) -> Result<Arc<Model>, JsValue> {
    let bytes = fetch_weights(&format!("pkg-perception/{name}")).await?;
    // let the page repaint before the long, blocking step
    sleep(30).await;
    Model::from_bytes(&bytes)
        .map(Arc::new)
        .map_err(|e| JsValue::from_str(&format!("{name}: {e}")))
}

/// Plans a model for an input shape. The planner computes the constant parts of the graph with the same operators the network runs, and in
/// the threaded build those split their work over the pool, which the page's own thread must not wait for: there the plan is made on a pool
/// thread.
pub(crate) async fn plan(
    model: Arc<Model>,
    shape: Vec<usize>,
    own_weights: bool,
) -> Result<Plan, JsValue> {
    let make = move || match Arc::try_unwrap(model) {
        Ok(m) if own_weights => Plan::from_model(m, &shape),
        Ok(m) => Plan::new(&m, &shape),
        Err(shared) => Plan::new(&shared, &shape),
    };
    #[cfg(feature = "threads")]
    let planned = off_main(make).await;
    #[cfg(not(feature = "threads"))]
    let planned = make();
    planned.map_err(|e| JsValue::from_str(&e))
}

impl Net {
    /// Builds the network for the chosen backend: on the card the weights are uploaded and the CPU copy is dropped.
    pub(crate) async fn new(plan: Plan, gpu: bool) -> Result<Arc<Net>, JsValue> {
        let engine = if gpu {
            #[cfg(feature = "gpu")]
            {
                let card = card().await?;
                let r = gpu_nn::GpuRunner::new(card.clone(), &plan).map_err(|e| {
                    JsValue::from_str(&card.explain(format!("WebGPU network: {e}")))
                })?;
                Engine::Gpu(r)
            }
            #[cfg(not(feature = "gpu"))]
            return Err(JsValue::from_str(
                "this build has no WebGPU (it is the multi-threaded CPU build)",
            ));
        } else {
            Engine::Cpu(Arc::new(plan))
        };
        Ok(Arc::new(Net { engine }))
    }

    /// One forward pass on a flat NCHW input. In the threaded build the CPU pass runs on a pool thread, the page goes on meanwhile.
    pub(crate) async fn run(self: &Arc<Self>, input: Vec<f32>) -> Result<Vec<f32>, JsValue> {
        match &self.engine {
            Engine::Cpu(plan) => {
                #[cfg(feature = "threads")]
                {
                    let p = plan.clone();
                    off_main(move || p.run(&input).and_then(|t| t.into_floats()))
                        .await
                        .map_err(|e| JsValue::from_str(&e))
                }
                #[cfg(not(feature = "threads"))]
                {
                    plan.run(&input)
                        .and_then(|t| t.into_floats())
                        .map_err(|e| JsValue::from_str(&e))
                }
            }
            #[cfg(feature = "gpu")]
            Engine::Gpu(r) => r.run(&input).await.map_err(|e| JsValue::from_str(&e)),
        }
    }
}
