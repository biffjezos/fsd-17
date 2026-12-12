//! The app's own network engine (`fsd-nn`) on the CPU: the reference every other backend is compared with, and the only backend that needs
//! nothing installed on the machine.
use crate::backend::{Backend, NetSpec, Output, Runner};
use fsd_nn::{onnx::Model, plan::Plan};

pub struct Own;

struct OwnRunner {
    plan: Plan,
}

impl Runner for OwnRunner {
    fn run(&self, input: &[f32]) -> Result<Output, String> {
        let t = self.plan.run(input)?;
        Ok(Output {
            shape: t.shape.clone(),
            data: t.into_floats()?,
        })
    }
}

impl Backend for Own {
    fn id(&self) -> String {
        "own".into()
    }
    fn describe(&self) -> String {
        format!(
            "the app's own engine on the CPU ({} threads)",
            std::thread::available_parallelism().map_or(1, usize::from)
        )
    }
    fn prepare(&self, spec: &NetSpec) -> Result<Box<dyn Runner>, String> {
        let model = Model::from_parts(&spec.graph, spec.weights.as_deref())?;
        let plan = Plan::new(&model, &spec.input_shape)?;
        Ok(Box::new(OwnRunner { plan }))
    }
}
