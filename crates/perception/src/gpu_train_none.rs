//! The multi-threaded CPU build has no WebGPU: the same names as `gpu_train.rs`, every call says so.
use birdseye_core::convnet::{Layer, Loss};

const NONE: &str = "this build has no WebGPU (it is the multi-threaded CPU build)";

pub struct GpuNet;

impl GpuNet {
    pub async fn new(_: &[Layer], _: usize, _: usize, _: &[f32]) -> Result<Self, String> {
        Err(NONE.into())
    }
    pub async fn step(&self, _: (&[f32], &[f32], &[f32]), _: Loss, _: f32) -> Result<f32, String> {
        Err(NONE.into())
    }
    pub async fn weights(&self) -> Result<Vec<f32>, String> {
        Err(NONE.into())
    }
}

pub async fn self_test(_: usize, _: f32, _: usize, _: usize, _: bool) -> Result<String, String> {
    Err(NONE.into())
}
