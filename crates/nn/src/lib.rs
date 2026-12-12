//! A small ONNX executor for the app's networks (Depth Anything V2 and SegFormer): the file format, the planner that folds everything that
//! does not depend on the picture, and the CPU reference operators. No dependencies.
pub mod gemm;
pub mod onnx;
pub mod ops;
pub mod plan;
pub mod safetensors;
pub mod tensor;
