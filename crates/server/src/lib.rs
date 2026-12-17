//! The compute server: the app's depth and segmentation networks behind a token, on the CPU or on a card.
pub mod auth;
pub mod backend;
pub mod catalogue;
pub mod http;
pub mod models;
pub mod onnx_export;
#[cfg(feature = "ort")]
pub mod ort_backend;
pub mod own;
pub mod service;
pub mod trainer;
