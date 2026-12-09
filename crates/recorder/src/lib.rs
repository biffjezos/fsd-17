//! Ride recorder: camera video + IMU + GPS + frame timestamps on one clock, saved as a video file and a JSON Lines log
//! (`birdseye_core::log`). All behaviour is Rust; the page only holds static markup (see `web/index.html`).

mod app;
mod util;

use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn main() {
    console_error_panic_hook::set_once();
    app::mount();
}
