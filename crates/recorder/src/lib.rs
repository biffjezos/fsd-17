//! Ride recorder: camera video + IMU + GPS + frame timestamps on one clock, saved as a video file and a JSON Lines log
//! (`birdseye_core::log`). All behaviour is Rust; the page only holds static markup (see `web/index.html`).

mod app;
mod replay;
mod tests_page;
mod util;

use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn main() {
    console_error_panic_hook::set_once();
    // one wasm module serves both pages; the markup decides which one is mounted
    if util::doc().get_element_by_id("start").is_some() {
        app::mount();
    } else if util::doc().get_element_by_id("rv-go").is_some() {
        replay::mount();
    } else if util::doc().get_element_by_id("tl-list").is_some() {
        tests_page::mount();
    }
}
