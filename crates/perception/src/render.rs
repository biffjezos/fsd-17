//! Render view: for now only the empty stage, a perspective ground grid seen from a virtual camera behind and above the rider,
//! with the rider's own marker. The learned overhead renderer (plan step 5) will draw the scene on this ground.

use crate::{doc, el, set_class, win};
use std::cell::Cell;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

/// Virtual camera: height above the ground (m), distance behind the rider (m), tilt down from the horizon (degrees).
const HEIGHT: f64 = 9.0;
const BEHIND: f64 = 5.0;
const TILT_DEG: f64 = 52.0;

pub fn init() {
    let c = Closure::<dyn FnMut()>::new(|| {
        if ON.with(Cell::get) {
            redraw();
        }
    });
    let _ = win().add_event_listener_with_callback("resize", c.as_ref().unchecked_ref());
    c.forget();
}

pub fn show(on: bool) {
    ON.with(|o| o.set(on));
    set_class("stage", "render-on", on);
    if on {
        redraw();
    }
}

/// Ground point (x to the right, z forward, metres) to the screen (x, y, depth), or None when it is behind the camera.
fn project(x: f64, z: f64, f: f64, cx: f64, cy: f64) -> Option<(f64, f64, f64)> {
    let t = TILT_DEG.to_radians();
    let (rx, ry, rz) = (x, -HEIGHT, z + BEHIND);
    // camera axes: right = (1,0,0), up = (0, cos t, sin t), forward = (0, -sin t, cos t)
    let up = ry * t.cos() + rz * t.sin();
    let fwd = -ry * t.sin() + rz * t.cos();
    (fwd > 0.3).then(|| (cx + f * rx / fwd, cy - f * up / fwd, fwd))
}

fn line(
    ctx: &CanvasRenderingContext2d,
    a: (f64, f64, f64),
    b: (f64, f64, f64),
    major: bool,
    accent: bool,
) {
    let depth = (a.2 + b.2) / 2.0;
    let fade = 1.0 / (1.0 + depth / 28.0);
    let alpha = (if major { 0.5 } else { 0.2 }) * fade;
    let col = if accent {
        format!("rgba(120,160,255,{:.3})", alpha * 1.6)
    } else {
        format!("rgba(150,175,215,{alpha:.3})")
    };
    ctx.set_stroke_style_str(&col);
    ctx.set_line_width(if major { 1.6 } else { 1.0 });
    ctx.begin_path();
    ctx.move_to(a.0, a.1);
    ctx.line_to(b.0, b.1);
    ctx.stroke();
}

pub fn redraw() {
    let cv: HtmlCanvasElement = el("fsd-render");
    let dpr = win().device_pixel_ratio().min(2.0);
    let root = doc().document_element();
    let w = (root.as_ref().map_or(0, |e| e.client_width()) as f64 * dpr).max(1.0);
    let h = (root.as_ref().map_or(0, |e| e.client_height()) as f64 * dpr).max(1.0);
    cv.set_width(w as u32);
    cv.set_height(h as u32);
    let Some(ctx) = cv
        .get_context("2d")
        .ok()
        .flatten()
        .and_then(|c| c.dyn_into::<CanvasRenderingContext2d>().ok())
    else {
        return;
    };
    // backdrop
    let bg = ctx.create_linear_gradient(0.0, 0.0, 0.0, h);
    let _ = bg.add_color_stop(0.0, "#0a1020");
    let _ = bg.add_color_stop(0.55, "#070a12");
    let _ = bg.add_color_stop(1.0, "#04060a");
    ctx.set_fill_style_canvas_gradient(&bg);
    ctx.fill_rect(0.0, 0.0, w, h);
    // focal length in pixels: the grid fills the width of a portrait screen and the height of a landscape one
    let f = 0.9 * w.min(h * 1.3);
    let (cx, cy) = (w / 2.0, h * 0.4);
    let (x_max, z_min, z_max) = (16.0, -BEHIND + 0.5, 70.0);
    // lines along the direction of travel (constant x)
    for k in -(x_max as i32)..=(x_max as i32) {
        let x = k as f64;
        if let (Some(a), Some(b)) = (project(x, z_min, f, cx, cy), project(x, z_max, f, cx, cy)) {
            line(&ctx, a, b, k % 5 == 0, k == 0);
        }
    }
    // lines across (constant z)
    let mut z = z_min.ceil();
    while z <= z_max {
        if let (Some(a), Some(b)) = (project(-x_max, z, f, cx, cy), project(x_max, z, f, cx, cy)) {
            line(&ctx, a, b, (z as i32) % 5 == 0, false);
        }
        z += 1.0;
    }
    // the rider: a small arrowhead on the ground at the origin, pointing forward
    let pts = [
        project(0.0, 1.6, f, cx, cy),
        project(0.55, -0.7, f, cx, cy),
        project(0.0, -0.2, f, cx, cy),
        project(-0.55, -0.7, f, cx, cy),
    ];
    if let [Some(t), Some(r), Some(m), Some(l)] = pts {
        ctx.set_fill_style_str("rgba(90,140,255,.95)");
        ctx.set_shadow_color("rgba(90,140,255,.8)");
        ctx.set_shadow_blur(18.0 * dpr);
        ctx.begin_path();
        ctx.move_to(t.0, t.1);
        ctx.line_to(r.0, r.1);
        ctx.line_to(m.0, m.1);
        ctx.line_to(l.0, l.1);
        ctx.close_path();
        ctx.fill();
        ctx.set_shadow_blur(0.0);
    }
}
