//! Render view. While the camera is live it shows the rolling top-down memory (`birdseye_core::grid`, plan step 4) built from the depth
//! network, the segmentation network and the camera pose of the Motion tracker: rider-up, the ground and what stands on it coloured by class,
//! unseen places dark, old places faded. Without data it shows the empty stage, a perspective ground grid with the rider's marker.
//! The learned overhead renderer (plan step 5) will replace this plain drawing.

use crate::{doc, el, set_class, win};
use birdseye_core::ego::{Depth, M3, V3};
use birdseye_core::grid::{Grid, DYNAMIC};
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

/// Memory: 160 x 160 cells of 0.25 m, a 40 m window around the rider.
const CELLS: usize = 160;
const CELL_M: f32 = 0.25;
/// Metres shown to each side of the rider.
const RANGE_M: f32 = 14.0;

struct Memory {
    grid: Grid,
    pos: V3,
    yaw_deg: f64,
    integrations: u32,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static MEM: RefCell<Option<Memory>> = const { RefCell::new(None) };
    static IMG: RefCell<Option<(HtmlCanvasElement, CanvasRenderingContext2d)>> = const { RefCell::new(None) };
}

/// A new, empty memory (Live starts).
pub fn reset() {
    MEM.with(|m| *m.borrow_mut() = None);
}

/// How many pictures the memory holds, for the status line.
pub fn integrations() -> u32 {
    MEM.with(|m| m.borrow().as_ref().map_or(0, |m| m.integrations))
}

/// People, riders, motorcycles and bicycles (Cityscapes 11, 12, 17, 18) are not baked into the static memory. Cars, trucks and buses are:
/// most of them stand parked at the kerb and belong in the picture; one that drives on leaves nothing behind because old votes in a
/// cell fade (`Grid::vote_half_life`). Tracking moving objects separately (plan step 4) is not built yet.
fn static_labels(label: &[u8]) -> Vec<u8> {
    label
        .iter()
        .map(|&c| {
            if matches!(c, 11 | 12 | 17 | 18) {
                DYNAMIC
            } else {
                c
            }
        })
        .collect()
}

/// Adds one picture: the depth (`dsize` x `dsize` metres, squashed from a picture of `pic`), the classes (`lw` x `lh`), the camera pose.
#[allow(clippy::too_many_arguments)]
pub fn integrate(
    depth: &[f32],
    dsize: usize,
    label: &[u8],
    (lw, lh): (usize, usize),
    pic: (f64, f64),
    hfov_deg: f64,
    pose: (M3, V3),
    t_s: f32,
) {
    let (r, p) = pose;
    MEM.with(|m| {
        let mut m = m.borrow_mut();
        let mem = m.get_or_insert_with(|| Memory {
            grid: Grid::new(CELLS, CELL_M, 1.4),
            pos: p,
            yaw_deg: 0.0,
            integrations: 0,
        });
        let d = Depth {
            w: dsize,
            h: dsize,
            z: depth.to_vec(),
        };
        mem.grid.integrate(
            &d,
            &static_labels(label),
            (lw, lh),
            hfov_deg,
            pic,
            &r,
            &p,
            t_s,
        );
        mem.pos = p;
        // where the camera looks, in the ground plane (right positive)
        mem.yaw_deg = r[0][2].atan2(r[2][2]).to_degrees();
        mem.integrations += 1;
    });
}

/// The camera now (the pose moves between pictures): keeps the arrow and the fading current.
pub fn update_pose(pose: (M3, V3), t_s: f32) {
    MEM.with(|m| {
        if let Some(mem) = m.borrow_mut().as_mut() {
            mem.pos = pose.1;
            mem.yaw_deg = pose.0[0][2].atan2(pose.0[2][2]).to_degrees();
            mem.grid.now = t_s;
        }
    });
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
    if draw_memory(&ctx, w, h) {
        return;
    }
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

/// Draws the memory rider-up when there is one; false when there is nothing to show yet.
fn draw_memory(ctx: &CanvasRenderingContext2d, w: f64, h: f64) -> bool {
    const PX: usize = 224;
    let rgba = MEM.with(|m| {
        m.borrow().as_ref().and_then(|mem| {
            (mem.integrations > 0).then(|| mem.grid.render_rgba(PX, RANGE_M, &mem.pos, mem.yaw_deg))
        })
    });
    let Some(rgba) = rgba else {
        return false;
    };
    let ok = IMG.with(|i| -> Result<(), JsValue> {
        let mut i = i.borrow_mut();
        if i.is_none() {
            let cv: HtmlCanvasElement = doc().create_element("canvas")?.dyn_into()?;
            cv.set_width(PX as u32);
            cv.set_height(PX as u32);
            let c: CanvasRenderingContext2d =
                cv.get_context("2d")?.ok_or("no 2d canvas")?.dyn_into()?;
            *i = Some((cv, c));
        }
        let (cv, c) = i.as_ref().ok_or("no canvas")?;
        let data = crate::image_data(&rgba, PX as u32, PX as u32)?;
        c.put_image_data(&data, 0.0, 0.0)?;
        // the rider sits in the lower part of the screen so that more of the road ahead shows
        let side = w.max(h);
        ctx.set_image_smoothing_enabled(true);
        ctx.draw_image_with_html_canvas_element_and_dw_and_dh(
            cv,
            w / 2.0 - side / 2.0,
            h * 0.62 - side / 2.0,
            side,
            side,
        )
    });
    ok.is_ok()
}
