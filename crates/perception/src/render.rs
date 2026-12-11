//! Render view. While the camera is live it shows the rolling top-down memory (`birdseye_core::grid`, plan step 4) built from the depth
//! network, the segmentation network and the camera pose of the Motion tracker: rider-up, the ground and what stands on it coloured by class,
//! unseen places dark, old places faded. Without data it shows the empty stage, a perspective ground grid with the rider's marker.
//! The learned overhead renderer (plan step 5) will replace this plain drawing.

use crate::learn::{colour_modes, segment_of, Colours};
use crate::{doc, el, set_class, win};
use birdseye_core::ego::{Depth, M3, V3};
use birdseye_core::grid::{class_color, CellView, Grid, HeightScale, Movers, DYNAMIC};
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

/// Memory: cells (and wall tiles) of 25 cm by default, 12 or 6 cm with the setting `tile`; a 40 m window around the rider (the default) or
/// 100 m ("Large"), at most 400 x 400 cells, so the finer the tiles the smaller the window (6 cm: 24 m). The large window also
/// keeps what was seen three times as long (half-life 60 s instead of 20 s), so the street just passed is still there behind the rider.
fn cell_m() -> f32 {
    match crate::settings::get("tile").as_str() {
        "12" => 0.12,
        "6" => 0.06,
        _ => 0.25,
    }
}

fn new_grid() -> Grid {
    // the setting `mapsize`: 0 = 40 m window, 1 = 100 m window (changing it starts the memory again)
    let large = crate::settings::is("mapsize", "1");
    let cell = cell_m();
    let n = (((if large { 100.0 } else { 40.0 }) / cell).round() as usize).min(400);
    let mut g = Grid::new(n, cell, 1.4);
    g.half_life = if large { 60.0 } else { 20.0 };
    g
}

struct Memory {
    grid: Grid,
    /// where the rider is, in the memory's own (metric, when the height scale works) coordinates
    pos: V3,
    yaw_deg: f64,
    integrations: u32,
    /// metric scale from the camera height; `raw` is the tracker's position in the depth network's metres at the last call
    scale: HeightScale,
    raw: V3,
    /// people, riders, motorcycles and bicycles, tracked apart from the static memory
    movers: Movers,
    /// recent positions (seconds, x, z) in memory metres, for the speed check against GPS
    trail: std::collections::VecDeque<(f32, f64, f64)>,
}

impl Memory {
    /// The tracker's position `p` (depth-network metres) moves the memory's position by the step times the current scale.
    fn advance(&mut self, p: V3, k: f32, t: f32) -> V3 {
        for ((pos, &now), &before) in self.pos.iter_mut().zip(p.iter()).zip(self.raw.iter()) {
            *pos += k as f64 * (now - before);
        }
        self.raw = p;
        self.trail.push_back((t, self.pos[0], self.pos[2]));
        while self.trail.front().is_some_and(|f| t - f.0 > 10.0) {
            self.trail.pop_front();
        }
        self.pos
    }
}

/// The camera height the user chose (the setting `camheight`), metres; 0 = no scale correction (the depth network's own scale).
pub fn camera_height() -> f32 {
    crate::settings::number("camheight").unwrap_or(1.4) as f32
}

/// Speed of the map position over the last seconds against the GPS speed (the independent check of the scale; outdoors only). `gps` is the
/// latest GPS speed in m/s when it is fresh.
pub fn speed_text(gps: Option<f64>) -> String {
    let map = MEM.with(|m| {
        let m = m.borrow();
        let tr = &m.as_ref()?.trail;
        let (first, last) = (tr.front()?, tr.back()?);
        let span = (last.0 - first.0) as f64;
        if span < 3.0 {
            return None;
        }
        let path: f64 = tr
            .iter()
            .zip(tr.iter().skip(1))
            .map(|(a, b)| (b.1 - a.1).hypot(b.2 - a.2))
            .sum();
        Some(path / span)
    });
    match (map, gps) {
        (Some(a), Some(g)) if g > 0.3 => {
            format!("speed: map {a:.1} m/s, GPS {g:.1} m/s (x{:.2})", a / g)
        }
        (Some(a), Some(g)) => format!("speed: map {a:.1} m/s, GPS {g:.1} m/s"),
        (Some(a), None) => format!("speed: map {a:.1} m/s, no GPS speed"),
        (None, _) => "speed: not enough path yet".into(),
    }
}

/// For the status line: the scale in use and where it comes from.
pub fn scale_text() -> String {
    let h = camera_height();
    if h <= 0.0 {
        return "scale: the depth network's own (correction off)".into();
    }
    MEM.with(|m| match m.borrow().as_ref() {
        Some(mem) => match mem.scale.last_h {
            Some(g) => format!(
                "scale x{:.2} (the network puts the ground {:.1} m below the camera, set {:.1} m)",
                mem.scale.value(),
                g,
                h
            ),
            None => "scale x1.00 (no ground seen yet)".into(),
        },
        None => "scale: no memory yet".into(),
    })
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static MEM: RefCell<Option<Memory>> = const { RefCell::new(None) };
    static VIEW: RefCell<View> = RefCell::new(View::default());
    static DRAW_MS: Cell<f64> = const { Cell::new(0.0) };
    static DRAW_CELLS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static DRAW_UNTILED: Cell<usize> = const { Cell::new(0) };
    static SCHEDULED: Cell<bool> = const { Cell::new(false) };
}

/// The virtual camera the user moves with the fingers: it orbits the rider. `yaw_off` is relative to the rider's heading (0 = rider-up,
/// 180 = looking back), `tilt` is the angle below the horizon (90 = straight down), `dist` the distance to the rider in metres.
struct View {
    yaw_off: f64,
    tilt: f64,
    dist: f64,
    pointers: Vec<(i32, f64, f64)>,
    last_tap: f64,
}

const DEF_TILT: f64 = 52.0;
const DEF_DIST: f64 = 11.0;
const MIN_DIST: f64 = 3.0;
const MAX_DIST: f64 = 45.0;

impl Default for View {
    fn default() -> Self {
        Self {
            yaw_off: 0.0,
            tilt: DEF_TILT,
            dist: DEF_DIST,
            pointers: vec![],
            last_tap: -1e9,
        }
    }
}

/// Patches one drawing may hold for wall tiles.
const TILE_BUDGET: usize = 40_000;

/// Standing cells with camera-colour tiles that were drawn as one mean-colour face because the patch budget was spent.
pub fn untiled_walls() -> usize {
    DRAW_UNTILED.with(Cell::get)
}

/// Milliseconds the last drawing of the memory took and how many cells it drew (ground, standing).
pub fn draw_stats() -> (f64, usize, usize) {
    let (g, b) = DRAW_CELLS.with(Cell::get);
    (DRAW_MS.with(Cell::get), g, b)
}

/// A new, empty memory (Live starts).
pub fn reset() {
    MEM.with(|m| *m.borrow_mut() = None);
}

/// How many people, riders, motorcycles and bicycles are tracked right now.
pub fn movers_count() -> usize {
    MEM.with(|m| {
        m.borrow()
            .as_ref()
            .map_or(0, |m| m.movers.alive(m.grid.now).len())
    })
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
    gravity: bool,
    t_s: f32,
    rgb: Option<&[u8]>,
    hires: Option<(&[u8], usize, usize)>,
) {
    let (r, p) = pose;
    let cam_h = camera_height();
    MEM.with(|m| {
        let mut m = m.borrow_mut();
        let mem = m.get_or_insert_with(|| Memory {
            grid: new_grid(),
            pos: p,
            yaw_deg: 0.0,
            integrations: 0,
            scale: HeightScale::new(cam_h.max(0.1)),
            raw: p,
            movers: Movers::new(),
            trail: std::collections::VecDeque::new(),
        });
        let mut d = Depth {
            w: dsize,
            h: dsize,
            z: depth.to_vec(),
        };
        let labels = static_labels(label);
        let k = if cam_h > 0.0 {
            mem.scale.cam_h = cam_h;
            // without gravity the tracker's pitch and roll drift: the ground distance is then read along the camera's own up axis
            // (a level camera, as in the DIODE test), which stays right to a few percent for the tilts of a hand-held phone
            let level: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            mem.scale.update(
                &d,
                &labels,
                (lw, lh),
                hfov_deg,
                pic,
                if gravity { &r } else { &level },
            )
        } else {
            1.0
        };
        d.z.iter_mut().for_each(|v| *v *= k);
        let ps = mem.advance(p, k, t_s);
        mem.grid.integrate_full(
            &d,
            &labels,
            (lw, lh),
            hfov_deg,
            pic,
            &r,
            &ps,
            t_s,
            rgb,
            hires,
        );
        mem.movers
            .observe(&d, label, (lw, lh), hfov_deg, pic, &r, &ps, t_s, rgb);
        // where the camera looks, in the ground plane (right positive)
        mem.yaw_deg = r[0][2].atan2(r[2][2]).to_degrees();
        mem.integrations += 1;
    });
}

/// Runs `f` on the memory's grid and the rider's position; None when there is no memory yet.
pub fn with_grid<R>(f: impl FnOnce(&Grid, [f64; 3]) -> R) -> Option<R> {
    MEM.with(|m| m.borrow().as_ref().map(|mem| f(&mem.grid, mem.pos)))
}

/// Draws the Render view again now (when it is shown).
pub fn redraw_now() {
    if ON.with(Cell::get) {
        redraw();
    }
}

/// The camera now (the pose moves between pictures): keeps the arrow and the fading current.
pub fn update_pose(pose: (M3, V3), t_s: f32) {
    MEM.with(|m| {
        if let Some(mem) = m.borrow_mut().as_mut() {
            let k = if camera_height() > 0.0 {
                mem.scale.value()
            } else {
                1.0
            };
            mem.advance(pose.1, k, t_s);
            mem.yaw_deg = pose.0[0][2].atan2(pose.0[2][2]).to_degrees();
            mem.grid.now = t_s;
        }
    });
}

/// The empty-stage camera: height above the ground (m), distance behind the rider (m), tilt down from the horizon (degrees).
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
    let cv: HtmlCanvasElement = el("fsd-render");
    let on = |name: &str, f: Box<dyn FnMut(web_sys::PointerEvent)>| {
        let cl = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(f);
        let _ = cv.add_event_listener_with_callback(name, cl.as_ref().unchecked_ref());
        cl.forget();
    };
    on("pointerdown", Box::new(|e| pointer_down(&e)));
    on("pointermove", Box::new(|e| pointer_move(&e)));
    on("pointerup", Box::new(|e| pointer_up(&e)));
    on("pointercancel", Box::new(|e| pointer_up(&e)));
    let wheel = Closure::<dyn FnMut(web_sys::WheelEvent)>::new(|e: web_sys::WheelEvent| {
        e.prevent_default();
        VIEW.with(|v| {
            let mut v = v.borrow_mut();
            v.dist = (v.dist * (e.delta_y() * 0.0015).exp()).clamp(MIN_DIST, MAX_DIST);
        });
        schedule();
    });
    let _ = cv.add_event_listener_with_callback("wheel", wheel.as_ref().unchecked_ref());
    wheel.forget();
}

/// Draws on the next animation frame (several finger moves in one frame cost one drawing).
fn schedule() {
    if SCHEDULED.with(|s| s.replace(true)) {
        return;
    }
    let c = Closure::once_into_js(|| {
        SCHEDULED.with(|s| s.set(false));
        if ON.with(Cell::get) {
            redraw();
        }
    });
    let _ = win().request_animation_frame(c.unchecked_ref());
}

fn pointer_down(e: &web_sys::PointerEvent) {
    let cv: HtmlCanvasElement = el("fsd-render");
    let _ = cv.set_pointer_capture(e.pointer_id());
    let reset = VIEW.with(|v| {
        let mut v = v.borrow_mut();
        v.pointers.retain(|p| p.0 != e.pointer_id());
        v.pointers
            .push((e.pointer_id(), e.client_x() as f64, e.client_y() as f64));
        // a second tap within 320 ms with one finger: back to the rider-up view
        let t = e.time_stamp();
        let double = v.pointers.len() == 1 && t - v.last_tap < 320.0;
        v.last_tap = if double { -1e9 } else { t };
        double
    });
    if reset {
        VIEW.with(|v| {
            let mut v = v.borrow_mut();
            v.yaw_off = 0.0;
            v.tilt = DEF_TILT;
            v.dist = DEF_DIST;
        });
        schedule();
    }
}

fn pointer_up(e: &web_sys::PointerEvent) {
    VIEW.with(|v| v.borrow_mut().pointers.retain(|p| p.0 != e.pointer_id()));
}

/// One finger: sideways turns the view around the rider, up and down tilts it. Two fingers: spreading zooms, twisting turns.
fn pointer_move(e: &web_sys::PointerEvent) {
    let (x, y) = (e.client_x() as f64, e.client_y() as f64);
    let moved = VIEW.with(|v| {
        let mut v = v.borrow_mut();
        let i = v.pointers.iter().position(|p| p.0 == e.pointer_id())?;
        let old = v.pointers.clone();
        v.pointers[i].1 = x;
        v.pointers[i].2 = y;
        let now = v.pointers.clone();
        match (old.len(), now.len()) {
            (1, 1) => {
                v.yaw_off -= (x - old[0].1) * 0.4;
                v.tilt = (v.tilt + (y - old[0].2) * 0.3).clamp(15.0, 89.0);
            }
            (n, k) if n >= 2 && k >= 2 => {
                let (a0, b0, a1, b1) = (old[0], old[1], now[0], now[1]);
                let d0 = (a0.1 - b0.1).hypot(a0.2 - b0.2).max(1.0);
                let d1 = (a1.1 - b1.1).hypot(a1.2 - b1.2).max(1.0);
                v.dist = (v.dist * d0 / d1).clamp(MIN_DIST, MAX_DIST);
                let ang0 = (b0.2 - a0.2).atan2(b0.1 - a0.1);
                let ang1 = (b1.2 - a1.2).atan2(b1.1 - a1.1);
                let mut d = (ang1 - ang0).to_degrees();
                if d > 180.0 {
                    d -= 360.0;
                } else if d < -180.0 {
                    d += 360.0;
                }
                v.yaw_off -= d;
            }
            _ => {}
        }
        v.yaw_off = v.yaw_off.rem_euclid(360.0);
        Some(())
    });
    if moved.is_some() {
        schedule();
    }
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
    // the app's background shows through (see #bg in index.html)
    ctx.clear_rect(0.0, 0.0, w, h);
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

/// Flat cells grouped by colour: one canvas path per colour.
/// A standing cell to draw after the ground: distance, position, the cell, its half size, its own colour.
/// The last part: what a wall looked like at each height (camera colours of the houses segment only; empty otherwise).
type Tiles = Vec<Option<[u8; 3]>>;
type Standing = (f64, f64, f64, CellView, f64, Option<[u8; 3]>, Tiles);

type Flat = std::collections::HashMap<[u8; 3], Vec<[(f64, f64, f64); 4]>>;

/// The orbiting camera of the user's view.
struct Cam {
    /// camera position (x, y up, z) in the world, ground at y = 0
    c: [f64; 3],
    /// horizontal forward (x, z), horizontal right (x, z)
    fh: [f64; 2],
    rh: [f64; 2],
    sin_t: f64,
    cos_t: f64,
    f: f64,
    cx: f64,
    cy: f64,
}

impl Cam {
    fn new(target: [f64; 2], yaw_deg: f64, tilt_deg: f64, dist: f64, w: f64, h: f64) -> Self {
        let (s, c) = yaw_deg.to_radians().sin_cos();
        let fh = [s, c];
        let (st, ct) = tilt_deg.to_radians().sin_cos();
        Self {
            c: [
                target[0] - ct * dist * fh[0],
                st * dist,
                target[1] - ct * dist * fh[1],
            ],
            fh,
            rh: [c, -s],
            sin_t: st,
            cos_t: ct,
            f: 0.9 * w.min(h * 1.3),
            cx: w / 2.0,
            cy: h * 0.58,
        }
    }
    /// World point (x, y up, z) to screen (x, y, depth); None when it is in front of the camera plane by less than half a metre.
    fn project(&self, x: f64, y: f64, z: f64) -> Option<(f64, f64, f64)> {
        let (dx, dy, dz) = (x - self.c[0], y - self.c[1], z - self.c[2]);
        let along = dx * self.fh[0] + dz * self.fh[1];
        let right = dx * self.rh[0] + dz * self.rh[1];
        let fwd = along * self.cos_t - dy * self.sin_t;
        let up = along * self.sin_t + dy * self.cos_t;
        (fwd > 0.5).then(|| {
            (
                self.cx + self.f * right / fwd,
                self.cy - self.f * up / fwd,
                fwd,
            )
        })
    }
}

/// Raw heights are the highest point seen in each 25 cm column, which makes a house a row of spikes. A wall cell takes the median height of the
/// wall cells within about 75 cm (at most 4 cells), so a roof line is flat where the cells beside each other agree and a lone spike is gone.
fn smooth_walls(cells: &mut [(f32, f32, CellView)], grid: &Grid) {
    let is_wall = |c: u8| matches!(c, 2..=4);
    let heights: std::collections::HashMap<(i32, i32), f32> = cells
        .iter()
        .filter(|c| is_wall(c.2.class))
        .map(|&(x, z, v)| (grid.lattice_of(x, z), v.height))
        .collect();
    let r = ((0.75 / grid.cell).round() as i32).clamp(1, 4);
    let mut near: Vec<f32> = Vec::new();
    for c in cells.iter_mut().filter(|c| is_wall(c.2.class)) {
        let (ci, cj) = grid.lattice_of(c.0, c.1);
        near.clear();
        for j in cj - r..=cj + r {
            for i in ci - r..=ci + r {
                if let Some(&h) = heights.get(&(i, j)) {
                    near.push(h);
                }
            }
        }
        near.sort_by(f32::total_cmp);
        c.2.height = near[near.len() / 2];
    }
}

/// Colour of a cell: its class, lighter when it stands up, darker when old or thinly observed; `mul` darkens side faces.
fn shade(v: &CellView, mul: f32) -> [u8; 3] {
    let base = class_color(v.class);
    let lift = (v.height / 3.0).clamp(0.0, 1.0) * 0.35;
    let k = (0.3 + 0.7 * v.conf.clamp(0.0, 1.0)) * mul;
    [0, 1, 2].map(|i| {
        let b = base[i] as f32;
        ((b + (255.0 - b) * lift) * k + 10.0 * (1.0 - k)).clamp(0.0, 255.0) as u8
    })
}

/// A camera colour made darker (or lighter) by `k`.
fn scale(c: [u8; 3], k: f32) -> [u8; 3] {
    c.map(|v| (v as f32 * k).clamp(0.0, 255.0) as u8)
}

fn rgb(c: [u8; 3]) -> String {
    format!("rgb({},{},{})", c[0], c[1], c[2])
}

fn quad(ctx: &CanvasRenderingContext2d, p: &[(f64, f64, f64); 4]) {
    ctx.move_to(p[0].0, p[0].1);
    for q in &p[1..] {
        ctx.line_to(q.0, q.1);
    }
    ctx.close_path();
}

/// Ground and what stands on it, seen from the user's camera, drawn far to near. Flat cells (road, sidewalk, terrain, and anything lower
/// than 0.6 m) are batched per colour; standing cells become boxes as high as the highest point seen there. False when the memory is empty.
fn draw_memory(ctx: &CanvasRenderingContext2d, w: f64, h: f64) -> bool {
    let t0 = crate::now();
    let snap = MEM.with(|m| {
        m.borrow().as_ref().and_then(|mem| {
            let cell_size = mem.grid.cell;
            let radius = VIEW.with(|v| {
                (v.borrow().dist * 2.4).clamp(12.0, if mem.grid.n > 200 { 50.0 } else { 30.0 })
            });
            // fine tiles are many: a drawing holds at most about 60,000 cells, so the view reaches only as far as that allows
            let radius = if cell_size < 0.2 {
                radius.min((60_000.0 * (cell_size as f64).powi(2) / std::f64::consts::PI).sqrt())
            } else {
                radius
            };
            (mem.integrations > 0).then(|| {
                (
                    mem.pos,
                    mem.yaw_deg,
                    mem.grid.cell as f64,
                    {
                        let modes = colour_modes();
                        // "Learned by: Baseline" paints the ground with a fitted gain and offset of the far colour (no network)
                        let baseline = (modes[0] == Colours::Learned
                            && crate::learn::baseline_selected())
                        .then(crate::learn::baseline_fit);
                        let mut cells = mem.grid.seen_cells(
                            mem.pos[0] as f32,
                            mem.pos[2] as f32,
                            radius as f32,
                        );
                        // ground colours from the camera (what was seen close up, else far) or from the learned net, per cell
                        let cols: Vec<Option<[u8; 3]>> = cells
                            .iter()
                            .map(|&(x, z, v)| {
                                // each segment (ground, houses, signs, green, vehicles) has its own colour setting
                                let mode = modes[segment_of(v.class)];
                                if mode == Colours::Classes {
                                    return None;
                                }
                                let tag = mem.grid.lattice_of(x, z);
                                if !matches!(v.class, 0 | 1 | 9) {
                                    // every other class: its camera colours; "learned" has a model for the ground only, so the rest keeps its class colour
                                    if mode == Colours::Learned {
                                        return None;
                                    }
                                    return mem.grid.sample(tag).and_then(|s| {
                                        s.any.filter(|_| s.any_w >= birdseye_core::grid::ANY_MIN).map(|c| c.map(|v| v as u8))
                                    });
                                }
                                if mode == Colours::Learned {
                                    if let Some(fit) = &baseline {
                                        // seen close up: the colour itself; only seen far away: what the baseline expects it to look like close up
                                        return mem.grid.sample(tag).and_then(|s| {
                                            s.near
                                                .filter(|_| s.near_w >= 2.0)
                                                .map(|c| c.map(|v| v as u8))
                                                .or(s
                                                    .far
                                                    .filter(|_| s.far_w >= 2.0)
                                                    .map(|f| crate::learn::baseline_apply(fit, f)))
                                        });
                                    }
                                    return crate::learn::paint(tag);
                                }
                                mem.grid.sample(tag).and_then(|s| {
                                    s.near
                                        .filter(|_| s.near_w >= 2.0)
                                        .or(s.far.filter(|_| s.far_w >= 2.0))
                                        .map(|c| c.map(|v| v as u8))
                                })
                            })
                            .collect();
                        // a segment set to Hidden is not drawn (the memory keeps collecting it)
                        cells.retain(|c| modes[segment_of(c.2.class)] != Colours::Hidden);
                        smooth_walls(&mut cells, &mem.grid);
                        cells.shrink_to_fit();
                        // vertical tiles of walls: only where the houses segment shows the camera's colours
                        let tiles: Vec<Tiles> = cells
                            .iter()
                            .map(|&(x, z, v)| {
                                if modes[segment_of(v.class)] == Colours::Camera
                                    && birdseye_core::grid::has_tiles(v.class)
                                    && v.height >= 0.6
                                {
                                    mem.grid.wall_tiles_of(mem.grid.lattice_of(x, z))
                                } else {
                                    Vec::new()
                                }
                            })
                            .collect();
                        cells
                            .into_iter()
                            .zip(cols)
                            .zip(tiles)
                            .map(|(((x, z, v), c), t)| (x, z, v, c, t))
                            .collect::<Vec<_>>()
                    },
                    {
                        let modes = colour_modes();
                        let mut m = mem.movers.alive(mem.grid.now);
                        m.retain(|m| modes[segment_of(m.class)] != Colours::Hidden);
                        m
                    },
                )
            })
        })
    });
    let camera_colours = colour_modes()[5] == Colours::Camera;
    let Some((pos, rider_yaw, cell, cells, movers)) = snap else {
        return false;
    };
    let (yaw_off, tilt, dist) = VIEW.with(|v| {
        let v = v.borrow();
        (v.yaw_off, v.tilt, v.dist)
    });
    let target = [pos[0], pos[2]];
    let cam = Cam::new(target, rider_yaw + yaw_off, tilt, dist, w, h);
    let half = cell / 2.0;

    // flat cells, batched by colour
    let mut flat: Flat = std::collections::HashMap::new();
    let mut tall: Vec<Standing> = Vec::new();
    for (x, z, v, own, tiles) in cells {
        let (x, z) = (x as f64, z as f64);
        let ground = matches!(v.class, 0 | 1 | 9);
        if ground || v.height < 0.6 {
            let q = [
                cam.project(x - half, 0.0, z - half),
                cam.project(x + half, 0.0, z - half),
                cam.project(x + half, 0.0, z + half),
                cam.project(x - half, 0.0, z + half),
            ];
            if let [Some(a), Some(b), Some(c), Some(d)] = q {
                // colours are quantised so that one path can hold many cells
                let mut col = match own {
                    Some(c) => c,
                    None => shade(&v, 1.0),
                };
                for c in col.iter_mut() {
                    *c = (*c / 12) * 12;
                }
                flat.entry(col).or_default().push([a, b, c, d]);
            }
        } else {
            let d = (x - cam.c[0]).powi(2) + (z - cam.c[2]).powi(2);
            tall.push((d, x, z, v, half, own, tiles));
        }
    }
    // people and bicycles: small bright boxes at their last position, as high as the thing
    for m in &movers {
        let (x, z) = (m.x as f64, m.z as f64);
        let d = (x - cam.c[0]).powi(2) + (z - cam.c[2]).powi(2);
        let height = match m.class {
            18 => 1.1,
            17 => 1.3,
            _ => 1.7,
        };
        let v = CellView {
            class: m.class,
            conf: 1.0,
            height,
        };
        let own = (camera_colours && m.colour != [0, 0, 0]).then_some(m.colour);
        tall.push((d, x, z, v, 0.3, own, Vec::new()));
    }
    let n_flat: usize = flat.values().map(Vec::len).sum();
    for (col, quads) in &flat {
        ctx.set_fill_style_str(&rgb(*col));
        ctx.begin_path();
        for q in quads {
            quad(ctx, q);
        }
        ctx.fill();
    }

    // distance rings around the rider (in the depth network's metres)
    ctx.set_line_width(1.0);
    for r in [5.0f64, 10.0, 20.0] {
        ctx.set_stroke_style_str("rgba(150,175,215,.16)");
        ctx.begin_path();
        let mut pen = false;
        for k in 0..=64 {
            let a = k as f64 / 64.0 * std::f64::consts::TAU;
            match cam.project(pos[0] + r * a.sin(), 0.0, pos[2] + r * a.cos()) {
                Some(p) if !pen => {
                    ctx.move_to(p.0, p.1);
                    pen = true;
                }
                Some(p) => ctx.line_to(p.0, p.1),
                None => pen = false,
            }
        }
        ctx.stroke();
    }

    // standing cells as boxes, far to near
    tall.sort_by(|a, b| b.0.total_cmp(&a.0));
    // a vehicle is not higher than a lorry; everything else is capped at 10 m
    let top_of = |v: &CellView| {
        (v.height as f64).min(if matches!(v.class, 13..=16) {
            3.5
        } else {
            10.0
        })
    };
    // a face next to a standing cell that is at least as high is inside the wall: nobody sees it, so nobody draws it
    let key = |x: f64, z: f64| ((x / cell).floor() as i64, (z / cell).floor() as i64);
    let standing: std::collections::HashMap<(i64, i64), f64> =
        tall.iter().map(|t| (key(t.1, t.2), top_of(&t.3))).collect();
    // outward normals of the four sides, in the order of the corner pairs (0-1, 1-2, 2-3, 3-0)
    let normals = [(0.0f64, -1.0f64), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)];
    let visible = |x: f64, z: f64, half: f64, top: f64, k: usize| {
        let n = normals[k];
        // the side is seen when the camera is on its outer side, and no standing cell as high stands in front of it
        (cam.c[0] - x) * n.0 + (cam.c[2] - z) * n.1 > half
            && standing
                .get(&key(x + n.0 * 2.0 * half, z + n.1 * 2.0 * half))
                .is_none_or(|h| *h < top - 0.05)
    };
    // wall tiles as bands, with tiles smaller than about 2.5 screen pixels averaged together; far cells need few patches
    let bands: Vec<Vec<(usize, usize, [u8; 3])>> = tall
        .iter()
        .map(|(_, x, z, v, half, own, tiles)| match own {
            Some(own) if !tiles.is_empty() => {
                let top = top_of(v);
                let nb = ((top / cell).ceil() as usize).max(1);
                let px_per_tile = cam
                    .project(*x, top / 2.0, *z)
                    .map_or(f64::MAX, |p| cam.f * cell / p.2);
                let group = ((2.5 / px_per_tile).ceil() as usize).clamp(1, 64);
                let _ = half;
                birdseye_core::grid::tile_bands(tiles, *own, nb, group)
            }
            _ => Vec::new(),
        })
        .collect();
    // the patch budget of one drawing goes to the nearest walls first; the rest get one mean-colour face each
    let wants: Vec<usize> = tall
        .iter()
        .zip(&bands)
        .map(|(t, bd)| {
            let top = top_of(&t.3);
            let faces = (0..4).filter(|&k| visible(t.1, t.2, t.4, top, k)).count();
            faces * bd.len()
        })
        .collect();
    let tiled = birdseye_core::grid::tile_budget(&wants, TILE_BUDGET);
    let untiled = bands
        .iter()
        .zip(&tiled)
        .filter(|(bd, ok)| !bd.is_empty() && !**ok)
        .count();
    for (idx, (_, x, z, v, half, own, _)) in tall.iter().enumerate() {
        let (x, z, v, half, own) = (*x, *z, *v, *half, *own);
        let top = top_of(&v);
        let corners = [
            (x - half, z - half),
            (x + half, z - half),
            (x + half, z + half),
            (x - half, z + half),
        ];
        for k in 0..4 {
            let (a, b_pt) = (corners[k], corners[(k + 1) % 4]);
            let n = normals[k];
            if !visible(x, z, half, top, k) {
                continue;
            }
            // sides facing the view direction are darker than those facing sideways
            let lit = 0.55 + 0.2 * (n.0 * cam.rh[0] + n.1 * cam.rh[1]).abs() as f32;
            if tiled[idx] && !bands[idx].is_empty() {
                // a wall: one patch per band of tiles from the ground up; above the tiles that were seen, the cell's mean colour
                for &(t0, t1, c) in &bands[idx] {
                    let (y0, y1) = (t0 as f64 * cell, (t1 as f64 * cell).min(top));
                    let q = [
                        cam.project(a.0, y0, a.1),
                        cam.project(b_pt.0, y0, b_pt.1),
                        cam.project(b_pt.0, y1, b_pt.1),
                        cam.project(a.0, y1, a.1),
                    ];
                    if let [Some(p0), Some(p1), Some(p2), Some(p3)] = q {
                        ctx.set_fill_style_str(&rgb(scale(c, lit / 1.1)));
                        ctx.begin_path();
                        quad(ctx, &[p0, p1, p2, p3]);
                        ctx.fill();
                    }
                }
                continue;
            }
            let q = [
                cam.project(a.0, 0.0, a.1),
                cam.project(b_pt.0, 0.0, b_pt.1),
                cam.project(b_pt.0, top, b_pt.1),
                cam.project(a.0, top, a.1),
            ];
            if let [Some(p0), Some(p1), Some(p2), Some(p3)] = q {
                ctx.set_fill_style_str(&rgb(match own {
                    Some(c) => scale(c, lit / 1.1),
                    None => shade(&v, lit),
                }));
                ctx.begin_path();
                quad(ctx, &[p0, p1, p2, p3]);
                ctx.fill();
            }
        }
        let t = [
            cam.project(corners[0].0, top, corners[0].1),
            cam.project(corners[1].0, top, corners[1].1),
            cam.project(corners[2].0, top, corners[2].1),
            cam.project(corners[3].0, top, corners[3].1),
        ];
        if let [Some(a), Some(b), Some(c), Some(d)] = t {
            ctx.set_fill_style_str(&rgb(match own {
                Some(c) => c,
                None => shade(&v, 1.1),
            }));
            ctx.begin_path();
            quad(ctx, &[a, b, c, d]);
            ctx.fill();
        }
    }

    // the rider: an arrowhead on the ground pointing the way it travels
    let (s, c) = rider_yaw.to_radians().sin_cos();
    let at = |right: f64, fwd: f64| {
        cam.project(
            pos[0] + right * c + fwd * s,
            0.0,
            pos[2] - right * s + fwd * c,
        )
    };
    if let [Some(a), Some(b), Some(m), Some(d)] =
        [at(0.0, 1.6), at(0.55, -0.7), at(0.0, -0.2), at(-0.55, -0.7)]
    {
        ctx.set_fill_style_str("rgba(90,140,255,.95)");
        ctx.set_shadow_color("rgba(90,140,255,.8)");
        ctx.set_shadow_blur(14.0);
        ctx.begin_path();
        quad(ctx, &[a, b, m, d]);
        ctx.fill();
        ctx.set_shadow_blur(0.0);
    }
    DRAW_MS.with(|m| m.set(crate::now() - t0));
    DRAW_CELLS.with(|m| m.set((n_flat, tall.len())));
    DRAW_UNTILED.with(|m| m.set(untiled));
    true
}
