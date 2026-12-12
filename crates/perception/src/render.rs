//! Render view. While the camera is live every picture becomes a cloud of small coloured patches in 3D: each sample of the picture sits at
//! the distance the depth network gave it (scaled to metres by the camera height), placed with the camera pose of the Motion tracker, and
//! keeps the colour the camera saw there. Nothing is averaged into cells and no class decides what is drawn. The last few pictures are
//! drawn together, the newest on top. The view orbits the rider (fingers, wheel). Without data it shows the empty stage, a perspective
//! ground grid with the rider's marker. The learned renderer (plan step 5) is meant to fill in what the camera never saw.

use crate::mesh::{Mesh, Raster, Vtx};
use crate::{doc, el, set_class, win};
use birdseye_core::ego::{Depth, M3, V3};
use birdseye_core::grid::{Grid, HeightScale, DYNAMIC, SKY};
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

/// The ground memory the trainer and the scale correction still read: 40 m window, 25 cm cells. It is not drawn.
fn new_grid() -> Grid {
    let mut g = Grid::new(160, 0.25, 1.4);
    g.half_life = 20.0;
    g.wall_tiles = false;
    g
}

/// Pictures kept as point clouds (the newest is drawn on top, older ones darker).
const KEEP: usize = 8;
/// Samples of one picture (about 26,000: 170 x 150 on a 4:3 picture).
const SAMPLES: f64 = 26_000.0;
/// Samples farther than this (metres, after the height scale) are dropped: the depth network is not right out there.
const FAR_M: f32 = 60.0;

/// One patch: world position (x right, y up, z forward), the side of its square in metres, its camera colour.
#[derive(Clone, Copy)]
struct Patch {
    p: [f32; 3],
    side: f32,
    col: [u8; 3],
}

struct Frame {
    /// what stands still, as surfaces: kept for several pictures, so what a person hides now is filled from pictures taken before
    mesh: Mesh,
    /// people, riders, motorcycles and bicycles (and a margin around them): drawn only while this is the newest picture, so they leave
    /// no trail and do not cover what is behind them in the older pictures
    moving: Vec<Patch>,
}

/// A training pair (development mode): the earlier pictures' patches seen from where the camera is now (`render`, RGBA, alpha 0 where no
/// patch landed), and the picture the camera really took there (`truth`, RGB). The same size, `PAIR_W` wide.
struct Pair {
    w: usize,
    h: usize,
    render: Vec<u8>,
    /// 255 / (1 + z / 8) of the nearest patch, 0 where there is none
    depth: Vec<u8>,
    truth: Vec<u8>,
}

const PAIR_W: usize = 128;
/// The far pair needs this many kept pictures (it uses the two oldest).
const FAR_MIN_FRAMES: usize = 5;
/// A pair goes to the cleaning network's training data only when this many earlier pictures are in the memory.
const PAIR_MIN_FRAMES: usize = 3;
const PAIRS_SHOWN: usize = 3;

struct Memory {
    grid: Grid,
    /// where the rider is, in the memory's own (metric, when the height scale works) coordinates
    pos: V3,
    yaw_deg: f64,
    integrations: u32,
    /// metric scale from the camera height; `raw` is the tracker's position in the depth network's metres at the last call
    scale: HeightScale,
    raw: V3,
    /// the last pictures as patches
    frames: std::collections::VecDeque<Frame>,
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
    static PAIRS: RefCell<std::collections::VecDeque<Pair>> = const { RefCell::new(std::collections::VecDeque::new()) };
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

const DEF_TILT: f64 = 22.0;
const DEF_DIST: f64 = 8.0;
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

/// Milliseconds the last drawing took, how many patches it drew and how many pictures they come from.
pub fn draw_stats() -> (f64, usize, usize) {
    let (p, f) = DRAW_CELLS.with(Cell::get);
    (DRAW_MS.with(Cell::get), p, f)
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
            frames: std::collections::VecDeque::new(),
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
        if crate::settings::on("dev") {
            let all: Vec<&Frame> = mem.frames.iter().collect();
            // the same picture again from the two OLDEST kept pictures only: a long way from where they stood, so slanted surfaces,
            // gaps and stretched edges show up much more than in the near pair (what the cleaning network is meant to repair)
            if all.len() >= FAR_MIN_FRAMES {
                if let Some(far) = make_pair(&all[..2], hfov_deg, pic, &r, &ps, hires) {
                    crate::clean::add(far.w, far.h, &far.render, &far.depth, &far.truth, true);
                }
            }
            if let (Some(pair), true) = (
                make_pair(&all, hfov_deg, pic, &r, &ps, hires),
                !mem.frames.is_empty(),
            ) {
                if mem.frames.len() >= PAIR_MIN_FRAMES {
                    crate::clean::add(
                        pair.w,
                        pair.h,
                        &pair.render,
                        &pair.depth,
                        &pair.truth,
                        false,
                    );
                }
                PAIRS.with(|q| {
                    let mut q = q.borrow_mut();
                    q.push_back(pair);
                    while q.len() > PAIRS_SHOWN {
                        q.pop_front();
                    }
                });
                show_pairs();
            }
        }
        let frame = make_frame(&d, label, (lw, lh), hfov_deg, pic, &r, &ps, rgb, hires);
        mem.frames.push_back(frame);
        while mem.frames.len() > KEEP {
            mem.frames.pop_front();
        }
        // where the camera looks, in the ground plane (right positive)
        mem.yaw_deg = r[0][2].atan2(r[2][2]).to_degrees();
        mem.integrations += 1;
    });
}

/// One picture as patches: a grid of samples over the picture, each at its depth (already in metres), lifted into the world with the camera
/// pose, coloured from the camera picture. Sky, samples beyond `FAR_M` and samples at a jump in depth (the edge of an object, where one
/// patch would stretch from the near thing to the far one) are left out.
#[allow(clippy::too_many_arguments)]
fn make_frame(
    d: &Depth,
    label: &[u8],
    (lw, lh): (usize, usize),
    hfov_deg: f64,
    pic: (f64, f64),
    r: &M3,
    p: &V3,
    rgb: Option<&[u8]>,
    hires: Option<(&[u8], usize, usize)>,
) -> Frame {
    let mut frame = Frame {
        mesh: Mesh::default(),
        moving: vec![],
    };
    if d.w < 2 || d.h < 2 || lw == 0 || lh == 0 || pic.0 < 1.0 || pic.1 < 1.0 {
        return frame;
    }
    let f = (pic.0 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
    let aspect = pic.0 / pic.1;
    let ny = (SAMPLES / aspect).sqrt().round().max(8.0) as usize;
    let nx = ((ny as f64 * aspect).round() as usize).max(8);
    let step_px = pic.0 / nx as f64;
    // depth at every sample (bilinear over the depth map, NaN where any of the four neighbours is unknown)
    let mut zs = vec![f32::NAN; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let fu = ((i as f64 + 0.5) / nx as f64 * d.w as f64 - 0.5).clamp(0.0, (d.w - 1) as f64);
            let fv = ((j as f64 + 0.5) / ny as f64 * d.h as f64 - 0.5).clamp(0.0, (d.h - 1) as f64);
            let (u0, v0) = (fu.floor() as usize, fv.floor() as usize);
            let (u1, v1) = ((u0 + 1).min(d.w - 1), (v0 + 1).min(d.h - 1));
            let (au, av) = ((fu - u0 as f64) as f32, (fv - v0 as f64) as f32);
            let q = [
                d.z[v0 * d.w + u0],
                d.z[v0 * d.w + u1],
                d.z[v1 * d.w + u0],
                d.z[v1 * d.w + u1],
            ];
            if q.iter().all(|z| z.is_finite() && *z > 0.1) {
                let top = q[0] * (1.0 - au) + q[1] * au;
                let bot = q[2] * (1.0 - au) + q[3] * au;
                zs[j * nx + i] = top * (1.0 - av) + bot * av;
            }
        }
    }
    // samples on a moving class, and a margin of two samples around them (the edge of a person carries the wall's colour)
    let is_dyn = |i: usize, j: usize| {
        let (un, vn) = ((i as f64 + 0.5) / nx as f64, (j as f64 + 0.5) / ny as f64);
        let c = label[(((vn * lh as f64) as usize).min(lh - 1)) * lw
            + ((un * lw as f64) as usize).min(lw - 1)];
        matches!(c, 11 | 12 | 17 | 18)
    };
    let mut dynamic = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            if is_dyn(i, j) {
                for jj in j.saturating_sub(2)..(j + 3).min(ny) {
                    for ii in i.saturating_sub(2)..(i + 3).min(nx) {
                        dynamic[jj * nx + ii] = true;
                    }
                }
            }
        }
    }
    let colour = |un: f64, vn: f64| -> [u8; 3] {
        let (buf, w, h) = match (hires, rgb) {
            (Some((b, w, h)), _) if b.len() >= w * h * 3 => (b, w, h),
            (_, Some(b)) if b.len() >= d.w * d.h * 3 => (b, d.w, d.h),
            _ => return [128, 128, 128],
        };
        // the mean of four points inside the sample's own square of the picture
        let (mut s, hw, hh) = ([0u32; 3], 0.25 / nx as f64, 0.25 / ny as f64);
        for (du, dv) in [(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)] {
            let x = (((un + du) * w as f64) as isize).clamp(0, w as isize - 1) as usize;
            let y = (((vn + dv) * h as f64) as isize).clamp(0, h as isize - 1) as usize;
            let o = (y * w + x) * 3;
            for c in 0..3 {
                s[c] += buf[o + c] as u32;
            }
        }
        s.map(|v| (v / 4) as u8)
    };
    let mut mesh = Mesh {
        nx,
        ny,
        v: vec![Vtx::default(); nx * ny],
        cut_r: vec![false; nx * ny],
        cut_d: vec![false; nx * ny],
    };
    let jumps = |za: f32, zb: f32| {
        za.is_finite() && zb.is_finite() && (za - zb).abs() > 0.2 * za.min(zb) + 0.1
    };
    for j in 0..ny {
        for i in 0..nx {
            let z = zs[j * nx + i];
            if i + 1 < nx {
                mesh.cut_r[j * nx + i] = jumps(z, zs[j * nx + i + 1]);
            }
            if j + 1 < ny {
                mesh.cut_d[j * nx + i] = jumps(z, zs[(j + 1) * nx + i]);
            }
            if !z.is_finite() || z > FAR_M {
                continue;
            }
            let (un, vn) = ((i as f64 + 0.5) / nx as f64, (j as f64 + 0.5) / ny as f64);
            if label[(((vn * lh as f64) as usize).min(lh - 1)) * lw
                + ((un * lw as f64) as usize).min(lw - 1)]
                == SKY
            {
                continue;
            }
            let zd = z as f64;
            let c = [
                (un - 0.5) * pic.0 / f * zd,
                -(vn - 0.5) * pic.1 / f * zd,
                zd,
            ];
            let w = [
                r[0][0] * c[0] + r[0][1] * c[1] + r[0][2] * c[2] + p[0],
                r[1][0] * c[0] + r[1][1] * c[1] + r[1][2] * c[2] + p[1],
                r[2][0] * c[0] + r[2][1] * c[1] + r[2][2] * c[2] + p[2],
            ];
            let pos = [w[0] as f32, w[1] as f32, w[2] as f32];
            let col = colour(un, vn);
            if dynamic[j * nx + i] {
                // a moving thing: a small patch, drawn only while this is the newest picture; no patch at the edge of a jump
                let edge = |ii: isize, jj: isize| {
                    ii >= 0
                        && jj >= 0
                        && (ii as usize) < nx
                        && (jj as usize) < ny
                        && jumps(z, zs[jj as usize * nx + ii as usize])
                };
                let (ii, jj) = (i as isize, j as isize);
                if edge(ii - 1, jj) || edge(ii + 1, jj) || edge(ii, jj - 1) || edge(ii, jj + 1) {
                    continue;
                }
                frame.moving.push(Patch {
                    p: pos,
                    side: (zd * step_px / f * 1.15) as f32,
                    col,
                });
            } else {
                mesh.v[j * nx + i] = Vtx {
                    p: pos,
                    col,
                    ok: true,
                };
            }
        }
    }
    frame.mesh = mesh;
    frame
}

/// The patches of the kept pictures drawn as the camera at pose (`r`, `p`) would see them, next to the picture it really took there.
/// None without the full camera picture.
fn make_pair(
    frames: &[&Frame],
    hfov_deg: f64,
    pic: (f64, f64),
    r: &M3,
    p: &V3,
    hires: Option<(&[u8], usize, usize)>,
) -> Option<Pair> {
    let (buf, pw, ph) = hires.filter(|(b, w, h)| *w > 0 && *h > 0 && b.len() >= w * h * 3)?;
    let w = PAIR_W;
    let h = ((w as f64 * pic.1 / pic.0).round() as usize).max(8);
    let f = (w as f64 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
    let mut ras = Raster::new(w, h);
    let proj = |q: [f32; 3]| -> Option<[f32; 3]> {
        let d = [q[0] as f64 - p[0], q[1] as f64 - p[1], q[2] as f64 - p[2]];
        // camera coordinates: the transpose of the pose rotation
        let c = [0, 1, 2].map(|i| r[0][i] * d[0] + r[1][i] * d[1] + r[2][i] * d[2]);
        (c[2] >= 0.3).then(|| {
            [
                (w as f64 / 2.0 + f * c[0] / c[2]) as f32,
                (h as f64 / 2.0 - f * c[1] / c[2]) as f32,
                c[2] as f32,
            ]
        })
    };
    for (k, fr) in frames.iter().enumerate() {
        ras.mesh(k as u8, 1.0, &fr.mesh, &proj);
    }
    let render = ras.px;
    let depth: Vec<u8> = ras
        .zb
        .iter()
        .map(|z| {
            if z.is_finite() {
                (255.0 / (1.0 + z / 8.0)) as u8
            } else {
                0
            }
        })
        .collect();
    // the real picture at the same size: the mean of 3 x 3 points inside every pixel
    let mut truth = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 3];
            for (dy, dx) in (0..9).map(|i| (i / 3, i % 3)) {
                let sx = (((x as f64 + (dx as f64 + 0.5) / 3.0) / w as f64) * pw as f64) as usize;
                let sy = (((y as f64 + (dy as f64 + 0.5) / 3.0) / h as f64) * ph as f64) as usize;
                let o = (sy.min(ph - 1) * pw + sx.min(pw - 1)) * 3;
                for c in 0..3 {
                    sum[c] += buf[o + c] as u32;
                }
            }
            for c in 0..3 {
                truth[(y * w + x) * 3 + c] = (sum[c] / 9) as u8;
            }
        }
    }
    Some(Pair {
        w,
        h,
        render,
        depth,
        truth,
    })
}

/// Draws the last pairs into the canvas of the Development pane: the patches on the left, the real picture on the right.
fn show_pairs() {
    let Some(cv) = doc()
        .get_element_by_id("pairs-view")
        .and_then(|e| e.dyn_into::<HtmlCanvasElement>().ok())
    else {
        return;
    };
    PAIRS.with(|q| {
        let q = q.borrow();
        let Some(first) = q.front() else { return };
        let (w, h) = (first.w, first.h);
        cv.set_width((2 * w) as u32);
        cv.set_height((q.len() * h) as u32);
        let Some(ctx) = cv
            .get_context("2d")
            .ok()
            .flatten()
            .and_then(|c| c.dyn_into::<CanvasRenderingContext2d>().ok())
        else {
            return;
        };
        for (n, pair) in q.iter().enumerate() {
            let mut left = pair.render.clone();
            for px in left.chunks_exact_mut(4) {
                px[3] = 255; // holes show black
            }
            let mut right = Vec::with_capacity(w * h * 4);
            for px in pair.truth.chunks_exact(3) {
                right.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            for (i, px) in [left, right].iter().enumerate() {
                if let Ok(img) = crate::image_data(px, w as u32, h as u32) {
                    let _ = ctx.put_image_data(&img, (i * w) as f64, (n * h) as f64);
                }
            }
        }
    });
}

/// Runs `f` on the memory's grid and the rider's position; None when there is no memory yet.
pub fn with_grid<R>(f: impl FnOnce(&Grid, [f64; 3]) -> R) -> Option<R> {
    MEM.with(|m| m.borrow().as_ref().map(|mem| f(&mem.grid, mem.pos)))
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

/// The patches of the last pictures seen from the user's camera, drawn into a pixel buffer with a depth test (the nearest patch wins; a
/// newer picture wins over an older one within half a metre). False when there is nothing to draw yet.
fn draw_memory(ctx: &CanvasRenderingContext2d, w: f64, h: f64) -> bool {
    let t0 = crate::now();
    let (wi, hi) = (w as usize, h as usize);
    let (yaw_off, tilt, dist) = VIEW.with(|v| {
        let v = v.borrow();
        (v.yaw_off, v.tilt, v.dist)
    });
    let drawn = MEM.with(|m| {
        let m = m.borrow();
        let mem = m.as_ref()?;
        if mem
            .frames
            .iter()
            .all(|f| f.mesh.is_empty() && f.moving.is_empty())
        {
            return None;
        }
        let cam = Cam::new(
            [mem.pos[0], mem.pos[2]],
            mem.yaw_deg + yaw_off,
            tilt,
            dist,
            w,
            h,
        );
        let gy = mem.grid.ground_y as f64;
        let mut ras = Raster::new(wi, hi);
        let n = mem.frames.len();
        let proj = |q: [f32; 3]| -> Option<[f32; 3]> {
            let (sx, sy, fwd) = cam.project(q[0] as f64, q[1] as f64 - gy, q[2] as f64)?;
            Some([sx as f32, sy as f32, fwd as f32])
        };
        for (k, fr) in mem.frames.iter().enumerate() {
            let shade = (1.0 - 0.06 * (n - 1 - k) as f32).max(0.55);
            ras.mesh(k as u8, shade, &fr.mesh, &proj);
            if k + 1 == n {
                for pt in &fr.moving {
                    let Some((sx, sy, fwd)) =
                        cam.project(pt.p[0] as f64, pt.p[1] as f64 - gy, pt.p[2] as f64)
                    else {
                        continue;
                    };
                    let col = pt.col.map(|c| (c as f32 * shade) as u8);
                    ras.square(k as u8, (sx, sy, fwd), pt.side as f64 * cam.f / fwd, col);
                    ras.tris += 1;
                }
            }
        }
        let (px, count) = (ras.px, ras.tris);
        Some((px, mem.pos, mem.yaw_deg, cam, count, n))
    });
    let Some((px, pos, rider_yaw, cam, count, frames)) = drawn else {
        return false;
    };
    if let Ok(img) = crate::image_data(&px, wi as u32, hi as u32) {
        let _ = ctx.put_image_data(&img, 0.0, 0.0);
    }
    // the rider: an arrowhead on the ground pointing the way it travels
    let (s, c) = rider_yaw.to_radians().sin_cos();
    let at = |right: f64, fwd: f64| {
        cam.project(
            pos[0] + right * c + fwd * s,
            0.02,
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
        ctx.move_to(a.0, a.1);
        for q in [b, m, d] {
            ctx.line_to(q.0, q.1);
        }
        ctx.close_path();
        ctx.fill();
        ctx.set_shadow_blur(0.0);
    }
    DRAW_MS.with(|m| m.set(crate::now() - t0));
    DRAW_CELLS.with(|m| m.set((count, frames)));
    true
}
