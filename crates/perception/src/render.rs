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
/// Pictures the training pairs are made from, whatever the user keeps for drawing (the pairs must not change with that setting).
const PAIR_WINDOW: usize = 8;

/// Pictures kept for drawing (setting `keep`).
fn keep() -> usize {
    crate::settings::get("keep").parse().unwrap_or(8)
}
/// Samples of one picture (about 26,000: 170 x 150 on a 4:3 picture).
const SAMPLES: f64 = 26_000.0;
/// Samples farther than this (metres, after the height scale) are dropped: the depth network is not right out there.
const FAR_M: f32 = 60.0;
/// A grid square is only made into triangles when the camera looked at its surface at an angle of at least this much to the viewing
/// direction (the cosine of the angle between the surface normal and the ray; 0.08 = 4.6 degrees: the road is dropped beyond about 17 m
/// from a camera 1.4 m high). Flatter than that the picture's colour is a smear of a few pixels over many metres.
const GRAZE_COS: f32 = 0.08;
/// Squares that touch a corner of a depth jump are dropped too: next to an object's edge the network's depth is a blurry ramp.
const EDGE_MARGIN: bool = true;

struct Frame {
    /// what stands still, as surfaces: kept for several pictures, so what a person hides now is filled from pictures taken before
    mesh: Mesh,
    /// Only while this is the newest picture and it shows cars, trucks, buses, trains, people, riders, motorcycles or bicycles: (the samples
    /// without them, the samples of them, which of those samples are people). Vehicles are drawn from the newest picture only (they move, or are gone when the camera turns away) and are cut out of
    /// the picture as soon as the next one arrives.
    veh_pack: Option<(Vec<Vtx>, Vec<Vtx>, Vec<bool>)>,
    /// The samples of this picture WITH every object that blocks the view (vehicles, people, riders, bicycles), kept as long as the picture
    /// is. Only the training pairs use them: the render then still holds the side of an object that an earlier picture saw, so the real
    /// picture from a new place shows the net what its unseen side and what it hid looked like. Drawing never uses them.
    pair_v: Option<Vec<Vtx>>,
    /// the same surfaces on the card (made at the first drawing there; None inside = nothing to draw)
    #[cfg(feature = "gpu")]
    gpu: RefCell<Option<Option<crate::gpu_mesh::MeshGpu>>>,
}

/// A training pair (development mode): the earlier pictures' patches seen from where the camera is now (`render`, RGBA, alpha 0 where no
/// patch landed), and the picture the camera really took there (`truth`, RGBD: its colours and the depth the depth network gave it). The same
/// size, the network's working width wide.
struct Pair {
    w: usize,
    h: usize,
    render: Vec<u8>,
    /// 255 / (1 + z / 8) of the nearest patch, 0 where there is none
    depth: Vec<u8>,
    truth: Vec<u8>,
}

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
    /// Polygons the cleaning network made for holes (the filled places and the surfaces beside them, joined), drawn behind every real picture.
    /// Never used for training pairs.
    fills: std::collections::VecDeque<Frame>,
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
/// 180 = looking back), `tilt` is the angle of the viewing axis below the horizon (90 = straight down, 0 = level, negative = looking up
/// into the sky), `dist` the distance to the rider in metres.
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
/// How far the viewing axis may turn: straight down to almost straight up (the tall walls and the sky above the street).
const TILT_MAX: f64 = 89.0;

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
/// The kind of surface the cleaning network is told about (`birdseye_core::cleantrain::NGROUPS`): 0 ground (road, sidewalk, terrain),
/// 1 buildings (building, wall, fence), 2 vegetation, 3 anything else.
fn surface_group(class: u8) -> u8 {
    match class {
        0 | 1 | 9 => 0,
        2..=4 => 1,
        8 => 2,
        _ => 3,
    }
}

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
            fills: std::collections::VecDeque::new(),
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
            let all: Vec<&Frame> = mem.frames.iter().rev().take(PAIR_WINDOW).rev().collect();
            // the same picture again from the two OLDEST kept pictures only: a long way from where they stood, so slanted surfaces,
            // gaps and stretched edges show up much more than in the near pair (what the cleaning network is meant to repair)
            if all.len() >= FAR_MIN_FRAMES {
                if let Some(far) = make_pair(&all[..2], hfov_deg, pic, &r, &ps, hires, &d) {
                    crate::clean::add(far.w, far.h, &far.render, &far.depth, &far.truth, true);
                }
            }
            if let (Some(pair), true) = (
                make_pair(&all, hfov_deg, pic, &r, &ps, hires, &d),
                !mem.frames.is_empty(),
            ) {
                if all.len() >= PAIR_MIN_FRAMES {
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
        if let Some(prev) = mem.frames.back_mut() {
            prev.drop_vehicles();
        }
        mem.frames.push_back(frame);
        while mem.frames.len() > keep() {
            mem.frames.pop_front();
        }
        // where the camera looks, in the ground plane (right positive)
        mem.yaw_deg = r[0][2].atan2(r[2][2]).to_degrees();
        mem.integrations += 1;
    });
}

/// Whether the surface between two neighbouring samples is broken: an occlusion edge, or a depth jump that is not just a slanted plane.
/// A plane seen by a pinhole camera has inverse depth that is linear in the picture, so a step that continues the steps before and after
/// it (the ground receding, a wall at an angle) is kept; an object's edge (flat, jump, flat) is cut. A relative step below 5 % is never
/// cut, one above 35 % always.
fn edge_cut(zs: &[f32], nx: usize, ny: usize, i: usize, j: usize, di: usize, dj: usize) -> bool {
    let at = |a: isize, b: isize| -> Option<f32> {
        if a < 0 || b < 0 || a as usize >= nx || b as usize >= ny {
            return None;
        }
        let z = zs[b as usize * nx + a as usize];
        z.is_finite().then_some(z)
    };
    let (i, j, di, dj) = (i as isize, j as isize, di as isize, dj as isize);
    let (Some(za), Some(zb)) = (at(i, j), at(i + di, j + dj)) else {
        return false;
    };
    let rel = (za - zb).abs() / za.min(zb);
    if rel < 0.05 {
        return false;
    }
    if rel > 0.35 {
        return true;
    }
    let d = 1.0 / zb - 1.0 / za;
    let tol = 0.25 * d.abs() + 0.0005;
    let before = at(i - di, j - dj).map(|z| (1.0 / za - 1.0 / z) - d);
    let after = at(i + 2 * di, j + 2 * dj).map(|z| (1.0 / z - 1.0 / zb) - d);
    match (before, after) {
        (None, None) => true,
        (a, b) => ![a, b].iter().flatten().all(|e| e.abs() <= tol),
    }
}

impl Frame {
    /// Puts the vehicles of this picture into its surfaces (`show`) or leaves them out.
    fn set_vehicles(&mut self, show_cars: bool, show_people: bool) {
        if let Some((stat, veh, person)) = &self.veh_pack {
            for (k, v) in self.mesh.v.iter_mut().enumerate() {
                let show = if person[k] { show_people } else { show_cars };
                *v = if show && veh[k].ok { veh[k] } else { stat[k] };
            }
            #[cfg(feature = "gpu")]
            {
                *self.gpu.borrow_mut() = None;
            }
        }
    }

    /// The picture is not the newest any more: vehicles are cut out of it.
    fn drop_vehicles(&mut self) {
        if let Some((stat, _, _)) = self.veh_pack.take() {
            self.mesh.v = stat;
            #[cfg(feature = "gpu")]
            {
                *self.gpu.borrow_mut() = None;
            }
        }
    }
}

/// Settings changed: the newest picture shows or hides its vehicles at once.
pub fn refresh_vehicles() {
    let (cars, people) = (
        crate::settings::on("show-cars"),
        crate::settings::on("show-people"),
    );
    MEM.with(|m| {
        if let Some(f) = m
            .borrow_mut()
            .as_mut()
            .and_then(|mem| mem.frames.back_mut())
        {
            f.set_vehicles(cars, people);
        }
    });
    redraw();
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
        veh_pack: None,
        pair_v: None,
        #[cfg(feature = "gpu")]
        gpu: RefCell::new(None),
    };
    if d.w < 2 || d.h < 2 || lw == 0 || lh == 0 || pic.0 < 1.0 || pic.1 < 1.0 {
        return frame;
    }
    let f = (pic.0 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
    let aspect = pic.0 / pic.1;
    let ny = (SAMPLES / aspect).sqrt().round().max(8.0) as usize;
    let nx = ((ny as f64 * aspect).round() as usize).max(8);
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
    // cars, trucks, buses and trains, and people, riders, motorcycles and bicycles: surfaces of their own, drawn from the newest picture
    // only (they move, or are gone when the camera turns away). The static surfaces keep a margin around them (one sample; two around
    // a person, whose edge carries the wall's colour), so nothing of them is baked into what stays.
    let class_at = |i: usize, j: usize| {
        let (un, vn) = ((i as f64 + 0.5) / nx as f64, (j as f64 + 0.5) / ny as f64);
        label[(((vn * lh as f64) as usize).min(lh - 1)) * lw
            + ((un * lw as f64) as usize).min(lw - 1)]
    };
    let kind: Vec<u8> = (0..nx * ny)
        .map(|k| match class_at(k % nx, k / nx) {
            13..=16 => 1,
            11 | 12 | 17 | 18 => 2,
            _ => 0,
        })
        .collect();
    let vehicle: Vec<bool> = kind.iter().map(|k| *k != 0).collect();
    let person: Vec<bool> = kind.iter().map(|k| *k == 2).collect();
    let mut vehicle_near = vehicle.clone();
    for j in 0..ny {
        for i in 0..nx {
            let m = match kind[j * nx + i] {
                0 => continue,
                1 => 1,
                _ => 2,
            };
            for jj in j.saturating_sub(m)..(j + m + 1).min(ny) {
                for ii in i.saturating_sub(m)..(i + m + 1).min(nx) {
                    vehicle_near[jj * nx + ii] = true;
                }
            }
        }
    }
    let mut veh_v = vec![Vtx::default(); nx * ny];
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
        skip: vec![false; nx * ny],
    };
    for j in 0..ny {
        for i in 0..nx {
            let z = zs[j * nx + i];
            if i + 1 < nx {
                mesh.cut_r[j * nx + i] = edge_cut(&zs, nx, ny, i, j, 1, 0);
            }
            if j + 1 < ny {
                mesh.cut_d[j * nx + i] = edge_cut(&zs, nx, ny, i, j, 0, 1);
            }
            if !z.is_finite() || z > FAR_M {
                continue;
            }
            let (un, vn) = ((i as f64 + 0.5) / nx as f64, (j as f64 + 0.5) / ny as f64);
            let cls = label[(((vn * lh as f64) as usize).min(lh - 1)) * lw
                + ((un * lw as f64) as usize).min(lw - 1)];
            if cls == SKY {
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
            let v = Vtx {
                p: pos,
                col,
                g: surface_group(cls),
                ok: true,
            };
            if vehicle[j * nx + i] {
                veh_v[j * nx + i] = v;
            } else if !vehicle_near[j * nx + i] {
                mesh.v[j * nx + i] = v;
            }
        }
    }
    // squares to leave out: next to a depth jump (one more ring than the jump itself), and surfaces seen almost edge-on
    let mut touch = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let a = j * nx + i;
            if mesh.cut_r[a] {
                touch[a] = true;
                touch[a + 1] = true;
            }
            if mesh.cut_d[a] {
                touch[a] = true;
                touch[a + nx] = true;
            }
        }
    }
    let eye = [p[0] as f32, p[1] as f32, p[2] as f32];
    // the test runs on the surfaces with the vehicles in them (the squares are the same with or without)
    let static_v = mesh.v.clone();
    for (k, v) in mesh.v.iter_mut().enumerate() {
        if veh_v[k].ok {
            *v = veh_v[k];
        }
    }
    for j in 0..ny.saturating_sub(1) {
        for i in 0..nx.saturating_sub(1) {
            if !mesh.cell_ok(i, j) {
                continue;
            }
            let (a, b, c, e) = (
                j * nx + i,
                j * nx + i + 1,
                (j + 1) * nx + i,
                (j + 1) * nx + i + 1,
            );
            if EDGE_MARGIN && (touch[a] || touch[b] || touch[c] || touch[e]) {
                mesh.skip[a] = true;
                continue;
            }
            let (pa, pb, pc, pe) = (mesh.v[a].p, mesh.v[b].p, mesh.v[c].p, mesh.v[e].p);
            let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let mid = [
                (pa[0] + pb[0] + pc[0] + pe[0]) / 4.0 - eye[0],
                (pa[1] + pb[1] + pc[1] + pe[1]) / 4.0 - eye[1],
                (pa[2] + pb[2] + pc[2] + pe[2]) / 4.0 - eye[2],
            ];
            let (ln, lm) = (
                (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt(),
                (mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]).sqrt(),
            );
            if ln > 0.0
                && lm > 0.0
                && (n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2]).abs() / (ln * lm) < GRAZE_COS
            {
                mesh.skip[a] = true;
            }
        }
    }
    mesh.v = static_v.clone();
    if veh_v.iter().any(|v| v.ok) {
        let mut with_things = static_v.clone();
        for (k, v) in with_things.iter_mut().enumerate() {
            if veh_v[k].ok {
                *v = veh_v[k];
            }
        }
        frame.pair_v = Some(with_things);
    }
    if veh_v.iter().any(|v| v.ok) {
        // the vehicles of this picture are part of its surfaces while it is the newest
        let (cars, people) = (
            crate::settings::on("show-cars"),
            crate::settings::on("show-people"),
        );
        for (k, v) in mesh.v.iter_mut().enumerate() {
            if veh_v[k].ok && (if person[k] { people } else { cars }) {
                *v = veh_v[k];
            }
        }
        frame.veh_pack = Some((static_v, veh_v, person));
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
    real: &Depth,
) -> Option<Pair> {
    let (buf, pw, ph) = hires.filter(|(b, w, h)| *w > 0 && *h > 0 && b.len() >= w * h * 3)?;
    let w = crate::clean::work_w();
    let h = ((w as f64 * pic.1 / pic.0).round() as usize).max(8);
    let f = (w as f64 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
    let mut ras = Raster::new(w, h);
    ras.classes = true; // the kind of surface rides in alpha (the new network shape reads it; the old one ignores it)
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
        match &fr.pair_v {
            Some(v) => {
                let mut m = fr.mesh.clone();
                m.v = v.clone();
                ras.mesh(k as u8, 1.0, &m, &proj);
            }
            None => ras.mesh(k as u8, 1.0, &fr.mesh, &proj),
        }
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
    let mut truth = vec![0u8; w * h * 4];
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
                truth[(y * w + x) * 4 + c] = (sum[c] / 9) as u8;
            }
            // the depth of the real picture at this pixel (0 = unknown, the same coding as the render's depth)
            truth[(y * w + x) * 4 + 3] = real
                .at((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32)
                .filter(|z| z.is_finite() && *z > 0.0)
                .map_or(0, |z| (255.0 / (1.0 + z / 8.0)) as u8);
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
            for px in left.as_chunks_mut::<4>().0.iter_mut() {
                px[3] = 255; // holes show black
            }
            let mut right = Vec::with_capacity(w * h * 4);
            for px in pair.truth.as_chunks::<4>().0.iter() {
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
            v.tilt = v.tilt.max(-up_limit_now(v.yaw_off, v.dist));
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

/// How far the view axis may turn up: exactly as far as the highest thing in the memory needs to be in the middle of the screen (the
/// elevation of the highest point seen from the camera, which stays where the level view puts it). No fixed angle: a memory with
/// nothing above the camera lets the axis go no higher than level, a tall wall nearby lets it go nearly straight up.
fn up_limit_now(yaw_off: f64, dist: f64) -> f64 {
    MEM.with(|m| {
        let m = m.borrow();
        let Some(mem) = m.as_ref() else { return 0.0 };
        let (s, c) = (mem.yaw_deg + yaw_off).to_radians().sin_cos();
        let fh = [s, c];
        let eye = [mem.pos[0] - dist * fh[0], EYE_M, mem.pos[2] - dist * fh[1]];
        let gy = mem.grid.ground_y as f64;
        up_limit(
            mem.frames
                .iter()
                .flat_map(|f| f.mesh.v.iter())
                .filter(|v| v.ok)
                .map(|v| [v.p[0] as f64, v.p[1] as f64 - gy, v.p[2] as f64]),
            eye,
            fh,
        )
    })
}

/// The largest elevation (degrees above level) of `points` seen from `eye` along the horizontal direction `fh`; 0 when nothing is
/// above the eye in front of it.
fn up_limit(points: impl Iterator<Item = [f64; 3]>, eye: [f64; 3], fh: [f64; 2]) -> f64 {
    let mut best = 0.0f64;
    for p in points {
        let fwd = (p[0] - eye[0]) * fh[0] + (p[2] - eye[2]) * fh[1];
        if fwd > 0.3 {
            best = best.max((p[1] - eye[1]).atan2(fwd));
        }
    }
    best.to_degrees().min(89.0)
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
                v.tilt = (v.tilt + (y - old[0].2) * 0.3)
                    .clamp(-up_limit_now(v.yaw_off, v.dist), TILT_MAX);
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
    (fwd > 0.3).then_some((cx + f * rx / fwd, cy - f * up / fwd, fwd))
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
    // a card drawing that is filled by the cleaning network arrives a moment later: the old picture stays until then
    let use_card = wants_card();
    let keep = use_card && crate::settings::on("cleanfill");
    if cv.width() != w as u32 || cv.height() != h as u32 {
        cv.set_width(w as u32);
        cv.set_height(h as u32);
    }
    let Some(ctx) = cv
        .get_context("2d")
        .ok()
        .flatten()
        .and_then(|c| c.dyn_into::<CanvasRenderingContext2d>().ok())
    else {
        return;
    };
    // the app's background shows through (see #bg in index.html)
    if !keep {
        ctx.clear_rect(0.0, 0.0, w, h);
    }
    if draw_memory(&ctx, w, h, use_card) {
        return;
    }
    ctx.clear_rect(0.0, 0.0, w, h);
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

/// The lowest the user's camera goes above the ground (about the height of a rider's eyes).
const EYE_M: f64 = 1.4;

/// The orbiting camera of the user's view.
#[derive(Clone)]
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
    /// `tilt_deg` is the pitch of the viewing axis below the horizon. From straight down to level the camera orbits the rider at `dist`
    /// and looks at them, as before. Below the horizon (negative) the camera stays where the level view puts it, at least `EYE_M` above
    /// the ground, and only the axis turns up: the view rotates, it never goes under the ground.
    fn new(target: [f64; 2], yaw_deg: f64, tilt_deg: f64, dist: f64, w: f64, h: f64) -> Self {
        let (s, c) = yaw_deg.to_radians().sin_cos();
        let fh = [s, c];
        let (st, ct) = tilt_deg.to_radians().sin_cos();
        let (sp, cp) = tilt_deg.max(0.0).to_radians().sin_cos();
        Self {
            c: [
                target[0] - cp * dist * fh[0],
                (sp * dist).max(EYE_M),
                target[1] - cp * dist * fh[1],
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
    /// The world point (x, y up, z) that the screen position (`sx`, `sy`) shows at the depth `fwd` (the inverse of `project`).
    fn unproject(&self, sx: f64, sy: f64, fwd: f64) -> [f64; 3] {
        let right = (sx - self.cx) * fwd / self.f;
        let up = (self.cy - sy) * fwd / self.f;
        let along = fwd * self.cos_t + up * self.sin_t;
        let dy = -fwd * self.sin_t + up * self.cos_t;
        [
            self.c[0] + along * self.fh[0] + right * self.rh[0],
            self.c[1] + dy,
            self.c[2] + along * self.fh[1] + right * self.rh[1],
        ]
    }

    /// World point (x, y up, z) to screen (x, y, depth); None when it is in front of the camera plane by less than half a metre.
    fn project(&self, x: f64, y: f64, z: f64) -> Option<(f64, f64, f64)> {
        let (dx, dy, dz) = (x - self.c[0], y - self.c[1], z - self.c[2]);
        let along = dx * self.fh[0] + dz * self.fh[1];
        let right = dx * self.rh[0] + dz * self.rh[1];
        let fwd = along * self.cos_t - dy * self.sin_t;
        let up = along * self.sin_t + dy * self.cos_t;
        (fwd > 0.5).then_some({
            (
                self.cx + self.f * right / fwd,
                self.cy - self.f * up / fwd,
                fwd,
            )
        })
    }
}

/// Where the Render view's triangles are drawn: the graphics card (WebGPU) or the CPU's software rasteriser. With Compute on Auto both
/// are timed on real drawings and the faster one is used (the other is tried again every 60 drawings); CPU only and WebGPU only are
/// obeyed. A failure of the chosen place is an error on the screen, never a switch to the other place.
#[derive(Default, Clone, Copy)]
struct Timed {
    n: u32,
    ms: f64,
}

impl Timed {
    /// The first drawing of a place is dropped (the card compiles on it); then a running mean with weight 0.3.
    fn add(&mut self, ms: f64) {
        self.n += 1;
        if self.n == 2 {
            self.ms = ms;
        } else if self.n > 2 {
            self.ms = 0.7 * self.ms + 0.3 * ms;
        }
    }
    fn known(&self) -> bool {
        self.n >= 3
    }
}

#[derive(Default)]
struct Places {
    gpu: Timed,
    cpu: Timed,
    draws: u32,
    last_gpu: bool,
}

thread_local! {
    static PLACES: RefCell<Places> = RefCell::new(Places::default());
    /// test hook (`render_force`): Some(true) = card, Some(false) = CPU, whatever the setting says
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    /// a card drawing is being read back and filled (one at a time; a request meanwhile is remembered in FILL_AGAIN)
    static FILL_BUSY: Cell<bool> = const { Cell::new(false) };
    static FILL_AGAIN: Cell<bool> = const { Cell::new(false) };
    #[cfg(feature = "gpu")]
    static GPUVIEW: RefCell<Option<crate::gpu_mesh::View>> = const { RefCell::new(None) };
}

/// Test hook: draw with the card (true), the CPU (false) or as the setting says (None).
#[wasm_bindgen]
pub async fn render_force(place: String) -> Result<(), JsValue> {
    #[cfg(feature = "gpu")]
    if place == "gpu" {
        crate::net::card().await?;
    }
    FORCE.with(|f| {
        f.set(match place.as_str() {
            "gpu" => Some(true),
            "cpu" => Some(false),
            _ => None,
        })
    });
    redraw();
    Ok(())
}

/// "card 3.1 ms / CPU 24.0 ms, now: card" for the statistics.
pub fn places_text() -> String {
    PLACES.with(|p| {
        let p = p.borrow();
        let t = |x: &Timed| {
            if x.known() {
                format!("{:.1} ms", x.ms)
            } else if x.n > 0 {
                "measuring".to_string()
            } else {
                "not used yet".to_string()
            }
        };
        let fill = crate::clean::fill_ms();
        format!(
            "Render triangles: card {} / CPU {}; now on the {}{}",
            t(&p.gpu),
            t(&p.cpu),
            if p.last_gpu { "card" } else { "CPU" },
            if fill > 0.0 && crate::settings::on("cleanfill") {
                format!("; cleaning network {fill:.0} ms")
            } else {
                String::new()
            }
        )
    })
}

/// Whether this drawing goes to the card. None = no card is wanted (CPU).
fn wants_card() -> bool {
    if let Some(f) = FORCE.with(Cell::get) {
        return f;
    }
    // the gap fill no longer forces the CPU: the card draws offscreen and its picture and depth are read back (`draw_memory`)
    if !cfg!(feature = "gpu") {
        return false;
    }
    match crate::settings::get("compute").as_str() {
        "cpu" => false,
        // the networks run on the server: the drawing is the one thing left for this device's card, so it always goes there
        "gpu" | "remote" => crate::local_card(),
        _ => {
            if !crate::local_card() {
                return false;
            }
            PLACES.with(|p| {
                let mut p = p.borrow_mut();
                p.draws += 1;
                if p.gpu.n < 3 {
                    true
                } else if p.cpu.n < 3 {
                    false
                } else {
                    let gpu_better = p.gpu.ms <= p.cpu.ms;
                    // every 60th drawing tries the other place, so a change of load is noticed
                    if p.draws.is_multiple_of(60) {
                        !gpu_better
                    } else {
                        gpu_better
                    }
                }
            })
        }
    }
}

/// The software rasteriser's picture of the memory from the user's camera.
fn cpu_raster(
    mem: &Memory,
    cam: &Cam,
    gy: f64,
    wi: usize,
    hi: usize,
    shade_of: &dyn Fn(usize) -> f32,
) -> Raster {
    let mut ras = Raster::new(wi, hi);
    ras.classes = crate::settings::on("cleanfill") && crate::clean::needs_classes();
    let proj = |q: [f32; 3]| -> Option<[f32; 3]> {
        let (sx, sy, fwd) = cam.project(q[0] as f64, q[1] as f64 - gy, q[2] as f64)?;
        Some([sx as f32, sy as f32, fwd as f32])
    };
    // the cleaning network's polygons first: a real picture wins over them wherever both are within half a metre
    let nf = mem.fills.len();
    for (j, fr) in mem.fills.iter().enumerate() {
        ras.mesh(j as u8, FILL_SHADE, &fr.mesh, &proj);
    }
    for (k, fr) in mem.frames.iter().enumerate() {
        let shade = shade_of(k);
        ras.mesh((nf + k) as u8, shade, &fr.mesh, &proj);
    }
    ras
}

/// Polygons of the cleaning network are drawn a little darker than the newest real picture.
const FILL_SHADE: f32 = 0.85;
/// How many fill meshes are kept (each is one view's filled holes).
const FILLS_KEPT: usize = 16;

/// Turns what the cleaning network filled in one drawing into polygons in the world: one vertex per cell of the network's working grid
/// (the filled cells and the drawn cells beside them), two triangles per square that has a filled corner and no depth jump on its edges,
/// so the filled surface hangs together with the surfaces around the hole.
fn fill_mesh(g: &crate::clean::FillGeom, cam: &Cam, gy: f64) -> Mesh {
    let (nx, ny) = (g.lw, g.lh);
    let mut mesh = Mesh {
        nx,
        ny,
        v: vec![Vtx::default(); nx * ny],
        cut_r: vec![false; nx * ny],
        cut_d: vec![false; nx * ny],
        skip: vec![true; nx * ny],
    };
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            if i + 1 < nx {
                mesh.cut_r[k] = edge_cut(&g.z, nx, ny, i, j, 1, 0);
            }
            if j + 1 < ny {
                mesh.cut_d[k] = edge_cut(&g.z, nx, ny, i, j, 0, 1);
            }
            let z = g.z[k];
            if !z.is_finite() {
                continue;
            }
            let (sx, sy) = (
                (i as f64 + 0.5) * g.w as f64 / nx as f64,
                (j as f64 + 0.5) * g.h as f64 / ny as f64,
            );
            let p = cam.unproject(sx, sy, z as f64);
            mesh.v[k] = Vtx {
                p: [p[0] as f32, (p[1] + gy) as f32, p[2] as f32],
                col: g.col[k],
                g: 3,
                ok: true,
            };
        }
    }
    // only squares that hold something the network made are drawn (the others are the real pictures' own surfaces)
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let at = |a: usize, b: usize| b * nx + a;
            let any = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)]
                .iter()
                .any(|&c| g.filled[c]);
            mesh.skip[at(i, j)] = !any;
        }
    }
    mesh
}

/// Draws the polygons of a fill into the picture the network just looked at (`px` colours, `zb` view distances, both `w` x `h`), so the
/// hole is closed in this drawing and not only in the next one. Real surfaces nearer than the fill stay on top.
fn paint_fill(
    px: &mut Vec<u8>,
    zb: &mut Vec<f32>,
    (w, h): (usize, usize),
    g: &crate::clean::FillGeom,
    cam: &Cam,
) {
    let Some(gy) = MEM.with(|m| m.borrow().as_ref().map(|mem| mem.grid.ground_y as f64)) else {
        return;
    };
    let mesh = fill_mesh(g, cam, gy);
    if mesh.is_empty() {
        return;
    }
    let mut ras = Raster::from_parts(w, h, std::mem::take(px), std::mem::take(zb));
    let proj = |q: [f32; 3]| -> Option<[f32; 3]> {
        let (sx, sy, fwd) = cam.project(q[0] as f64, q[1] as f64 - gy, q[2] as f64)?;
        Some([sx as f32, sy as f32, fwd as f32])
    };
    ras.mesh(0, FILL_SHADE, &mesh, &proj);
    *px = ras.px;
    *zb = ras.zb;
}

/// Keeps the polygons of one drawing's fill (see `fill_mesh`), seen from `cam`.
fn store_fill(geom: Option<crate::clean::FillGeom>, cam: &Cam) {
    let Some(g) = geom else { return };
    MEM.with(|m| {
        let mut m = m.borrow_mut();
        let Some(mem) = m.as_mut() else { return };
        let mesh = fill_mesh(&g, cam, mem.grid.ground_y as f64);
        if mesh.is_empty() {
            return;
        }
        mem.fills.push_back(Frame {
            mesh,
            veh_pack: None,
            pair_v: None,
            #[cfg(feature = "gpu")]
            gpu: RefCell::new(None),
        });
        while mem.fills.len() > FILLS_KEPT {
            mem.fills.pop_front();
        }
    });
}

/// The patches of the last pictures seen from the user's camera, drawn with a depth test (the nearest surface wins; a newer picture wins
/// over an older one within half a metre). False when there is nothing to draw yet.
fn draw_memory(ctx: &CanvasRenderingContext2d, w: f64, h: f64, use_card: bool) -> bool {
    let t0 = crate::now();
    let (wi, hi) = (w as usize, h as usize);
    let (yaw_off, tilt, dist) = VIEW.with(|v| {
        let v = v.borrow();
        (v.yaw_off, v.tilt, v.dist)
    });
    let fill = crate::settings::on("cleanfill");
    let gpu_canvas: HtmlCanvasElement = el("fsd-render-gpu");
    let drawn = MEM.with(|m| {
        let m = m.borrow();
        let mem = m.as_ref()?;
        if mem.frames.iter().all(|f| f.mesh.is_empty()) {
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
        let n = mem.frames.len();
        let shade_of = |k: usize| (1.0 - 0.06 * (n - 1 - k) as f32).max(0.55);
        if use_card {
            #[cfg(feature = "gpu")]
            {
                if fill {
                    // the card draws into a texture; its colours and depth are read back, the cleaning network fills the gaps
                    // on the CPU and the result goes on the 2D canvas (`finish_fill`)
                    if FILL_BUSY.with(Cell::get) {
                        FILL_AGAIN.with(|a| a.set(true));
                        return Some((Drawn::Skip, mem.pos, mem.yaw_deg, cam, 0, n));
                    }
                    let r = with_card_scene(
                        &gpu_canvas,
                        mem,
                        &cam,
                        gy,
                        (w, h),
                        &shade_of,
                        |v, cu, pics| {
                            let tris = pics.iter().map(|p| p.0.tris()).sum::<usize>();
                            {
                                let cu = crate::gpu_mesh::CamUniform {
                                    classes: crate::clean::needs_classes(),
                                    ..*cu
                                };
                                v.draw_offscreen_with_depth(&cu, pics).map(|r| (r, tris))
                            }
                        },
                    );
                    return Some(match r {
                        Ok(((c, d), tris)) => {
                            (Drawn::Fill(c, d), mem.pos, mem.yaw_deg, cam, tris, n)
                        }
                        Err(e) => {
                            crate::status(&e, true);
                            (Drawn::Card, mem.pos, mem.yaw_deg, cam, 0, n)
                        }
                    });
                }
                let count = match draw_on_card(&gpu_canvas, mem, &cam, gy, (w, h), &shade_of) {
                    Ok(c) => c,
                    Err(e) => {
                        crate::status(&e, true);
                        0
                    }
                };
                return Some((Drawn::Card, mem.pos, mem.yaw_deg, cam, count, n));
            }
            #[cfg(not(feature = "gpu"))]
            {
                crate::status("This build has no WebGPU for the Render view.", true);
                return Some((Drawn::Card, mem.pos, mem.yaw_deg, cam, 0, n));
            }
        }
        let mut ras = cpu_raster(mem, &cam, gy, wi, hi, &shade_of);
        let mut geom = None;
        if fill {
            match crate::clean::fill_gaps(&mut ras.px, &ras.zb, wi, hi) {
                Ok(g) => {
                    if let Some(f) = &g {
                        paint_fill(&mut ras.px, &mut ras.zb, (wi, hi), f, &cam);
                    }
                    geom = g;
                }
                Err(e) => crate::status(&e, true),
            }
        }
        let (px, count) = (ras.px, ras.tris);
        Some((Drawn::Cpu(px, geom), mem.pos, mem.yaw_deg, cam, count, n))
    });
    let Some((out, pos, rider_yaw, cam, count, frames)) = drawn else {
        let _ = gpu_canvas.class_list().remove_1("used");
        return false;
    };
    match out {
        Drawn::Skip => return true,
        Drawn::Cpu(px, geom) => {
            store_fill(geom, &cam);
            let _ = gpu_canvas.class_list().remove_1("used");
            if let Ok(img) = crate::image_data(&px, wi as u32, hi as u32) {
                let _ = ctx.put_image_data(&img, 0.0, 0.0);
            }
        }
        Drawn::Card => {
            let _ = gpu_canvas.class_list().add_1("used");
        }
        #[cfg(feature = "gpu")]
        Drawn::Fill(colour, depth) => {
            FILL_BUSY.with(|b| b.set(true));
            let ctx = ctx.clone();
            let canvas = gpu_canvas.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let read = async {
                    let px = colour.read().await?;
                    let zb = depth.read().await?;
                    Ok::<_, String>((px, zb))
                };
                match read.await {
                    Ok((mut px, mut zb)) => {
                        match crate::clean::fill_gaps(&mut px, &zb, wi, hi) {
                            Ok(g) => {
                                if let Some(f) = &g {
                                    paint_fill(&mut px, &mut zb, (wi, hi), f, &cam);
                                }
                                store_fill(g, &cam)
                            }
                            Err(e) => crate::status(&e, true),
                        }
                        if ON.with(Cell::get) {
                            let _ = canvas.class_list().remove_1("used");
                            if let Ok(img) = crate::image_data(&px, wi as u32, hi as u32) {
                                let _ = ctx.put_image_data(&img, 0.0, 0.0);
                            }
                            finish_draw(
                                &ctx,
                                true,
                                crate::now() - t0,
                                &cam,
                                pos,
                                rider_yaw,
                                count,
                                frames,
                            );
                        }
                    }
                    Err(e) => crate::status(&e, true),
                }
                FILL_BUSY.with(|b| b.set(false));
                if FILL_AGAIN.with(|a| a.replace(false)) {
                    schedule();
                }
            });
            return true;
        }
    }
    finish_draw(
        ctx,
        use_card,
        crate::now() - t0,
        &cam,
        pos,
        rider_yaw,
        count,
        frames,
    );
    true
}

/// What one drawing of the memory produced.
enum Drawn {
    /// RGBA of the software rasteriser (gaps already filled when that is on)
    Cpu(Vec<u8>, Option<crate::clean::FillGeom>),
    /// the card drew to its canvas
    Card,
    /// the card drew into a texture: colours and depth wait to be read, the gaps are filled afterwards
    #[cfg(feature = "gpu")]
    Fill(crate::gpu_mesh::Readback, crate::gpu_mesh::DepthReadback),
    /// a drawing is still being filled, nothing new was drawn
    Skip,
}

/// The statistics of a drawing and the rider's arrow on top of it.
#[allow(clippy::too_many_arguments)]
fn finish_draw(
    ctx: &CanvasRenderingContext2d,
    use_card: bool,
    ms: f64,
    cam: &Cam,
    pos: [f64; 3],
    rider_yaw: f64,
    count: usize,
    frames: usize,
) {
    PLACES.with(|p| {
        let mut p = p.borrow_mut();
        p.last_gpu = use_card;
        if use_card {
            // the page's own cost plus the card's finishing time of the drawing before: whichever is longer limits the frame rate
            #[cfg(feature = "gpu")]
            let card_ms = GPUVIEW.with(|v| v.borrow().as_ref().map_or(0.0, |v| v.last_gpu_ms()));
            #[cfg(not(feature = "gpu"))]
            let card_ms = 0.0;
            p.gpu.add(ms.max(card_ms));
        } else {
            p.cpu.add(ms);
        }
    });
    // the rider: an arrowhead on the ground pointing the way it travels
    let (s, c) = rider_yaw.to_radians().sin_cos();
    let (px, pz) = (pos[0], pos[2]);
    let at = |right: f64, fwd: f64| {
        cam.project(px + right * c + fwd * s, 0.02, pz - right * s + fwd * c)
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
    DRAW_MS.with(|m| m.set(ms));
    DRAW_CELLS.with(|m| m.set((count, frames)));
}

/// Uploads what is new and hands the scene (camera numbers, pictures oldest first) to `f` with the card's view.
#[cfg(feature = "gpu")]
fn with_card_scene<R>(
    canvas: &HtmlCanvasElement,
    mem: &Memory,
    cam: &Cam,
    gy: f64,
    (w, h): (f64, f64),
    shade_of: &dyn Fn(usize) -> f32,
    f: impl FnOnce(
        &mut crate::gpu_mesh::View,
        &crate::gpu_mesh::CamUniform,
        &[(&crate::gpu_mesh::MeshGpu, f32, f32)],
    ) -> Result<R, String>,
) -> Result<R, String> {
    use crate::gpu_mesh::{CamUniform, View};
    let Some(card) = crate::net::card_now() else {
        return Err("The graphics card is not started yet (WebGPU for the Render view).".into());
    };
    GPUVIEW.with(|v| {
        let mut v = v.borrow_mut();
        if v.is_none() {
            *v = Some(View::new(card, canvas.clone())?);
        }
        let view = v.as_mut().expect("view");
        let n = mem.frames.len();
        for fr in mem.frames.iter().chain(&mem.fills) {
            if fr.gpu.borrow().is_none() {
                *fr.gpu.borrow_mut() = Some(view.upload(&fr.mesh));
            }
        }
        let guards: Vec<_> = mem.frames.iter().map(|f| f.gpu.borrow()).collect();
        let fill_guards: Vec<_> = mem.fills.iter().map(|f| f.gpu.borrow()).collect();
        let nf = fill_guards.len();
        // the cleaning network's polygons are older than every real picture (a real surface wins within half a metre)
        let mut pics: Vec<(&crate::gpu_mesh::MeshGpu, f32, f32)> = fill_guards
            .iter()
            .enumerate()
            .filter_map(|(j, g)| {
                g.as_ref()
                    .and_then(|x| x.as_ref())
                    .map(|m| (m, FILL_SHADE, 0.5 * (n + nf - j) as f32))
            })
            .collect();
        pics.extend(guards.iter().enumerate().filter_map(|(k, g)| {
            g.as_ref()
                .and_then(|x| x.as_ref())
                .map(|m| (m, shade_of(k), 0.5 * (n - 1 - k) as f32))
        }));
        let cu = CamUniform {
            c: [cam.c[0] as f32, cam.c[1] as f32, cam.c[2] as f32],
            f: cam.f as f32,
            fh: [cam.fh[0] as f32, cam.fh[1] as f32],
            rh: [cam.rh[0] as f32, cam.rh[1] as f32],
            sin_t: cam.sin_t as f32,
            cos_t: cam.cos_t as f32,
            cx: cam.cx as f32,
            cy: cam.cy as f32,
            w: w as f32,
            h: h as f32,
            ground_y: gy as f32,
            classes: false,
        };
        f(view, &cu, &pics)
    })
}

/// One drawing on the card, to the canvas.
#[cfg(feature = "gpu")]
fn draw_on_card(
    canvas: &HtmlCanvasElement,
    mem: &Memory,
    cam: &Cam,
    gy: f64,
    (w, h): (f64, f64),
    shade_of: &dyn Fn(usize) -> f32,
) -> Result<usize, String> {
    if canvas.width() != w as u32 || canvas.height() != h as u32 {
        canvas.set_width(w as u32);
        canvas.set_height(h as u32);
    }
    with_card_scene(canvas, mem, cam, gy, (w, h), shade_of, |v, cu, pics| {
        v.draw(cu, pics)
    })
}

/// Test hook: the memory seen from the user's camera as RGBA bytes (w x h x 4, alpha 0 where nothing is drawn), from the card
/// (`"gpu"`, an offscreen texture read back: a headless browser does not show WebGPU canvases) or from the CPU rasteriser (`"cpu"`).
#[wasm_bindgen]
pub async fn render_pixels(place: String, w: u32, h: u32) -> Result<Vec<u8>, JsValue> {
    let (wf, hf) = (w as f64, h as f64);
    let (yaw_off, tilt, dist) = VIEW.with(|v| {
        let v = v.borrow();
        (v.yaw_off, v.tilt, v.dist)
    });
    let scene = |mem: &Memory| {
        let cam = Cam::new(
            [mem.pos[0], mem.pos[2]],
            mem.yaw_deg + yaw_off,
            tilt,
            dist,
            wf,
            hf,
        );
        (cam, mem.grid.ground_y as f64, mem.frames.len())
    };
    let fill = place.ends_with("-fill");
    let place = place.trim_end_matches("-fill").to_string();
    if place != "gpu" {
        return MEM.with(|m| {
            let m = m.borrow();
            let mem = m
                .as_ref()
                .ok_or_else(|| JsValue::from_str("no memory yet"))?;
            let (cam, gy, n) = scene(mem);
            let shade_of = |k: usize| (1.0 - 0.06 * (n - 1 - k) as f32).max(0.55);
            let mut ras = cpu_raster(mem, &cam, gy, w as usize, h as usize, &shade_of);
            if fill {
                if let Some(g) =
                    crate::clean::fill_gaps(&mut ras.px, &ras.zb, w as usize, h as usize)
                        .map_err(|e| JsValue::from_str(&e))?
                {
                    paint_fill(&mut ras.px, &mut ras.zb, (w as usize, h as usize), &g, &cam);
                }
            }
            Ok(ras.px)
        });
    }
    #[cfg(feature = "gpu")]
    {
        crate::net::card().await?;
        if fill {
            let (c, d) = MEM
                .with(|m| {
                    let m = m.borrow();
                    let mem = m.as_ref().ok_or_else(|| "no memory yet".to_string())?;
                    let (cam, gy, n) = scene(mem);
                    let shade_of = |k: usize| (1.0 - 0.06 * (n - 1 - k) as f32).max(0.55);
                    let canvas: HtmlCanvasElement = el("fsd-render-gpu");
                    with_card_scene(
                        &canvas,
                        mem,
                        &cam,
                        gy,
                        (wf, hf),
                        &shade_of,
                        |v, cu, pics| {
                            let cu = crate::gpu_mesh::CamUniform {
                                classes: crate::clean::needs_classes(),
                                ..*cu
                            };
                            v.draw_offscreen_with_depth(&cu, pics)
                        },
                    )
                })
                .map_err(|e| JsValue::from_str(&e))?;
            let mut px = c.read().await.map_err(|e| JsValue::from_str(&e))?;
            let mut zb = d.read().await.map_err(|e| JsValue::from_str(&e))?;
            if let Some(g) = crate::clean::fill_gaps(&mut px, &zb, w as usize, h as usize)
                .map_err(|e| JsValue::from_str(&e))?
            {
                let cam = MEM
                    .with(|m| m.borrow().as_ref().map(|mem| scene(mem).0))
                    .ok_or_else(|| JsValue::from_str("no memory yet"))?;
                paint_fill(&mut px, &mut zb, (w as usize, h as usize), &g, &cam);
            }
            return Ok(px);
        }
        let rb = MEM
            .with(|m| {
                let m = m.borrow();
                let mem = m.as_ref().ok_or_else(|| "no memory yet".to_string())?;
                let (cam, gy, n) = scene(mem);
                let shade_of = |k: usize| (1.0 - 0.06 * (n - 1 - k) as f32).max(0.55);
                let canvas: HtmlCanvasElement = el("fsd-render-gpu");
                with_card_scene(
                    &canvas,
                    mem,
                    &cam,
                    gy,
                    (wf, hf),
                    &shade_of,
                    |v, cu, pics| v.draw_offscreen(cu, pics),
                )
            })
            .map_err(|e| JsValue::from_str(&e))?;
        rb.read().await.map_err(|e| JsValue::from_str(&e))
    }
    #[cfg(not(feature = "gpu"))]
    Err(JsValue::from_str("this build has no WebGPU"))
}

#[cfg(test)]
mod cam_tests {
    use super::*;

    // Biff: fill the holes with polygons that connect to the existing ones. Limits written before: unproject undoes project to 1e-6 m;
    // a hole of 2 x 2 cells inside a drawn wall (cells at 5 m, the hole's depth 5.2 m from the net) becomes the 9 grid squares that touch
    // it, all of them triangles (no cut between the net's surface and the wall); seen from the camera that made it, the polygons cover
    // every pixel of the hole's middle.
    #[test]
    fn a_filled_hole_becomes_polygons_that_join_the_surface_around_it() {
        let cam = Cam::new([0.0, 0.0], 30.0, 20.0, 8.0, 400.0, 300.0);
        let p = [1.3, 2.1, 5.2];
        let (sx, sy, fwd) = cam.project(p[0], p[1], p[2]).expect("in front");
        let q = cam.unproject(sx, sy, fwd);
        assert!(
            p.iter().zip(&q).all(|(a, b)| (a - b).abs() < 1e-6),
            "{p:?} {q:?}"
        );

        let (lw, lh) = (6usize, 6usize);
        let mut z = vec![f32::NAN; lw * lh];
        let mut filled = vec![false; lw * lh];
        for j in 1..5 {
            for i in 1..5 {
                let inner = (2..4).contains(&i) && (2..4).contains(&j);
                z[j * lw + i] = if inner { 5.2 } else { 5.0 };
                filled[j * lw + i] = inner;
            }
        }
        let g = crate::clean::FillGeom {
            w: 400,
            h: 300,
            lw,
            lh,
            z,
            col: vec![[90, 80, 70]; lw * lh],
            filled,
        };
        let mesh = fill_mesh(&g, &cam, 0.0);
        let ok = (0..lh - 1)
            .flat_map(|j| (0..lw - 1).map(move |i| (i, j)))
            .filter(|&(i, j)| mesh.cell_ok(i, j))
            .count();
        assert_eq!(ok, 9, "squares with triangles");
        let mut ras = crate::mesh::Raster::new(400, 300);
        let proj = |q: [f32; 3]| {
            cam.project(q[0] as f64, q[1] as f64, q[2] as f64)
                .map(|(x, y, d)| [x as f32, y as f32, d as f32])
        };
        ras.mesh(0, 1.0, &mesh, &proj);
        // the middle of the hole: the screen area of cells (2..4) x (2..4), shrunk by a quarter of a cell
        let (cw, ch) = (400.0 / lw as f32, 300.0 / lh as f32);
        let mut missing = 0;
        for y in ((2.0 * ch + ch / 4.0) as usize)..((4.0 * ch - ch / 4.0) as usize) {
            for x in ((2.0 * cw + cw / 4.0) as usize)..((4.0 * cw - cw / 4.0) as usize) {
                if ras.px[(y * 400 + x) * 4 + 3] == 0 {
                    missing += 1;
                }
            }
        }
        assert_eq!(missing, 0, "pixels of the hole not covered");
    }

    fn on_screen(cam: &Cam, p: [f64; 3], w: f64, h: f64) -> bool {
        cam.project(p[0], p[1], p[2])
            .is_some_and(|(x, y, _)| x >= 0.0 && x <= w && y >= 0.0 && y <= h)
    }

    // Biff (13 Dec 2026): "tilt as much as needed to see the entire render, not more, not a fixed degree".
    // Limits written before: the limit is the elevation of the highest point from the camera (a point 15 m up, 10 m ahead, eye 1.4 m:
    // atan2(13.6, 10) = 53.7 deg within 0.1), at exactly that tilt the point is on the screen row of the view axis (cy) within 1 px and
    // at a tilt of the old range (15..89 below the horizon) it is not on the screen; points behind the camera or below the eye give 0;
    // no constant: a point 40 m up gives a different, larger value.
    #[test]
    fn the_up_limit_is_what_the_highest_point_needs() {
        let (w, h) = (1453.0, 669.0);
        let eye = [0.0, EYE_M, -8.0];
        let wall = [0.0, 15.0, 10.0];
        let lim = up_limit(
            [wall, [0.0, 3.0, 5.0], [0.0, 50.0, -30.0]].into_iter(),
            eye,
            [0.0, 1.0],
        );
        let want = ((15.0 - EYE_M) / (10.0 + 8.0f64)).atan().to_degrees();
        assert!((lim - want).abs() < 0.1, "limit {lim}, wanted {want}");
        let cam = Cam::new([0.0, 0.0], 0.0, -lim, 8.0, w, h);
        let (_, sy, _) = cam.project(wall[0], wall[1], wall[2]).expect("in front");
        assert!(
            (sy - cam.cy).abs() < 1.0,
            "row {sy} against the axis row {}",
            cam.cy
        );
        assert!(
            (15..=89).all(|t| !on_screen(
                &Cam::new([0.0, 0.0], 0.0, t as f64, 8.0, w, h),
                wall,
                w,
                h
            )),
            "the old range already showed it"
        );
        assert_eq!(
            up_limit(
                [[0.0, 0.5, 10.0], [0.0, 20.0, -20.0]].into_iter(),
                eye,
                [0.0, 1.0]
            ),
            0.0
        );
        let taller = up_limit([[0.0, 40.0, 10.0]].into_iter(), eye, [0.0, 1.0]);
        assert!(taller > lim + 5.0, "{taller} against {lim}");
    }

    #[test]
    fn the_camera_never_goes_under_eye_height_and_the_default_view_is_unchanged() {
        for t in (-85..=89).step_by(4) {
            for d in [3.0, 8.0, 45.0] {
                let c = Cam::new([0.0, 0.0], 30.0, t as f64, d, 800.0, 600.0);
                assert!(
                    c.c[1] >= EYE_M - 1e-12,
                    "tilt {t} dist {d}: camera at {}",
                    c.c[1]
                );
            }
        }
        let c = Cam::new([0.0, 0.0], 0.0, DEF_TILT, DEF_DIST, 800.0, 600.0);
        let (st, ct) = DEF_TILT.to_radians().sin_cos();
        assert!((c.c[1] - st * DEF_DIST).abs() < 1e-12 && (c.c[2] + ct * DEF_DIST).abs() < 1e-12);
    }

    #[test]
    fn looking_up_moves_the_horizon_down_the_screen_continuously() {
        // a far point at the camera's own height: its screen row falls as the axis turns up
        let row = |t: f64| {
            Cam::new([0.0, 0.0], 0.0, t, 8.0, 800.0, 600.0)
                .project(0.0, EYE_M, 60.0)
                .map(|p| p.1)
        };
        let (a, b, c) = (row(0.0).unwrap(), row(-20.0).unwrap(), row(-40.0).unwrap());
        assert!(a < b && b < c, "{a} {b} {c}");
    }
}
