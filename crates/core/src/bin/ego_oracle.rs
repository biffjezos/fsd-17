//! Oracle check of the ego-motion estimator (`ego.rs`) against rendered walks with EXACT camera motion and exact depth.
//!   cargo run --release -p birdseye-core --bin ego_oracle -- <dir made by DUMP=1 tools/make_walk_videos.py> [--check]
//! For every clip and every depth variant it integrates the estimated motion over the whole clip and compares with the truth:
//! rotation (geodesic angle at the end, net yaw / pitch error, RMS error per step) and translation (path length, final position, heading).
//! With --check it exits non-zero when a limit decided BEFORE the first run is missed (see LIMITS).

use birdseye_core::ego::{angle_of, Depth, Estimator};
use birdseye_core::vo::Gray;
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
struct Meta {
    w: usize,
    h: usize,
    fps: f64,
    n: usize,
    hfov: f64,
    dw: usize,
    dh: usize,
}
#[derive(Deserialize)]
struct Pose {
    pos: [f64; 3],
    #[serde(default)]
    yaw: f64,
    #[serde(default)]
    pitch: f64,
    #[serde(default)]
    roll: f64,
    /// optional camera-to-world rotation (camera axes x right, y up, z forward); replaces yaw / pitch / roll (real datasets with ground-truth poses)
    #[serde(default)]
    r: Option<M3>,
}

type M3 = [[f64; 3]; 3];
fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
fn tr(a: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}
fn ap(a: &M3, v: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}
/// camera-to-world rotation of the renderer: Ry(yaw) Rx(pitch down) Rz(roll), degrees
fn rot(yaw: f64, pitch: f64, roll: f64) -> M3 {
    let (y, p, r) = (yaw.to_radians(), pitch.to_radians(), roll.to_radians());
    let ry = [
        [y.cos(), 0.0, y.sin()],
        [0.0, 1.0, 0.0],
        [-y.sin(), 0.0, y.cos()],
    ];
    let rx = [
        [1.0, 0.0, 0.0],
        [0.0, p.cos(), p.sin()],
        [0.0, -p.sin(), p.cos()],
    ];
    let rz = [
        [r.cos(), r.sin(), 0.0],
        [-r.sin(), r.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ];
    mul(&mul(&ry, &rx), &rz)
}
fn pose_rot(p: &Pose) -> M3 {
    p.r.unwrap_or_else(|| rot(p.yaw, p.pitch, p.roll))
}
/// Heading (yaw, right positive) and pitch (up positive) of the optical axis of camera-to-world `r`, degrees.
fn aim(r: &M3) -> (f64, f64) {
    let f = ap(r, &[0.0, 0.0, 1.0]);
    (f[0].atan2(f[2]).to_degrees(), f[1].asin().to_degrees())
}
/// Roll of camera-to-world `r` about its optical axis, degrees: the angle of the camera's up axis against world up, seen from behind (0 = upright).
fn roll_of(r: &M3) -> f64 {
    // world up = y; camera x axis vertical part vs camera y axis vertical part
    r[1][0].atan2(r[1][1]).to_degrees()
}
fn wrap(a: f64) -> f64 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}
fn norm(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Exact,
    /// the network overshoots near range and has a smooth scale error: z' = 1.5 z
    Scale15,
    /// smooth multiplicative depth noise of about +-15 %, plus the 6 m floor of the outdoor network
    Noisy,
    /// the depth of the first frame of each group of 12 is used for the whole group (a depth network that is slower than the camera)
    Stale12,
    /// the REAL depth network (the page's Rust network run on the clip frames by tools/dump_net_depth.mjs, `depthnet.f32`), every frame
    Net,
    /// the real network, but only on every 12th frame (it is slower than the camera)
    NetStale12,
}
impl Variant {
    fn name(self) -> &'static str {
        match self {
            Variant::Exact => "exact depth",
            Variant::Scale15 => "depth x1.5",
            Variant::Noisy => "noisy+floor",
            Variant::Stale12 => "stale 12",
            Variant::Net => "net depth",
            Variant::NetStale12 => "net stale 12",
        }
    }
}

fn bend(z: f32, u: usize, v: usize, k: usize, var: Variant) -> f32 {
    match var {
        Variant::Exact | Variant::Stale12 | Variant::Net | Variant::NetStale12 => z,
        Variant::Scale15 => z * 1.5,
        Variant::Noisy => {
            if z <= 0.0 {
                return z;
            }
            // smooth field of +-15 % that changes with position and a little with time
            let a = (u as f32 * 0.21 + k as f32 * 0.05).sin()
                * (v as f32 * 0.17 - k as f32 * 0.03).cos();
            (z * (1.0 + 0.15 * a)).max(6.0)
        }
    }
}

struct Row {
    clip: String,
    var: Variant,
    rot_end: f64,
    yaw_err: f64,
    pitch_err: f64,
    rot_rms: f64,
    /// RMS over all 2 s windows of the error of the rotation between the window's first and last picture (deg)
    rot_2s: f64,
    path_true: f64,
    path_est: f64,
    path_scaled_err: f64,
    end_err: f64,
    heading_err: f64,
    inl: f64,
    px: f64,
}

fn run(dir: &Path, name: &str, var: Variant) -> Option<Row> {
    let mut m: Meta = serde_json::from_slice(&fs::read(dir.join("meta.json")).ok()?).ok()?;
    // NMAX=<k>: only the first k frames (for a clip whose last frames are known to contain real motion)
    if let Some(k) = std::env::var("NMAX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        m.n = m.n.min(k);
    }
    let gray = fs::read(dir.join("gray.u8")).ok()?;
    let net = matches!(var, Variant::Net | Variant::NetStale12);
    let big = std::env::var("NETSIZE").is_ok_and(|v| v == "266");
    let dbytes = fs::read(dir.join(match (net, big) {
        (true, true) => "depthnet266.f32",
        (true, false) => "depthnet.f32",
        _ => "depth.f32",
    }))
    .ok()?;
    let depth: Vec<f32> = dbytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let poses: Vec<Pose> = serde_json::from_slice(&fs::read(dir.join("pose.json")).ok()?).ok()?;
    let (dw, dh) = if net {
        if big {
            (266, 266)
        } else {
            (196, 196)
        }
    } else {
        (m.dw, m.dh)
    };
    let (fsz, dsz) = (m.w * m.h, dw * dh);
    // STRIDE=k: only every k-th frame is used (a slower camera / processing rate)
    let stride: usize = std::env::var("STRIDE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    if gray.len() < fsz * m.n || depth.len() < dsz * m.n {
        return None;
    }
    let mut est = Estimator::new(m.hfov as f32);
    if let Some(v) = std::env::var("REL_ERR").ok().and_then(|v| v.parse().ok()) {
        est.rel_err = v;
    }
    // world pose of the estimate, starting at the true first pose
    // PREDICT=1: motion prediction (constant velocity) for the point search and the fit
    est.predict = std::env::var("PREDICT").is_ok();
    if let Some(v) = std::env::var("LEVELS").ok().and_then(|v| v.parse().ok()) {
        est.levels = v;
    }
    if let Some(v) = std::env::var("WINR").ok().and_then(|v| v.parse().ok()) {
        est.win = v;
    }
    if let Some(v) = std::env::var("GRID").ok().and_then(|v| {
        v.split_once('x')
            .map(|(a, b)| (a.to_string(), b.to_string()))
    }) {
        est.grid = (v.0.parse().unwrap_or(20), v.1.parse().unwrap_or(32));
    }
    if let Some(v) = std::env::var("XKEEP").ok().and_then(|v| v.parse().ok()) {
        est.x_keep = v;
    }
    // STILL=<px>: stillness gate (median movement below this = no motion)
    if let Some(v) = std::env::var("STILL").ok().and_then(|v| v.parse().ok()) {
        est.still_px = v;
    }
    // PRIOR=1: a GPS-like speed (the clip's mean speed, which is what a steady ride reads) ties the length of every step
    if std::env::var("PRIOR").is_ok() {
        let mut path = 0.0;
        for k in 1..m.n {
            path += norm(&[
                poses[k].pos[0] - poses[k - 1].pos[0],
                poses[k].pos[1] - poses[k - 1].pos[1],
                poses[k].pos[2] - poses[k - 1].pos[2],
            ]);
        }
        est.speed = Some((path / ((m.n - 1) as f64 / m.fps), stride as f64 / m.fps));
    }
    // GRAV=<gain per frame>: gravity fusion. `gravity.f32` (3 floats per frame: the measured up direction in camera axes) pulls roll and pitch of the
    // chained rotation toward the accelerometer (ego::fuse_up); the start rotation is taken from the first measurement.
    let grav: Option<(f64, Vec<f32>)> = std::env::var("GRAV")
        .ok()
        .and_then(|g| g.parse().ok())
        .and_then(|g| {
            let b = fs::read(dir.join("gravity.f32")).ok()?;
            Some((
                g,
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            ))
        });
    let up_at = |i: usize| -> Option<[f64; 3]> {
        let (_, v) = grav.as_ref()?;
        (3 * i + 2 < v.len()).then(|| [v[3 * i] as f64, v[3 * i + 1] as f64, v[3 * i + 2] as f64])
    };
    let mut r_est = match up_at(0) {
        Some(u) => birdseye_core::ego::rot_with_up(&u),
        None => pose_rot(&poses[0]),
    };
    let mut p_est = poses[0].pos;
    let (mut path_true, mut path_est) = (0.0, 0.0);
    let (mut sq, mut cnt) = (0.0, 0usize);
    let (mut inl, mut tracked, mut px) = (0usize, 0usize, 0.0);
    let mut steps = 0usize;
    // FAR=1: every depth pixel 300 m, i.e. a rotation-only reading of the flow (diagnostic)
    let far = std::env::var("FAR").is_ok();
    // STALE=<n>: the "stale" variants refresh the depth only every n-th picture (default 12)
    let stale_n: usize = std::env::var("STALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let mut disp_est = [0.0; 3];
    let mut ests = vec![];
    /// frame, (yaw, pitch), position, roll
    type SeriesRow = (usize, (f64, f64), [f64; 3], f64);
    let mut series: Vec<SeriesRow> = vec![];
    let mut rtrue_all: Vec<M3> = vec![pose_rot(&poses[0])];
    let mut rest_all: Vec<M3> = vec![r_est];
    for i in (0..m.n).step_by(stride) {
        let g = Gray::from_luma(m.w, m.h, &gray[i * fsz..(i + 1) * fsz]);
        let j = i / stride;
        let depth_i = if matches!(var, Variant::Stale12 | Variant::NetStale12)
            && !j.is_multiple_of(stale_n)
        {
            None
        } else {
            let z: Vec<f32> = depth[i * dsz..(i + 1) * dsz]
                .iter()
                .enumerate()
                .map(|(k, z)| {
                    if far {
                        300.0
                    } else {
                        bend(*z, k % dw, k / dw, i, var)
                    }
                })
                .collect();
            Some(Depth { w: dw, h: dh, z })
        };
        let step = est.push(g, depth_i);
        if i == 0 {
            continue;
        }
        let (a, b) = (&poses[i - stride], &poses[i]);
        let (ra, rb) = (pose_rot(a), pose_rot(b));
        path_true += norm(&[
            b.pos[0] - a.pos[0],
            b.pos[1] - a.pos[1],
            b.pos[2] - a.pos[2],
        ]);
        match step {
            Some(s) => {
                steps += 1;
                // true relative rotation (camera 1 -> camera 2) is rb^T ra
                let rel_true = mul(&tr(&rb), &ra);
                let e = angle_of(&mul(&tr(&rel_true), &s.rot)).to_degrees();
                sq += e * e;
                cnt += 1;
                inl += s.inliers;
                tracked += s.tracked;
                px += s.rms_px;
                if std::env::var("STEPS").is_ok_and(|v| v == "all" || i % 40 == 5) {
                    let w = [
                        (s.rot[2][1] - s.rot[1][2]) / 2.0,
                        (s.rot[0][2] - s.rot[2][0]) / 2.0,
                        (s.rot[1][0] - s.rot[0][1]) / 2.0,
                    ];
                    let wt = [
                        (rel_true[2][1] - rel_true[1][2]) / 2.0,
                        (rel_true[0][2] - rel_true[2][0]) / 2.0,
                        (rel_true[1][0] - rel_true[0][1]) / 2.0,
                    ];
                    let dp = [
                        a.pos[0] - b.pos[0],
                        a.pos[1] - b.pos[1],
                        a.pos[2] - b.pos[2],
                    ];
                    let tt = ap(&tr(&rb), &dp);
                    eprintln!("step {i}: omega est ({:+.5},{:+.5},{:+.5}) true ({:+.5},{:+.5},{:+.5}) rad | t est ({:+.4},{:+.4},{:+.4}) true ({:+.4},{:+.4},{:+.4}) | inl {}/{} rms {:.2}px", w[0], w[1], w[2], wt[0], wt[1], wt[2], s.t[0], s.t[1], s.t[2], tt[0], tt[1], tt[2], s.inliers, s.tracked, s.rms_px);
                }
                // integrate: R2 = R1 * rel^T, p2 = p1 + R1 * (camera translation)
                let c = s.camera_translation();
                let w = ap(&r_est, &c);
                p_est = [p_est[0] + w[0], p_est[1] + w[1], p_est[2] + w[2]];
                path_est += norm(&c);
                ests.push((c, r_est));
                r_est = mul(&r_est, &tr(&s.rot));
                if let (Some((gain, _)), Some(u)) = (grav.as_ref(), up_at(i)) {
                    r_est = birdseye_core::ego::fuse_up(&r_est, &u, *gain);
                }
            }
            None => {
                // no estimate: keep still (counted as a failure through the missing path)
                ests.push(([0.0; 3], r_est));
            }
        }
        series.push((i, aim(&r_est), p_est, roll_of(&r_est)));
        rtrue_all.push(rb);
        rest_all.push(r_est);
        disp_est = [
            p_est[0] - poses[0].pos[0],
            p_est[1] - poses[0].pos[1],
            p_est[2] - poses[0].pos[2],
        ];
    }
    if let Ok(prefix) = std::env::var("SERIES") {
        let mut out = String::from("frame t_s yaw_deg pitch_deg x y z roll_deg\n");
        for (i, (y, p), pos, roll) in &series {
            out += &format!(
                "{} {:.3} {:.3} {:.3} {:.4} {:.4} {:.4} {:.3}\n",
                i,
                *i as f64 / m.fps,
                y,
                p,
                pos[0],
                pos[1],
                pos[2],
                roll
            );
        }
        let _ = fs::write(
            format!("{prefix}.{name}.{}.txt", var.name().replace(' ', "_")),
            out,
        );
    }
    let win_s: f64 = std::env::var("WIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2.0);
    let win = ((win_s * m.fps) as usize / stride).max(1);
    let (mut s2, mut c2) = (0.0, 0usize);
    for i in 0..rtrue_all.len().saturating_sub(win) {
        let rel_t = mul(&tr(&rtrue_all[i]), &rtrue_all[i + win]);
        let rel_e = mul(&tr(&rest_all[i]), &rest_all[i + win]);
        let e = angle_of(&mul(&tr(&rel_t), &rel_e)).to_degrees();
        s2 += e * e;
        c2 += 1;
    }
    let last = poses.last()?;
    let r_true = pose_rot(last);
    let rot_end = angle_of(&mul(&tr(&r_true), &r_est)).to_degrees();
    let (ey, ep) = aim(&r_est);
    let (ty, tp) = aim(&r_true);
    let disp_true = [
        last.pos[0] - poses[0].pos[0],
        last.pos[1] - poses[0].pos[1],
        last.pos[2] - poses[0].pos[2],
    ];
    // as a speed reading from the GPS would: scale the whole estimated path so its length equals the true one
    let k = if path_est > 1e-9 {
        path_true / path_est
    } else {
        1.0
    };
    let end_vec = [
        disp_est[0] * k - disp_true[0],
        disp_est[1] * k - disp_true[1],
        disp_est[2] * k - disp_true[2],
    ];
    let heading_err = if norm(&disp_true) > 0.05 && norm(&disp_est) > 1e-6 {
        let dot: f64 = (0..3).map(|j| disp_true[j] * disp_est[j]).sum::<f64>()
            / (norm(&disp_true) * norm(&disp_est));
        dot.clamp(-1.0, 1.0).acos().to_degrees()
    } else {
        f64::NAN
    };
    let _ = m.fps;
    Some(Row {
        clip: name.to_string(),
        var,
        rot_end,
        yaw_err: wrap(ey - ty),
        pitch_err: ep - tp,
        rot_2s: if c2 > 0 {
            (s2 / c2 as f64).sqrt()
        } else {
            f64::NAN
        },
        rot_rms: if cnt > 0 {
            (sq / cnt as f64).sqrt()
        } else {
            f64::NAN
        },
        path_true,
        path_est,
        path_scaled_err: norm(&end_vec),
        end_err: norm(&[
            disp_est[0] - disp_true[0],
            disp_est[1] - disp_true[1],
            disp_est[2] - disp_true[2],
        ]),
        heading_err,
        inl: if tracked > 0 {
            100.0 * inl as f64 / tracked as f64
        } else {
            0.0
        },
        px: if steps > 0 {
            px / steps as f64
        } else {
            f64::NAN
        },
    })
}

/// Limits decided before the first run (10 Dec 2026), for the EXACT depth and for depth that is wrong in scale or noisy.
/// Rotation: net error over 10 s. Translation after the path length was scaled to the true one (what a GPS speed gives).
const LIMITS: &[(&str, f64, f64, f64)] = &[
    // clip, rotation at the end (deg), net yaw/pitch error (deg), final position error after speed scaling as a fraction of the path
    ("walk_straight", 3.0, 3.0, 0.15),
    ("walk_down", 3.0, 3.0, 0.15),
    ("walk_side", 3.0, 3.0, 0.15),
    ("walk_pan", 3.0, 3.0, 0.15),
    ("pan_only", 3.0, 3.0, 9.0),
    ("walk_sway", 3.0, 3.0, 0.15),
    ("flat_wall", 4.0, 4.0, 0.25),
];

/// DIAG=1: how well does the tracker follow the exact flow? Slope (1 = perfect) and mean error of the tracked points against the flow
/// that the true motion and depth predict.
fn diag(dir: &Path, name: &str) {
    use birdseye_core::vo::{corners, track, Pyr};
    let m: Meta = serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    let gray = fs::read(dir.join("gray.u8")).unwrap();
    let dbytes = fs::read(dir.join("depth.f32")).unwrap();
    let depth: Vec<f32> = dbytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let poses: Vec<Pose> =
        serde_json::from_slice(&fs::read(dir.join("pose.json")).unwrap()).unwrap();
    let (fsz, dsz) = (m.w * m.h, m.dw * m.dh);
    let f = (m.w as f64 / 2.0) / (m.hfov / 2.0).to_radians().tan();
    let (mut sxy, mut sxx, mut ex, mut ey, mut n, mut e2) = (0.0, 0.0, 0.0, 0.0, 0usize, 0.0);
    let (mut wsum_exact, mut wsum_track, mut tsum_exact, mut tsum_track, mut nsolve) =
        ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3], [0.0f64; 3], 0usize);
    for i in (1..m.n).step_by(7) {
        let a = Gray::from_luma(m.w, m.h, &gray[(i - 1) * fsz..i * fsz]);
        let b = Gray::from_luma(m.w, m.h, &gray[i * fsz..(i + 1) * fsz]);
        let (pa, pb) = (Pyr::new(a, 3), Pyr::new(b, 3));
        let pts = corners(pa.base(), 20, 32, 0, m.h);
        let moved = track(&pa, &pb, &pts);
        let (pa_, pb_) = (&poses[i - 1], &poses[i]);
        let (ra, rb) = (pose_rot(pa_), pose_rot(pb_));
        let rel = mul(&tr(&rb), &ra);
        let dp = [
            pa_.pos[0] - pb_.pos[0],
            pa_.pos[1] - pb_.pos[1],
            pa_.pos[2] - pb_.pos[2],
        ];
        let t = ap(&tr(&rb), &dp);
        let dep = Depth {
            w: m.dw,
            h: m.dh,
            z: depth[(i - 1) * dsz..i * dsz].to_vec(),
        };
        let (mut obs_e, mut obs_t) = (vec![], vec![]);
        for (p, q) in pts.iter().zip(moved) {
            let Some(q) = q else { continue };
            let off: f32 = std::env::var("LOOK")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
            let Some(z) = dep.at((p.0 + off) / m.w as f32, (p.1 + off) / m.h as f32) else {
                continue;
            };
            let z = z as f64;
            // pixel centres at +0.5, y up in camera axes
            let (x, y) = (
                (p.0 as f64 + 0.5 - m.w as f64 / 2.0) / f,
                -(p.1 as f64 + 0.5 - m.h as f64 / 2.0) / f,
            );
            let x1 = [x * z, y * z, z];
            let r = ap(&rel, &x1);
            let x2 = [r[0] + t[0], r[1] + t[1], r[2] + t[2]];
            let (u2, v2) = (
                x2[0] / x2[2] * f + m.w as f64 / 2.0 - 0.5,
                -(x2[1] / x2[2]) * f + m.h as f64 / 2.0 - 0.5,
            );
            let (fx_true, fy_true) = (u2 - p.0 as f64, v2 - p.1 as f64);
            let (fx, fy) = ((q.0 - p.0) as f64, (q.1 - p.1) as f64);
            obs_e.push(birdseye_core::ego::Obs {
                p: x1,
                q: (x2[0] / x2[2], x2[1] / x2[2]),
            });
            obs_t.push(birdseye_core::ego::Obs {
                p: x1,
                q: (
                    (q.0 as f64 + 0.5 - m.w as f64 / 2.0) / f,
                    -(q.1 as f64 + 0.5 - m.h as f64 / 2.0) / f,
                ),
            });
            sxy += fx * fx_true + fy * fy_true;
            sxx += fx_true * fx_true + fy_true * fy_true;
            ex += fx - fx_true;
            ey += fy - fy_true;
            e2 += (fx - fx_true).powi(2) + (fy - fy_true).powi(2);
            n += 1;
        }
        if let (Some(se), Some(st)) = (
            birdseye_core::ego::solve(&obs_e, f),
            birdseye_core::ego::solve(&obs_t, f),
        ) {
            let w = |r: &M3| {
                [
                    (r[2][1] - r[1][2]) / 2.0,
                    (r[0][2] - r[2][0]) / 2.0,
                    (r[1][0] - r[0][1]) / 2.0,
                ]
            };
            for k in 0..3 {
                wsum_exact[k] += w(&se.rot)[k] - w(&rel)[k];
                wsum_track[k] += w(&st.rot)[k] - w(&rel)[k];
                tsum_exact[k] += se.t[k] - t[k];
                tsum_track[k] += st.t[k] - t[k];
            }
            nsolve += 1;
        }
    }
    let nn = nsolve.max(1) as f64;
    println!("  solver bias per step (est - true), exact flow : omega ({:+.6},{:+.6},{:+.6}) rad  t ({:+.5},{:+.5},{:+.5}) m", wsum_exact[0] / nn, wsum_exact[1] / nn, wsum_exact[2] / nn, tsum_exact[0] / nn, tsum_exact[1] / nn, tsum_exact[2] / nn);
    println!("  solver bias per step (est - true), tracked flow: omega ({:+.6},{:+.6},{:+.6}) rad  t ({:+.5},{:+.5},{:+.5}) m", wsum_track[0] / nn, wsum_track[1] / nn, wsum_track[2] / nn, tsum_track[0] / nn, tsum_track[1] / nn, tsum_track[2] / nn);
    let _ = (&wsum_exact, &wsum_track, &tsum_exact, &tsum_track, nsolve);
    println!("{name}: tracker vs exact flow over {n} points: slope {:.4}, mean error ({:+.3}, {:+.3}) px, rms error {:.3} px", sxy / sxx, ex / n as f64, ey / n as f64, (e2 / n as f64).sqrt());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .expect("directory made by DUMP=1 tools/make_walk_videos.py");
    let check = args.iter().any(|a| a == "--check");
    let only = std::env::var("ONLY").ok();
    if std::env::var("DIAG").is_ok() {
        for n in fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().join("meta.json").exists())
        {
            let name = n.file_name().to_string_lossy().to_string();
            if only.as_deref().is_none_or(|o| o == name) {
                diag(&n.path(), &name);
            }
        }
        return;
    }
    let mut variants = vec![
        Variant::Exact,
        Variant::Scale15,
        Variant::Noisy,
        Variant::Stale12,
    ];
    if std::env::var("NET").is_ok() {
        variants = vec![Variant::Net, Variant::NetStale12];
    }
    let mut rows = vec![];
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("meta.json").exists())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    names.sort();
    for n in &names {
        if only.as_deref().is_some_and(|o| o != n) {
            continue;
        }
        for &v in &variants {
            if let Some(r) = run(&Path::new(dir).join(n), n, v) {
                rows.push(r);
            }
        }
    }
    println!(
        "{:<14} {:<12} {:>7} {:>7} {:>7} {:>8} {:>6} | {:>6} {:>6} {:>7} {:>7} {:>7} | {:>5} {:>5}",
        "clip",
        "depth",
        "rot end",
        "yaw",
        "pitch",
        "rms/step",
        "2s rms",
        "path",
        "est",
        "end err",
        "scaled",
        "heading",
        "inl%",
        "px"
    );
    println!(
        "{:<14} {:<12} {:>7} {:>7} {:>7} {:>8} {:>6} | {:>6} {:>6} {:>7} {:>7} {:>7} |",
        "", "", "deg", "deg", "deg", "deg", "deg", "m", "m", "m", "m", "deg"
    );
    let mut bad = 0;
    for r in &rows {
        println!(
            "{:<14} {:<12} {:>7.2} {:>7.2} {:>7.2} {:>8.3} {:>6.2} | {:>6.2} {:>6.2} {:>7.2} {:>7.2} {:>7.1} | {:>5.0} {:>5.2}",
            r.clip, r.var.name(), r.rot_end, r.yaw_err, r.pitch_err, r.rot_rms, r.rot_2s, r.path_true, r.path_est, r.end_err, r.path_scaled_err, r.heading_err, r.inl, r.px
        );
        if let Some(&(_, lr, ly, lt)) = LIMITS.iter().find(|l| l.0 == r.clip) {
            let rot_ok = r.rot_end <= lr && r.yaw_err.abs() <= ly && r.pitch_err.abs() <= ly;
            let tr_ok = r.path_true < 0.5 || r.path_scaled_err <= lt * r.path_true;
            if !(rot_ok && tr_ok) {
                bad += 1;
                println!(
                    "    ^ over the limit: rotation {}, translation {}",
                    if rot_ok { "ok" } else { "MISSED" },
                    if tr_ok { "ok" } else { "MISSED" }
                );
            }
        }
    }
    if check && bad > 0 {
        println!("{bad} rows over their limits");
        std::process::exit(1);
    }
}
