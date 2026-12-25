//! Ego-motion between two camera frames (plan step 3): the rotation and the metric translation of the camera.
//!
//! Input: the picture before and after, and the metric depth of the picture before (from the depth network, or from an oracle in
//! the tests). Points are tracked with the Lucas-Kanade tracker of `vo`; each tracked point gets its 3D position from its depth;
//! the camera motion is the (rotation, translation) that moves those 3D points onto where they were seen next. Because the
//! depth is metric the translation comes out in metres; a wrong depth SCALE changes only the length of the translation, never the
//! rotation. Camera axes everywhere: x right, y UP, z forward (the same as `tools/make_walk_videos.py`).
//!
//! This is geometry used as the pose estimator for the memory (step 4), not a replacement of the learned parts: the depth and the
//! segmentation that feed it are the networks.

// small dense linear algebra and pose maths written with index loops on purpose
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::vo::{corners, track_window, Gray, Pyr};

/// Metric z-depth (metres along the optical axis) over the whole picture, `w` x `h` samples, row 0 = top. 0 or not finite = unknown.
#[derive(Debug, Clone)]
pub struct Depth {
    pub w: usize,
    pub h: usize,
    pub z: Vec<f32>,
}

/// Depth taken for a point without a depth value (sky): far enough that it only constrains the rotation.
const FAR: f64 = 300.0;

impl Depth {
    /// Bilinear sample at the picture position (`u`, `v`) in 0..1 (left to right, top to bottom); `None` when unknown there.
    pub fn at(&self, u: f32, v: f32) -> Option<f32> {
        if self.w == 0 || self.h == 0 {
            return None;
        }
        let x = (u * self.w as f32 - 0.5).clamp(0.0, (self.w - 1) as f32);
        let y = (v * self.h as f32 - 0.5).clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let g = |xx: usize, yy: usize| self.z[yy * self.w + xx];
        let c = [g(x0, y0), g(x1, y0), g(x0, y1), g(x1, y1)];
        let w = [
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        ];
        // average of the known corners: at the edge of the sky a corner point must not be sent to infinity
        let (mut sum, mut wsum) = (0.0f32, 0.0f32);
        for (d, w) in c.iter().zip(w) {
            if d.is_finite() && *d > 0.0 {
                sum += d * w;
                wsum += w;
            }
        }
        (wsum > 1e-6).then_some(sum / wsum)
    }
}

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
fn apply(a: &M3, v: &V3) -> V3 {
    [0, 1, 2].map(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}
fn transpose(a: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}
const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Rotation matrix of the rotation vector `w` (Rodrigues).
pub fn exp_so3(w: &V3) -> M3 {
    let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    let k = if th < 1e-9 {
        [0.0, 0.0, 0.0]
    } else {
        [w[0] / th, w[1] / th, w[2] / th]
    };
    let (s, c) = (th.sin(), th.cos());
    let kx: M3 = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let kk = mul(&kx, &kx);
    let mut r = I3;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += s * kx[i][j] + (1.0 - c) * kk[i][j];
        }
    }
    r
}

fn cross(a: &V3, b: &V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Rotation (camera-to-world, world y up) that has the measured up direction `up` (unit or not, camera axes x right, y up, z forward)
/// as its own up: `r^T * (0,1,0) = up`. The heading is arbitrary (the minimal rotation is used). Start of a fused chain.
pub fn rot_with_up(up: &V3) -> M3 {
    let n = dot(up, up).sqrt();
    if n < 1e-9 {
        return I3;
    }
    let u = [up[0] / n, up[1] / n, up[2] / n];
    let y = [0.0, 1.0, 0.0];
    let a = cross(&u, &y);
    let s = dot(&a, &a).sqrt();
    if s < 1e-12 {
        return if u[1] > 0.0 {
            I3
        } else {
            exp_so3(&[std::f64::consts::PI, 0.0, 0.0])
        };
    }
    let th = s.atan2(dot(&u, &y));
    exp_so3(&[a[0] / s * th, a[1] / s * th, a[2] / s * th])
}

/// Gravity correction of a chained rotation. `r` is the camera-to-world rotation of the vision chain (world y up), `up_meas` the up direction
/// measured by the accelerometer, in camera axes. The predicted up direction `r^T (0,1,0)` is turned toward the measured one by the fraction
/// `gain` of the angle between them (a complementary filter: roll and pitch follow gravity over time, the vision chain provides everything
/// faster, yaw is untouched because gravity says nothing about it). A phone that is accelerating (bike braking, a shaking hand) reads a wrong
/// up: keep `gain` small (0.02 per frame at 30 fps is a time constant of about 1.7 s).
pub fn fuse_up(r: &M3, up_meas: &V3, gain: f64) -> M3 {
    let n = dot(up_meas, up_meas).sqrt();
    if n < 1e-9 {
        return *r;
    }
    let u = [up_meas[0] / n, up_meas[1] / n, up_meas[2] / n];
    let pred = [r[1][0], r[1][1], r[1][2]];
    let a = cross(&pred, &u);
    let s = dot(&a, &a).sqrt();
    if s < 1e-12 {
        return *r;
    }
    let th = s.atan2(dot(&pred, &u)) * gain;
    // r' = r * q with q = rotation by -th about a: then r'^T up = q^T pred moves toward u
    mul(
        r,
        &exp_so3(&[-a[0] / s * th, -a[1] / s * th, -a[2] / s * th]),
    )
}

/// Angle (radians) of the rotation `r`.
pub fn angle_of(r: &M3) -> f64 {
    (((r[0][0] + r[1][1] + r[2][2]) - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
}

/// One tracked point: its 3D position in the first camera, and where it was seen in the second (normalised: pixels / focal length).
#[derive(Debug, Clone, Copy)]
pub struct Obs {
    pub p: V3,
    pub q: (f64, f64),
}

/// The camera motion between two frames: a point at `x1` in the first camera is at `rot * x1 + t` in the second.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub rot: M3,
    pub t: V3,
    /// Points that agree with the motion, and how many were followed.
    pub inliers: usize,
    pub tracked: usize,
    /// Root mean square residual of the inliers in pixels (of the working picture).
    pub rms_px: f64,
}

impl Step {
    /// The motion of the camera in the first camera's axes: its translation (metres) and the rotation angle (degrees).
    pub fn camera_translation(&self) -> V3 {
        // x2 = R x1 + t: the second camera's origin is at -R^T t in the first camera's axes
        let rt = transpose(&self.rot);
        let v = apply(&rt, &self.t);
        [-v[0], -v[1], -v[2]]
    }
    pub fn rotation_deg(&self) -> f64 {
        angle_of(&self.rot).to_degrees()
    }
}

fn project(x: &V3) -> Option<(f64, f64)> {
    (x[2] > 1e-3).then(|| (x[0] / x[2], x[1] / x[2]))
}

fn solve6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
    // Gaussian elimination with partial pivoting
    let mut m = [[0.0; 7]; 6];
    for i in 0..6 {
        m[i][..6].copy_from_slice(&a[i]);
        m[i][6] = b[i];
    }
    for c in 0..6 {
        let piv = (c..6).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[piv][c].abs() < 1e-18 {
            return None;
        }
        m.swap(c, piv);
        for r in c + 1..6 {
            let f = m[r][c] / m[c][c];
            for k in c..7 {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    let mut x = [0.0; 6];
    for i in (0..6).rev() {
        let s: f64 = (i + 1..6).map(|k| m[i][k] * x[k]).sum();
        x[i] = (m[i][6] - s) / m[i][i];
    }
    Some(x)
}

/// Residual of one observation in normalised units; `None` when the point is behind the camera.
fn residual(rot: &M3, t: &V3, o: &Obs) -> Option<(f64, f64)> {
    let x = apply(rot, &o.p);
    let x = [x[0] + t[0], x[1] + t[1], x[2] + t[2]];
    let (u, v) = project(&x)?;
    Some((u - o.q.0, v - o.q.1))
}

/// Gauss-Newton with Huber weights over the observations; `f_px` converts normalised units to pixels (for the thresholds).
/// Relative error assumed for the depth of every point; flow that the translation causes is only as good as the depth.
pub const DEPTH_REL_ERR: f64 = 0.15;
/// Tracking noise of one point in pixels.
const TRACK_PX: f64 = 0.3;

fn gauss_newton(
    obs: &[Obs],
    mut rot: M3,
    mut t: V3,
    f_px: f64,
    huber_px: f64,
    iters: usize,
    rel_err: f64,
    prior: Option<f64>,
) -> Option<(M3, V3)> {
    let huber = huber_px / f_px;
    for _ in 0..iters {
        let mut a = [[0.0; 6]; 6];
        let mut b = [0.0; 6];
        for o in obs {
            let rp = apply(&rot, &o.p);
            let x = [rp[0] + t[0], rp[1] + t[1], rp[2] + t[2]];
            if x[2] < 1e-3 {
                continue;
            }
            let (u, v) = (x[0] / x[2], x[1] / x[2]);
            let (ru, rv) = (u - o.q.0, v - o.q.1);
            let r = (ru * ru + rv * rv).sqrt();
            // flow caused by the translation alone, in pixels: a point whose flow is mostly translation is only as exact as its depth
            let ft = match project(&rp) {
                Some((u0, v0)) => ((u - u0).powi(2) + (v - v0).powi(2)).sqrt() * f_px,
                None => 0.0,
            };
            let var_ratio = (rel_err * ft / TRACK_PX).powi(2);
            let w = (if r <= huber { 1.0 } else { huber / r }) / (1.0 + var_ratio);
            // d(u,v)/dX
            let iz = 1.0 / x[2];
            let ju = [iz, 0.0, -x[0] * iz * iz];
            let jv = [0.0, iz, -x[1] * iz * iz];
            // dX/d(delta) for the left update rot <- exp(delta) rot is -[rp]x ; dX/dt = I
            let sk: M3 = [
                [0.0, rp[2], -rp[1]],
                [-rp[2], 0.0, rp[0]],
                [rp[1], -rp[0], 0.0],
            ];
            let mut row_u = [0.0; 6];
            let mut row_v = [0.0; 6];
            for k in 0..3 {
                row_u[k] = (0..3).map(|i| ju[i] * sk[i][k]).sum();
                row_v[k] = (0..3).map(|i| jv[i] * sk[i][k]).sum();
                row_u[3 + k] = ju[k];
                row_v[3 + k] = jv[k];
            }
            for i in 0..6 {
                b[i] -= w * (row_u[i] * ru + row_v[i] * rv);
                for j in 0..6 {
                    a[i][j] += w * (row_u[i] * row_u[j] + row_v[i] * row_v[j]);
                }
            }
        }
        if let Some(m) = prior {
            // soft prior on the length of the translation (from a GPS speed): |t| = m within max(20 %, 3 mm), written in the units of the observations
            let sig_t = (0.2 * m).max(0.003);
            let lam = (TRACK_PX / f_px).powi(2) / (sig_t * sig_t);
            let n = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            if m < 0.003 || n < 1e-9 {
                for k in 0..3 {
                    a[3 + k][3 + k] += lam;
                    b[3 + k] -= lam * t[k];
                }
            } else {
                let j = [t[0] / n, t[1] / n, t[2] / n];
                for i in 0..3 {
                    b[3 + i] -= lam * j[i] * (n - m);
                    for k in 0..3 {
                        a[3 + i][3 + k] += lam * j[i] * j[k];
                    }
                }
            }
        }
        let tr: f64 = (0..6).map(|i| a[i][i]).sum::<f64>() / 6.0;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += 1e-9 * tr.max(1e-12);
        }
        let d = solve6(&a, &b)?;
        rot = mul(&exp_so3(&[d[0], d[1], d[2]]), &rot);
        t = [t[0] + d[3], t[1] + d[4], t[2] + d[5]];
        if d.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-10 {
            break;
        }
    }
    Some((rot, t))
}

/// The camera motion that explains the observations: robust fit, then a refit on the points that agree.
/// `f_px` is the focal length in pixels of the picture the observations were measured in.
pub fn solve(obs: &[Obs], f_px: f64) -> Option<Step> {
    solve_with(obs, f_px, DEPTH_REL_ERR)
}

/// `solve` with an explicit assumed relative depth error (0 = trust the depth fully).
pub fn solve_with(obs: &[Obs], f_px: f64, rel_err: f64) -> Option<Step> {
    solve_prior(obs, f_px, rel_err, None)
}

/// `solve_with` and an optional expected length of the translation (in the units of the depth), e.g. from a GPS speed.
pub fn solve_prior(obs: &[Obs], f_px: f64, rel_err: f64, prior: Option<f64>) -> Option<Step> {
    solve_start(obs, f_px, rel_err, prior, None)
}

/// `solve_prior` that starts the iteration at `start` (the motion of the step before, or a hint) instead of "no motion".
pub fn solve_start(
    obs: &[Obs],
    f_px: f64,
    rel_err: f64,
    prior: Option<f64>,
    start: Option<(M3, V3)>,
) -> Option<Step> {
    let (r0, t0) = start.unwrap_or((I3, [0.0; 3]));
    if obs.len() < 12 {
        return None;
    }
    let (rot, t) = gauss_newton(obs, r0, t0, f_px, 1.0, 12, rel_err, prior)?;
    // keep the points within 2.5 px (or 3 times the median error when that is larger) and fit again
    let mut errs: Vec<f64> = obs
        .iter()
        .map(|o| residual(&rot, &t, o).map_or(1e9, |(u, v)| (u * u + v * v).sqrt() * f_px))
        .collect();
    let mut sorted = errs.clone();
    sorted.sort_by(f64::total_cmp);
    let med = sorted[sorted.len() / 2];
    let thr = (3.0 * med).clamp(1.5, 4.0);
    let keep: Vec<Obs> = obs
        .iter()
        .zip(&errs)
        .filter(|(_, e)| **e < thr)
        .map(|(o, _)| *o)
        .collect();
    if keep.len() < 12 {
        return None;
    }
    let (rot, t) = gauss_newton(&keep, rot, t, f_px, 1.0, 12, rel_err, prior)?;
    errs = keep
        .iter()
        .map(|o| residual(&rot, &t, o).map_or(1e9, |(u, v)| (u * u + v * v).sqrt() * f_px))
        .collect();
    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / errs.len() as f64).sqrt();
    Some(Step {
        rot,
        t,
        inliers: keep.len(),
        tracked: obs.len(),
        rms_px: rms,
    })
}

/// Follows the camera frame by frame.
pub struct Estimator {
    prev: Option<(Pyr, Option<Depth>)>,
    /// Horizontal field of view of the picture in degrees.
    pub hfov_deg: f32,
    /// Assumed relative error of the depth (see `solve_with`).
    pub rel_err: f64,
    /// Speed over ground in m/s (a GPS reading) and the time between the two pictures in seconds; with both, the length of the
    /// translation is tied to speed * dt times a running correction of the depth scale. `None` = no prior.
    pub speed: Option<(f64, f64)>,
    /// Running ratio of the translation the pictures give to the translation the speed gives (the depth network's scale error).
    pub scale_k: f64,
    /// Stillness gate: when the median movement of the tracked points between two pictures is below this many pixels the camera is
    /// reported as not moving (rotation = identity, translation = 0). 0 = off. Without it the tracker's noise adds up (see CLAUDE.md, table clip).
    pub still_px: f64,
    /// Motion prediction: start the point search and the fit at the motion of the step before (constant velocity). Needed when the
    /// picture moves by more than a few pixels per step (fast ride, low frame rate).
    pub predict: bool,
    /// Diagnostic: only points within this fraction of the half width around the picture centre are used (1 = all).
    pub x_keep: f32,
    /// Pyramid levels of the point tracker (3 reaches about 30 px per step).
    pub levels: usize,
    /// Half size of the tracker's comparison window in pixels (7 = 15 x 15).
    pub win: isize,
    /// Corner grid: columns and rows (one corner per cell).
    pub grid: (usize, usize),
    /// Start of the next fit, set by the caller for a diagnostic (consumed by the next `push`); overrides `predict` once.
    pub hint: Option<(M3, V3)>,
    last: Option<(M3, V3)>,
}

impl Estimator {
    pub fn new(hfov_deg: f32) -> Estimator {
        Estimator {
            prev: None,
            hfov_deg,
            rel_err: DEPTH_REL_ERR,
            speed: None,
            scale_k: 1.0,
            still_px: 0.0,
            predict: false,
            x_keep: 1.0,
            levels: 3,
            win: 7,
            grid: (20, 32),
            hint: None,
            last: None,
        }
    }

    /// Feeds the next picture with its depth (the depth network's output for THIS picture, or `None` to keep using the last one).
    /// Returns the motion since the previous picture.
    pub fn push(&mut self, g: Gray, depth: Option<Depth>) -> Option<Step> {
        let pyr = Pyr::new(g, self.levels);
        let step = self.prev.as_ref().and_then(|(prev, pdepth)| {
            let d = pdepth.as_ref()?;
            let b = prev.base();
            let f = (b.w as f64 / 2.0) / (self.hfov_deg as f64 / 2.0).to_radians().tan();
            let mut pts = corners(b, self.grid.0, self.grid.1, 0, b.h);
            if self.x_keep < 1.0 {
                let half = b.w as f32 / 2.0;
                pts.retain(|p| (p.0 - half).abs() <= self.x_keep * half);
            }
            let (cx, cy) = (b.w as f64 / 2.0, b.h as f64 / 2.0);
            let zs: Vec<f64> = pts
                .iter()
                .map(|p| {
                    d.at((p.0 + 0.5) / b.w as f32, (p.1 + 0.5) / b.h as f32)
                        .map_or(FAR, |z| z as f64)
                })
                .collect();
            let start = self
                .hint
                .take()
                .or(if self.predict { self.last } else { None });
            // where the motion of the step before would have taken every point
            let init: Vec<(f32, f32)> = match start {
                Some((r, t)) => pts
                    .iter()
                    .zip(&zs)
                    .map(|(p, &z)| {
                        let (x, y) = ((p.0 as f64 + 0.5 - cx) / f, -(p.1 as f64 + 0.5 - cy) / f);
                        let xp = apply(&r, &[x * z, y * z, z]);
                        let xp = [xp[0] + t[0], xp[1] + t[1], xp[2] + t[2]];
                        if xp[2] < 0.1 {
                            return (0.0, 0.0);
                        }
                        let q = (cx + f * xp[0] / xp[2] - 0.5, cy - f * xp[1] / xp[2] - 0.5);
                        ((q.0 - p.0 as f64) as f32, (q.1 - p.1 as f64) as f32)
                    })
                    .collect(),
                None => vec![],
            };
            let init: &[(f32, f32)] = if self.predict || !init.is_empty() {
                &init
            } else {
                &[]
            };
            let moved = track_window(prev, &pyr, &pts, init, self.win);
            if self.still_px > 0.0 {
                let mut mv: Vec<f64> = pts
                    .iter()
                    .zip(&moved)
                    .filter_map(|(p, q)| {
                        q.map(|q| {
                            (((q.0 - p.0) as f64).powi(2) + ((q.1 - p.1) as f64).powi(2)).sqrt()
                        })
                    })
                    .collect();
                if mv.len() >= 12 {
                    mv.sort_by(f64::total_cmp);
                    let med = mv[mv.len() / 2];
                    if med < self.still_px {
                        return Some(Step {
                            rot: I3,
                            t: [0.0; 3],
                            inliers: mv.len(),
                            tracked: mv.len(),
                            rms_px: med,
                        });
                    }
                }
            }
            let obs: Vec<Obs> = pts
                .iter()
                .zip(moved)
                .zip(&zs)
                .filter_map(|((p, q), &z)| {
                    let q = q?;
                    let (x, y) = ((p.0 as f64 + 0.5 - cx) / f, -(p.1 as f64 + 0.5 - cy) / f);
                    Some(Obs {
                        p: [x * z, y * z, z],
                        q: ((q.0 as f64 + 0.5 - cx) / f, -(q.1 as f64 + 0.5 - cy) / f),
                    })
                })
                .collect();
            let out = match self.speed {
                None => solve_start(&obs, f, self.rel_err, None, start),
                Some((v, dt)) => {
                    let m = v * dt;
                    if m > 0.01 {
                        // learn the depth scale from the free fit while moving
                        if let Some(free) = solve_with(&obs, f, self.rel_err) {
                            let n =
                                (free.t[0].powi(2) + free.t[1].powi(2) + free.t[2].powi(2)).sqrt();
                            self.scale_k = (0.9 * self.scale_k + 0.1 * n / m).clamp(0.1, 20.0);
                        }
                    }
                    solve_start(&obs, f, self.rel_err, Some(m * self.scale_k), start)
                }
            };
            self.last = out.as_ref().map(|s| (s.rot, s.t));
            out
        });
        let keep = depth.or_else(|| self.prev.as_ref().and_then(|(_, d)| d.clone()));
        self.prev = Some((pyr, keep));
        step
    }
}

/// The camera pose chained from the steps (what the oracle does by hand): rotation camera-to-world, position, path length.
/// Axes: x right, y up, z forward; position in the units of the depth (metres only when the depth is).
#[derive(Debug, Clone)]
pub struct Track {
    pub r: M3,
    pub p: V3,
    pub path: f64,
    pub steps: usize,
    pub missed: usize,
}

impl Default for Track {
    fn default() -> Self {
        Track::new()
    }
}

impl Track {
    pub fn new() -> Track {
        Track {
            r: I3,
            p: [0.0; 3],
            path: 0.0,
            steps: 0,
            missed: 0,
        }
    }
    /// Start with the camera's up direction taken from the accelerometer (camera axes).
    pub fn with_up(up: &V3) -> Track {
        Track {
            r: rot_with_up(up),
            ..Track::new()
        }
    }
    /// Adds one step (`None` = the estimator had no answer: the pose stays) and pulls the up direction toward `up` (camera axes, gain per step).
    pub fn add(&mut self, step: Option<&Step>, up: Option<(&V3, f64)>) {
        match step {
            Some(s) => {
                let c = s.camera_translation();
                let w = apply(&self.r, &c);
                self.p = [self.p[0] + w[0], self.p[1] + w[1], self.p[2] + w[2]];
                self.path += (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                self.r = mul(&self.r, &transpose(&s.rot));
                if let Some((u, gain)) = up {
                    self.r = fuse_up(&self.r, u, gain);
                }
                self.steps += 1;
            }
            None => self.missed += 1,
        }
    }
    /// Where the camera looks: yaw (right positive) and pitch (up positive), and the roll about the optical axis, degrees.
    pub fn yaw_pitch_roll(&self) -> (f64, f64, f64) {
        let f = apply(&self.r, &[0.0, 0.0, 1.0]);
        (
            f[0].atan2(f[2]).to_degrees(),
            f[1].asin().to_degrees(),
            self.r[1][0].atan2(self.r[1][1]).to_degrees(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo random number in 0..1.
    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64) / ((1u64 << 31) as f64)
    }

    fn scene(
        rot: &M3,
        t: &V3,
        n: usize,
        noise_px: f64,
        outliers: usize,
        depth_scale: f64,
    ) -> Vec<Obs> {
        let mut seed = 7u64;
        let f = 300.0;
        (0..n)
            .map(|i| {
                // a point in the first camera: inside a 70 degree view, 2 to 30 m away
                let z = 2.0 + 28.0 * rnd(&mut seed);
                let (x, y) = (
                    (rnd(&mut seed) - 0.5) * 1.2 * z,
                    (rnd(&mut seed) - 0.5) * 1.6 * z,
                );
                let p = [x, y, z];
                let x2 = apply(rot, &p);
                let x2 = [x2[0] + t[0], x2[1] + t[1], x2[2] + t[2]];
                let (mut u, mut v) = project(&x2).unwrap();
                u += (rnd(&mut seed) - 0.5) * 2.0 * noise_px / f;
                v += (rnd(&mut seed) - 0.5) * 2.0 * noise_px / f;
                if i < outliers {
                    u += 0.05 * (rnd(&mut seed) - 0.5);
                    v += 0.05 * (rnd(&mut seed) - 0.5);
                }
                Obs {
                    p: [p[0] * depth_scale, p[1] * depth_scale, p[2] * depth_scale],
                    q: (u, v),
                }
            })
            .collect()
    }

    #[test]
    fn recovers_exact_motion() {
        let rot = exp_so3(&[0.01, -0.02, 0.005]);
        let t = [0.03, -0.01, -0.06];
        let s = solve(&scene(&rot, &t, 150, 0.0, 0, 1.0), 300.0).unwrap();
        assert!(angle_of(&mul(&transpose(&rot), &s.rot)).to_degrees() < 0.001);
        for i in 0..3 {
            assert!(
                (s.t[i] - t[i]).abs() < 1e-5,
                "t[{i}] {} vs {}",
                s.t[i],
                t[i]
            );
        }
    }

    #[test]
    fn robust_to_noise_and_outliers() {
        let rot = exp_so3(&[0.0, 0.03, 0.0]);
        let t = [0.0, 0.0, -0.05];
        let s = solve(&scene(&rot, &t, 200, 0.4, 30, 1.0), 300.0).unwrap();
        let err = angle_of(&mul(&transpose(&rot), &s.rot)).to_degrees();
        assert!(err < 0.05, "rotation error {err} deg");
        assert!((s.t[2] - t[2]).abs() < 0.01, "forward {}", s.t[2]);
        assert!(s.inliers >= 150);
    }

    #[test]
    fn a_wrong_depth_scale_changes_the_translation_not_the_rotation() {
        let rot = exp_so3(&[0.004, 0.02, -0.003]);
        let t = [0.02, 0.0, -0.05];
        let s = solve(&scene(&rot, &t, 150, 0.0, 0, 1.5), 300.0).unwrap();
        assert!(angle_of(&mul(&transpose(&rot), &s.rot)).to_degrees() < 0.01);
        for i in 0..3 {
            assert!(
                (s.t[i] - 1.5 * t[i]).abs() < 1e-4,
                "t[{i}] {} vs {}",
                s.t[i],
                1.5 * t[i]
            );
        }
    }

    #[test]
    fn depth_samples_bilinear_and_unknown() {
        let d = Depth {
            w: 2,
            h: 2,
            z: vec![1.0, 3.0, 1.0, 3.0],
        };
        assert!((d.at(0.5, 0.5).unwrap() - 2.0).abs() < 1e-5);
        let d = Depth {
            w: 2,
            h: 2,
            z: vec![1.0, 0.0, 1.0, 3.0],
        };
        assert!((d.at(0.5, 0.5).unwrap() - 5.0 / 3.0).abs() < 1e-5);
        let d = Depth {
            w: 2,
            h: 2,
            z: vec![0.0; 4],
        };
        assert!(d.at(0.5, 0.5).is_none());
    }

    #[test]
    fn track_chains_steps_and_counts_misses() {
        let mut t = Track::new();
        let step = Step {
            rot: exp_so3(&[0.0, 0.1, 0.0]),
            t: [0.0, 0.0, 0.5],
            inliers: 10,
            tracked: 10,
            rms_px: 0.1,
        };
        for _ in 0..3 {
            t.add(Some(&step), None);
        }
        t.add(None, None);
        assert_eq!((t.steps, t.missed), (3, 1));
        assert!((t.path - 1.5).abs() < 0.05, "path {}", t.path);
        let (yaw, pitch, roll) = t.yaw_pitch_roll();
        assert!(
            (yaw.abs() - 3.0 * 0.1_f64.to_degrees()).abs() < 0.01,
            "yaw {yaw}"
        );
        assert!(pitch.abs() < 1e-6 && roll.abs() < 1e-6);
    }

    #[test]
    fn gravity_fusion_pulls_roll_and_pitch_but_not_yaw() {
        // the true camera: yaw 40, pitch 10, roll 15 deg; the chain starts level with a wrong heading
        let truth = mul(
            &mul(&exp_so3(&[0.0, 0.7, 0.0]), &exp_so3(&[0.17, 0.0, 0.0])),
            &exp_so3(&[0.0, 0.0, 0.26]),
        );
        let up_true = [truth[1][0], truth[1][1], truth[1][2]];
        let r0 = rot_with_up(&up_true);
        let p0 = [r0[1][0], r0[1][1], r0[1][2]];
        assert!(
            (0..3).all(|i| (p0[i] - up_true[i]).abs() < 1e-9),
            "start rotation has the measured up"
        );
        // a chain that drifted 20 deg about the camera x axis and 10 deg about z
        let mut r = mul(
            &mul(&r0, &exp_so3(&[0.35, 0.0, 0.0])),
            &exp_so3(&[0.0, 0.0, 0.17]),
        );
        let fwd0 = apply(&r, &[0.0, 0.0, 1.0]);
        let head0 = fwd0[0].atan2(fwd0[2]);
        for _ in 0..400 {
            r = fuse_up(&r, &up_true, 0.02);
        }
        let p = [r[1][0], r[1][1], r[1][2]];
        let err = dot(&p, &up_true).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(err < 0.1, "up error {err} deg");
        let f = apply(&r, &[0.0, 0.0, 1.0]);
        // heading changes only through the geometry of the tilt correction, not by the size of the drift
        assert!((f[0].atan2(f[2]) - head0).to_degrees().abs() < 25.0);
    }
}
