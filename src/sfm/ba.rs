//! Global refinement: one pose per frame (rotation, position, log depth-scale), minimising the
//! reprojection error of matched features plus a depth-consistency term. Dense Levenberg-Marquardt
//! with Huber weights; frame `fixed` holds the gauge.

use super::geom::*;

#[derive(Clone, Copy)]
pub struct Pose {
    pub r: R,
    pub p: V,
    /// log of the scale that turns this frame's depth map into metres
    pub ls: f64,
}

/// A match seen from frame `a` (3D point `xa`, in a's camera) in frame `b` (pixel + depth there).
pub struct Obs {
    /// Index of the match set (edge) this observation came from.
    pub edge: usize,
    pub a: usize,
    pub b: usize,
    pub xa: V,
    pub ub: f64,
    pub vb: f64,
    pub zb: f64,
}

/// Relative rotation measured by the phone's gyro between two frames that the features could not connect: `R_b^T R_a ≈ q`.
pub struct RotObs {
    pub a: usize,
    pub b: usize,
    pub q: R,
}

/// A 1° gyro error counts like about 8 px of reprojection error (f ≈ 450 px at the 640 px working size).
const GYRO_W: f64 = 450.0;

/// Rotation error (radians × GYRO_W): the skew part of `R_b^T R_a q^T`, exact enough for the small errors that matter.
fn rot_residual(ra: &R, rb: &R, q: &R) -> V {
    let m = mul(&mul(&transpose(rb), ra), &transpose(q));
    [
        0.5 * GYRO_W * (m[2][1] - m[1][2]),
        0.5 * GYRO_W * (m[0][2] - m[2][0]),
        0.5 * GYRO_W * (m[1][0] - m[0][1]),
    ]
}

pub struct Cam {
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
}

const DEPTH_W: f64 = 12.0; // a 10 % depth disagreement counts like 1.2 px

fn residual(pa: &Pose, pb: &Pose, o: &Obs, c: &Cam) -> Option<[f64; 3]> {
    let w = add(apply(&pa.r, scale(o.xa, pa.ls.exp())), pa.p);
    let cc = apply_t(&pb.r, sub(w, pb.p));
    if cc[2] < 1e-3 {
        return None;
    }
    let (u, v) = (c.f * cc[0] / cc[2] + c.cx, c.f * cc[1] / cc[2] + c.cy);
    let zb = cc[2] / pb.ls.exp();
    Some([u - o.ub, v - o.vb, DEPTH_W * (zb.ln() - o.zb.ln())])
}

fn huber(r2: f64, k: f64) -> f64 {
    let n = r2.sqrt();
    if n <= k {
        1.0
    } else {
        k / n
    }
}

fn perturbed(p: &Pose, k: usize, h: f64) -> Pose {
    let mut q = *p;
    match k {
        0..=2 => {
            let mut w = [0.0; 3];
            w[k] = h;
            q.r = mul(&p.r, &exp(w));
        }
        3..=5 => q.p[k - 3] += h,
        _ => q.ls += h,
    }
    q
}

/// Weak pull of every frame toward its start pose (px-equivalents per metre / per log-scale unit):
/// frames that few matches constrain stay where the chain put them instead of drifting.
const PRIOR_POS: f64 = 40.0;
const PRIOR_LS: f64 = 80.0;

pub fn cost(poses: &[Pose], obs: &[Obs], rots: &[RotObs], c: &Cam, k: f64, start: &[Pose]) -> f64 {
    let mut s = 0.0;
    for ro in rots {
        let r = rot_residual(&poses[ro.a].r, &poses[ro.b].r, &ro.q);
        s += dot(r, r);
    }
    for (p, q) in poses.iter().zip(start) {
        s += (PRIOR_POS * norm(sub(p.p, q.p))).powi(2) + (PRIOR_LS * (p.ls - q.ls)).powi(2);
    }
    for o in obs {
        match residual(&poses[o.a], &poses[o.b], o, c) {
            Some(r) => {
                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let n = r2.sqrt();
                s += if n <= k { r2 } else { 2.0 * k * n - k * k };
            }
            None => s += 1e4,
        }
    }
    s
}

/// Mean 2D reprojection error (px) of the observations that land in each frame.
pub fn frame_errors(poses: &[Pose], obs: &[Obs], c: &Cam) -> Vec<f64> {
    let (mut sum, mut cnt) = (vec![0.0; poses.len()], vec![0usize; poses.len()]);
    for o in obs {
        if let Some(r) = residual(&poses[o.a], &poses[o.b], o, c) {
            sum[o.b] += r[0].hypot(r[1]);
            cnt[o.b] += 1;
        }
    }
    sum.iter()
        .zip(&cnt)
        .map(|(s, n)| {
            if *n == 0 {
                f64::INFINITY
            } else {
                s / *n as f64
            }
        })
        .collect()
}

/// Mean reprojection error of every edge (both directions); INFINITY for an edge without observations.
pub fn edge_errors(poses: &[Pose], obs: &[Obs], c: &Cam, edges: usize) -> Vec<f64> {
    let (mut sum, mut cnt) = (vec![0.0; edges], vec![0usize; edges]);
    for o in obs {
        if let Some(r) = residual(&poses[o.a], &poses[o.b], o, c) {
            sum[o.edge] += r[0].hypot(r[1]);
            cnt[o.edge] += 1;
        }
    }
    sum.iter()
        .zip(&cnt)
        .map(|(s, n)| {
            if *n == 0 {
                f64::INFINITY
            } else {
                s / *n as f64
            }
        })
        .collect()
}

/// Returns (final cost, iterations). `fixed` frame keeps its pose.
pub fn optimize(
    poses: &mut [Pose],
    obs: &[Obs],
    rots: &[RotObs],
    c: &Cam,
    fixed: usize,
    max_iter: usize,
) -> (f64, usize) {
    let start: Vec<Pose> = poses.to_vec();
    let n = poses.len();
    let dim = 7 * n;
    let col = |f: usize, k: usize| 7 * f + k;
    let mut lambda = 1e-3;
    let huber_k = 3.0;
    let mut cur = cost(poses, obs, rots, c, huber_k, &start);
    let mut it = 0;
    while it < max_iter {
        it += 1;
        let mut h = vec![0.0f64; dim * dim];
        let mut g = vec![0.0f64; dim];
        for o in obs {
            let (pa, pb) = (&poses[o.a], &poses[o.b]);
            let Some(r0) = residual(pa, pb, o, c) else {
                continue;
            };
            let r2 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2];
            let w = huber(r2, huber_k);
            // numeric Jacobian wrt the 7 parameters of a and of b
            let mut jac = [[0.0f64; 3]; 14];
            for k in 0..7 {
                let eps = 1e-6;
                if o.a != fixed {
                    if let Some(r1) = residual(&perturbed(pa, k, eps), pb, o, c) {
                        for d in 0..3 {
                            jac[k][d] = (r1[d] - r0[d]) / eps;
                        }
                    }
                }
                if o.b != fixed && o.b != o.a {
                    if let Some(r1) = residual(pa, &perturbed(pb, k, eps), o, c) {
                        for d in 0..3 {
                            jac[7 + k][d] = (r1[d] - r0[d]) / eps;
                        }
                    }
                }
            }
            let idx = |k: usize| if k < 7 { col(o.a, k) } else { col(o.b, k - 7) };
            for ka in 0..14 {
                let ia = idx(ka);
                let gk: f64 = (0..3).map(|d| jac[ka][d] * r0[d]).sum();
                g[ia] += w * gk;
                for kb in 0..14 {
                    let v: f64 = (0..3).map(|d| jac[ka][d] * jac[kb][d]).sum();
                    h[ia * dim + idx(kb)] += w * v;
                }
            }
        }
        // gyro rotation between frames the features could not connect
        for ro in rots {
            let (pa, pb) = (&poses[ro.a], &poses[ro.b]);
            let r0 = rot_residual(&pa.r, &pb.r, &ro.q);
            let eps = 1e-6;
            let mut jac = [[0.0f64; 3]; 6]; // 3 rotation parameters of a, then of b
            for k in 0..3 {
                let mut w = [0.0; 3];
                w[k] = eps;
                if ro.a != fixed {
                    let r1 = rot_residual(&mul(&pa.r, &exp(w)), &pb.r, &ro.q);
                    for d in 0..3 {
                        jac[k][d] = (r1[d] - r0[d]) / eps;
                    }
                }
                if ro.b != fixed {
                    let r1 = rot_residual(&pa.r, &mul(&pb.r, &exp(w)), &ro.q);
                    for d in 0..3 {
                        jac[3 + k][d] = (r1[d] - r0[d]) / eps;
                    }
                }
            }
            let idx = |k: usize| {
                if k < 3 {
                    col(ro.a, k)
                } else {
                    col(ro.b, k - 3)
                }
            };
            for ka in 0..6 {
                g[idx(ka)] += (0..3).map(|d| jac[ka][d] * r0[d]).sum::<f64>();
                for kb in 0..6 {
                    h[idx(ka) * dim + idx(kb)] +=
                        (0..3).map(|d| jac[ka][d] * jac[kb][d]).sum::<f64>();
                }
            }
        }
        for (f, (p, q)) in poses.iter().zip(&start).enumerate() {
            for k in 0..3 {
                let (i, w2) = (col(f, 3 + k), PRIOR_POS * PRIOR_POS);
                h[i * dim + i] += w2;
                g[i] += w2 * (p.p[k] - q.p[k]);
            }
            let (i, w2) = (col(f, 6), PRIOR_LS * PRIOR_LS);
            h[i * dim + i] += w2;
            g[i] += w2 * (p.ls - q.ls);
        }
        // gauge: the fixed frame does not move
        for k in 0..7 {
            let i = col(fixed, k);
            for j in 0..dim {
                h[i * dim + j] = 0.0;
                h[j * dim + i] = 0.0;
            }
            h[i * dim + i] = 1.0;
            g[i] = 0.0;
        }
        let mut improved = false;
        for _ in 0..8 {
            let mut a = h.clone();
            for i in 0..dim {
                a[i * dim + i] += lambda * (h[i * dim + i].max(1e-9));
            }
            let mut b: Vec<f64> = g.iter().map(|v| -v).collect();
            if !cholesky_solve(&mut a, &mut b, dim) {
                lambda *= 10.0;
                continue;
            }
            let mut trial: Vec<Pose> = poses.to_vec();
            for (f, p) in trial.iter_mut().enumerate() {
                p.r = mul(&p.r, &exp([b[col(f, 0)], b[col(f, 1)], b[col(f, 2)]]));
                for k in 0..3 {
                    p.p[k] += b[col(f, 3 + k)];
                }
                p.ls += b[col(f, 6)];
            }
            let nc = cost(&trial, obs, rots, c, huber_k, &start);
            if nc < cur {
                let gain = cur - nc;
                poses.copy_from_slice(&trial);
                cur = nc;
                lambda = (lambda * 0.3).max(1e-9);
                improved = true;
                if gain < 1e-6 * cur.max(1.0) {
                    return (cur, it);
                }
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    (cur, it)
}
