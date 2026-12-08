//! Structure from motion with depth priors (COLMAP-style, only what this app needs):
//! features per keyframe → matches inside a window + loop-closure candidates → verified with a
//! RANSAC similarity transform on the depth-lifted points → chained start poses → global
//! bundle adjustment of rotations, positions and per-frame depth scales.

#![allow(clippy::needless_range_loop)] // small fixed-size numeric loops read better indexed

pub mod ba;
pub mod geom;
pub mod orb;

use ba::{Cam, Obs, Pose, RotObs};
use geom::*;

/// One keyframe: only keypoints with a valid depth are kept.
pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub xy: Vec<[f32; 2]>,
    pub desc: Vec<[u64; 4]>,
    /// depth (z) at each keypoint
    pub z: Vec<f32>,
    /// The phone's gyro orientation (camera-to-world, CV convention, gravity frame) when the frame was taken, if there is one.
    /// Only the rotation between frames is used, and only where the features cannot connect them.
    pub gyro: Option<R>,
}

impl Frame {
    /// `gray` w×h, `depth` dw×dh in the same view (row 0 = top).
    pub fn from_image(
        gray: &[u8],
        w: usize,
        h: usize,
        depth: &[f32],
        dw: usize,
        dh: usize,
        max: usize,
    ) -> Frame {
        let f = orb::extract(gray, w, h, max);
        let mut fr = Frame {
            w,
            h,
            xy: vec![],
            desc: vec![],
            z: vec![],
            gyro: None,
        };
        for (p, d) in f.xy.iter().zip(&f.desc) {
            let (dx, dy) = (
                ((p[0] + 0.5) / w as f32 * dw as f32) as usize,
                ((p[1] + 0.5) / h as f32 * dh as f32) as usize,
            );
            let z = depth[dy.min(dh - 1) * dw + dx.min(dw - 1)];
            if z > 0.25 && z < 20.0 && z.is_finite() {
                fr.xy.push(*p);
                fr.desc.push(*d);
                fr.z.push(z);
            }
        }
        fr
    }

    fn cam_point(&self, k: usize, cam: &Cam) -> V {
        let z = self.z[k] as f64;
        [
            (self.xy[k][0] as f64 - cam.cx) / cam.f * z,
            (self.xy[k][1] as f64 - cam.cy) / cam.f * z,
            z,
        ]
    }
}

/// A placed frame whose own matches still disagree by more than this (pixels at 640 px image height) after the bundle
/// adjustment is not trusted and is left out. Real footage with monocular depth sits at 4-5 px on average, so the old 5 px dropped
/// half of the frames that were fine (lobby clip, 100°: 23 → 42 of 89 placed); `fuse` still prefers the best-fitting frames.
const QUARANTINE_PX: f64 = 8.0;

/// Root of the spanning tree: the best connected frame OF THE LARGEST CONNECTED COMPONENT (most frames; ties by total inliers).
/// Only one component is placed, so picking the frame with the highest inlier degree overall let a tight pocket of mutually
/// matching frames (tiny baselines, a repetitive stretch) win and discard the big model. Incremental SfM (COLMAP) keeps the largest
/// reconstructed model for the same reason.
fn choose_root(n: usize, edges: &[Edge], deg: &[usize]) -> Option<usize> {
    fn find(c: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while c[r] != r {
            r = c[r];
        }
        let mut k = i;
        while c[k] != r {
            let next = c[k];
            c[k] = r;
            k = next;
        }
        r
    }
    let mut comp: Vec<usize> = (0..n).collect();
    for e in edges {
        let (a, b) = (find(&mut comp, e.i), find(&mut comp, e.j));
        comp[a] = b;
    }
    let (mut size, mut weight) = (vec![0usize; n], vec![0usize; n]);
    for i in 0..n {
        let r = find(&mut comp, i);
        size[r] += 1;
        weight[r] += deg[i];
    }
    let best = (0..n)
        .filter(|&r| size[r] > 0 && weight[r] > 0)
        .max_by_key(|&r| (size[r], weight[r]))?;
    (0..n)
        .filter(|&i| find(&mut comp, i) == best)
        .max_by_key(|&i| deg[i])
}

pub struct Edge {
    pub i: usize,
    pub j: usize,
    /// x_j ≈ s·R·x_i + t (raw depth units of each frame)
    pub sim: Sim3,
    pub inliers: Vec<(u32, u32)>,
}

pub struct Sfm {
    pub frames: Vec<Frame>,
    pub fov_y: f64,
    pub poses: Vec<Option<Pose>>,
    pub edges: Vec<Edge>,
    pub log: String,
    /// Mean reprojection error per frame after the solve (pixels at 640 px image height), 0 if unplaced.
    pub err: Vec<f64>,
    /// Why sim3 verification failed, counted over all pairs: [few matches, no model, too few inliers, low inlier ratio].
    pub rej: [usize; 4],
    /// A placed frame whose own matches still disagree by more than this (pixels at 640 px height) is dropped.
    pub quarantine_px: f64,
    /// Adjacent pairs that failed both models: "i:matches/inliers".
    pub adj_fail: Vec<String>,
    last: (usize, usize),
    seed: u64,
}

impl Sfm {
    pub fn new(fov_y: f64) -> Sfm {
        Sfm {
            frames: vec![],
            fov_y,
            poses: vec![],
            edges: vec![],
            err: vec![],
            log: String::new(),
            rej: [0; 4],
            quarantine_px: QUARANTINE_PX,
            adj_fail: vec![],
            last: (0, 0),
            seed: 0x9e3779b97f4a7c15,
        }
    }

    fn rnd(&mut self, m: usize) -> usize {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed % m as u64) as usize
    }

    fn cam(&self, fr: &Frame) -> Cam {
        Cam {
            f: 0.5 * fr.h as f64 / (0.5 * self.fov_y).tan(),
            cx: fr.w as f64 * 0.5,
            cy: fr.h as f64 * 0.5,
        }
    }

    /// Match two frames and verify with RANSAC on the depth-lifted points.
    fn verify(&mut self, i: usize, j: usize) -> Option<Edge> {
        self.last = (0, 0);
        let r = self.verify_sim(i, j).or_else(|| self.verify_rot(i, j));
        if r.is_none() && j == i + 1 {
            self.adj_fail
                .push(format!("{}:{}/{}", i, self.last.0, self.last.1));
        }
        r
    }

    /// Two frames the features could not connect, but the gyro knows how the camera turned between them: a rotation-only edge
    /// without observations (`inliers` empty), translation unknown (held at zero). It only bridges a gap: the spanning tree uses
    /// it after every feature edge, and the bundle adjustment keeps the rotation near it (`ba::RotObs`).
    fn gyro_edge(&self, i: usize, j: usize) -> Option<Edge> {
        let (gi, gj) = (self.frames[i].gyro?, self.frames[j].gyro?);
        Some(Edge {
            i,
            j,
            sim: Sim3 {
                s: 1.0,
                r: mul(&transpose(&gj), &gi), // R_i = R_j Q
                t: [0.0; 3],
            },
            inliers: vec![],
        })
    }

    /// Fallback for (nearly) pure rotation or poor depth: unit bearings only, rotation by RANSAC.
    /// The edge carries scale 1 and no translation; the global adjustment sorts out the rest.
    fn verify_rot(&mut self, i: usize, j: usize) -> Option<Edge> {
        let (fi, fj) = (&self.frames[i], &self.frames[j]);
        let m = orb::match_features(&fi.desc, &fj.desc, 0.85);
        if m.len() < 12 {
            return None;
        }
        let cam = self.cam(fi);
        let ray = |f: &Frame, k: usize| {
            let (x, y) = (
                (f.xy[k][0] as f64 - cam.cx) / cam.f,
                (f.xy[k][1] as f64 - cam.cy) / cam.f,
            );
            let l = (x * x + y * y + 1.0).sqrt();
            [x / l, y / l, 1.0 / l]
        };
        let bi: Vec<V> = m.iter().map(|&(a, _)| ray(fi, a as usize)).collect();
        let bj: Vec<V> = m.iter().map(|&(_, b)| ray(fj, b as usize)).collect();
        let thr = (0.5f64).to_radians().cos();
        let inliers_of = |q: &R| -> Vec<usize> {
            (0..m.len())
                .filter(|&k| dot(apply(q, bi[k]), bj[k]) > thr)
                .collect()
        };
        let mut best: Option<(R, Vec<usize>)> = None;
        for _ in 0..300 {
            let idx = [self.rnd(m.len()), self.rnd(m.len()), self.rnd(m.len())];
            if idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2] {
                continue;
            }
            let Some(s) = umeyama(&idx.map(|k| bi[k]), &idx.map(|k| bj[k])) else {
                continue;
            };
            let inl = inliers_of(&s.r);
            if best.as_ref().is_none_or(|b| inl.len() > b.1.len()) {
                best = Some((s.r, inl));
            }
        }
        let (mut q, mut inl) = best?;
        if inl.len() >= 6 {
            if let Some(s2) = umeyama(
                &inl.iter().map(|&k| bi[k]).collect::<Vec<_>>(),
                &inl.iter().map(|&k| bj[k]).collect::<Vec<_>>(),
            ) {
                let inl2 = inliers_of(&s2.r);
                if inl2.len() >= inl.len() {
                    q = s2.r;
                    inl = inl2;
                }
            }
        }
        if inl.len() < 12 || inl.len() * 10 < m.len() * 3 {
            return None;
        }
        Some(Edge {
            i,
            j,
            sim: Sim3 {
                s: 1.0,
                r: q,
                t: [0.0; 3],
            },
            inliers: inl.iter().map(|&k| m[k]).collect(),
        })
    }

    /// Depth-lifted verification: similarity transform by RANSAC.
    fn verify_sim(&mut self, i: usize, j: usize) -> Option<Edge> {
        let (fi, fj) = (&self.frames[i], &self.frames[j]);
        let m = orb::match_features(&fi.desc, &fj.desc, 0.8);
        if m.len() < 14 {
            self.rej[0] += 1;
            return None;
        }
        self.last.0 = m.len();
        let cam = self.cam(fi);
        let xi: Vec<V> = m
            .iter()
            .map(|&(a, _)| fi.cam_point(a as usize, &cam))
            .collect();
        let xj: Vec<V> = m
            .iter()
            .map(|&(_, b)| fj.cam_point(b as usize, &cam))
            .collect();
        let pj: Vec<[f64; 2]> = m
            .iter()
            .map(|&(_, b)| [fj.xy[b as usize][0] as f64, fj.xy[b as usize][1] as f64])
            .collect();
        let thr = 5.0 * fi.w as f64 / 480.0;
        let inliers_of = |s: &Sim3| -> Vec<usize> {
            (0..m.len())
                .filter(|&k| {
                    let q = s.apply(xi[k]);
                    if q[2] < 0.1 {
                        return false;
                    }
                    let (u, v) = (cam.f * q[0] / q[2] + cam.cx, cam.f * q[1] / q[2] + cam.cy);
                    (u - pj[k][0]).hypot(v - pj[k][1]) < thr
                })
                .collect()
        };
        let mut best: Option<(Sim3, Vec<usize>)> = None;
        for _ in 0..400 {
            let idx = [self.rnd(m.len()), self.rnd(m.len()), self.rnd(m.len())];
            if idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2] {
                continue;
            }
            let Some(s) = umeyama(&idx.map(|k| xi[k]), &idx.map(|k| xj[k])) else {
                continue;
            };
            if !(0.4..2.5).contains(&s.s) {
                continue;
            }
            let inl = inliers_of(&s);
            if best.as_ref().is_none_or(|b| inl.len() > b.1.len()) {
                best = Some((s, inl));
            }
        }
        let Some((mut s, mut inl)) = best else {
            self.rej[1] += 1;
            return None;
        };
        for _ in 0..2 {
            if inl.len() < 6 {
                break;
            }
            if let Some(s2) = umeyama(
                &inl.iter().map(|&k| xi[k]).collect::<Vec<_>>(),
                &inl.iter().map(|&k| xj[k]).collect::<Vec<_>>(),
            ) {
                let inl2 = inliers_of(&s2);
                if inl2.len() >= inl.len() {
                    s = s2;
                    inl = inl2;
                }
            }
        }
        self.last.1 = inl.len();
        if inl.len() < 14 {
            self.rej[2] += 1;
            return None;
        }
        if inl.len() * 4 < m.len() {
            self.rej[3] += 1;
            return None;
        }
        Some(Edge {
            i,
            j,
            sim: s,
            inliers: inl.iter().map(|&k| m[k]).collect(),
        })
    }

    /// Cheap place recognition: histograms of 12-bit descriptor words, cosine similarity.
    fn loop_candidates(
        &self,
        window: usize,
        per_frame: usize,
        min_sim: f32,
    ) -> Vec<(usize, usize)> {
        let n = self.frames.len();
        let hist: Vec<Vec<f32>> = self
            .frames
            .iter()
            .map(|f| {
                let mut h = vec![0f32; 4096];
                for d in &f.desc {
                    h[(d[0] & 0xfff) as usize] += 1.0;
                }
                let l = h.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                h.iter_mut().for_each(|v| *v /= l);
                h
            })
            .collect();
        let mut out = vec![];
        for i in 0..n {
            let mut sims: Vec<(f32, usize)> = (0..i.saturating_sub(window))
                .map(|j| {
                    (
                        hist[i]
                            .iter()
                            .zip(&hist[j])
                            .map(|(a, b)| a * b)
                            .sum::<f32>(),
                        j,
                    )
                })
                .collect();
            sims.sort_by(|a, b| b.0.total_cmp(&a.0));
            out.extend(
                sims.into_iter()
                    .take(per_frame)
                    .filter(|s| s.0 > min_sim)
                    .map(|s| (s.1, i)),
            );
        }
        out
    }

    /// Run the whole thing. Returns how many frames were registered.
    pub fn solve(&mut self) -> usize {
        let n = self.frames.len();
        self.edges.clear();
        self.poses = vec![None; n];
        // the counters describe this solve only (they used to pile up over the field-of-view search and every later solve)
        self.rej = [0; 4];
        self.adj_fail.clear();
        if n < 2 {
            return 0;
        }
        let window = 10usize;
        let mut pairs: Vec<(usize, usize)> = vec![];
        for i in 0..n {
            for j in i + 1..(i + 1 + window).min(n) {
                pairs.push((i, j));
            }
        }
        let loops = self.loop_candidates(window, 4, 0.1);
        let n_seq = pairs.len();
        let mut gyro_bridges = 0;
        pairs.extend(loops);
        for (i, j) in pairs.iter().copied() {
            if let Some(e) = self.verify(i, j) {
                self.edges.push(e);
            } else if j == i + 1 {
                if let Some(e) = self.gyro_edge(i, j) {
                    self.edges.push(e);
                    gyro_bridges += 1;
                }
            }
        }
        let loop_edges = self.edges.iter().filter(|e| e.j - e.i > window).count();
        let gyro_note = if gyro_bridges > 0 {
            format!("; {gyro_bridges} gaps bridged by the gyro")
        } else {
            String::new()
        };
        self.log = format!(
            "{n} frames, {} pairs tried ({} sequential), {} verified ({} loop); sim3 rejected: {} few matches, {} no model, {} few inliers, {} low ratio",
            pairs.len(),
            n_seq,
            self.edges.len(),
            loop_edges,
            self.rej[0],
            self.rej[1],
            self.rej[2],
            self.rej[3]
        );
        self.log += &gyro_note;
        if !self.adj_fail.is_empty() {
            self.log += &format!(
                "; adjacent pairs failed [i:matches/inliers] {}",
                self.adj_fail.join(" ")
            );
        }

        let mut round = 0;
        let (reg, obs, cam, poses, fixed) = loop {
            self.poses = vec![None; n];
            // start poses: maximum-inlier spanning tree from the best connected frame
            let mut deg = vec![0usize; n];
            for e in &self.edges {
                deg[e.i] += e.inliers.len();
                deg[e.j] += e.inliers.len();
            }
            let Some(root) = choose_root(n, &self.edges, &deg) else {
                return 0;
            };
            self.poses[root] = Some(Pose {
                r: I3,
                p: [0.0; 3],
                ls: 0.0,
            });
            loop {
                let mut best: Option<(usize, bool)> = None; // edge index, is j the registered end?
                let mut score: i64 = -1; // a gyro edge (no inliers) scores 0: it only extends the tree where no feature edge can
                for (k, e) in self.edges.iter().enumerate() {
                    let (ha, hb) = (self.poses[e.i].is_some(), self.poses[e.j].is_some());
                    if ha != hb && e.inliers.len() as i64 > score {
                        score = e.inliers.len() as i64;
                        best = Some((k, hb));
                    }
                }
                let Some((k, have_j)) = best else {
                    break;
                };
                let e = &self.edges[k];
                // x_j = s Q x_i + t
                let (s, q, t) = (e.sim.s, e.sim.r, e.sim.t);
                if !have_j {
                    let pi = self.poses[e.i].unwrap();
                    let rj = mul(&pi.r, &transpose(&q));
                    let sj = pi.ls.exp() / s;
                    let pj = sub(pi.p, scale(apply(&rj, t), sj));
                    self.poses[e.j] = Some(Pose {
                        r: rj,
                        p: pj,
                        ls: sj.ln(),
                    });
                } else {
                    // know j, want i: R_i = R_j Q ; σ_i = σ_j s ; p_i = p_j + R_j σ_j t
                    let pj = self.poses[e.j].unwrap();
                    let ri = mul(&pj.r, &q);
                    let si = pj.ls.exp() * s;
                    let pi = add(pj.p, scale(apply(&pj.r, t), pj.ls.exp()));
                    self.poses[e.i] = Some(Pose {
                        r: ri,
                        p: pi,
                        ls: si.ln(),
                    });
                }
            }

            // global refinement over the registered frames
            let reg: Vec<usize> = (0..n).filter(|&i| self.poses[i].is_some()).collect();
            let local: Vec<usize> = {
                let mut v = vec![usize::MAX; n];
                for (k, &i) in reg.iter().enumerate() {
                    v[i] = k;
                }
                v
            };
            let mut obs: Vec<Obs> = vec![];
            for (ei, e) in self.edges.iter().enumerate() {
                if local[e.i] == usize::MAX || local[e.j] == usize::MAX {
                    continue;
                }
                let (fi, fj) = (&self.frames[e.i], &self.frames[e.j]);
                let cam = self.cam(fi);
                let step = (e.inliers.len() / 70).max(1);
                for &(a, b) in e.inliers.iter().step_by(step) {
                    let (a, b) = (a as usize, b as usize);
                    obs.push(Obs {
                        edge: ei,
                        a: local[e.i],
                        b: local[e.j],
                        xa: fi.cam_point(a, &cam),
                        ub: fj.xy[b][0] as f64,
                        vb: fj.xy[b][1] as f64,
                        zb: fj.z[b] as f64,
                    });
                    obs.push(Obs {
                        edge: ei,
                        a: local[e.j],
                        b: local[e.i],
                        xa: fj.cam_point(b, &cam),
                        ub: fi.xy[a][0] as f64,
                        vb: fi.xy[a][1] as f64,
                        zb: fi.z[a] as f64,
                    });
                }
            }
            let cam = self.cam(&self.frames[reg[0]]);
            let mut poses: Vec<Pose> = reg.iter().map(|&i| self.poses[i].unwrap()).collect();
            let fixed = local[root];
            let rots: Vec<RotObs> = self
                .edges
                .iter()
                .filter(|e| {
                    e.inliers.is_empty() && local[e.i] != usize::MAX && local[e.j] != usize::MAX
                })
                .map(|e| RotObs {
                    a: local[e.i],
                    b: local[e.j],
                    q: e.sim.r,
                })
                .collect();
            let before = ba::cost(&poses, &obs, &rots, &cam, 3.0, &poses);
            let (after, it) = ba::optimize(&mut poses, &obs, &rots, &cam, fixed, 30);
            self.log += &format!(
                "; {} registered, {} observations, cost {:.0} → {:.0} in {} iterations",
                reg.len(),
                obs.len(),
                before,
                after,
                it
            );
            for (k, &i) in reg.iter().enumerate() {
                self.poses[i] = Some(poses[k]);
            }
            // a wrong match set (repeated columns, people walking, a false loop closure) pulls the whole solution
            // off: drop the edges that still disagree clearly after the refinement and solve again without them
            let ee = ba::edge_errors(&poses, &obs, &cam, self.edges.len());
            let mut sorted: Vec<f64> = ee.iter().copied().filter(|e| e.is_finite()).collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let limit_e = (2.5 * median).max(3.0 * self.frames[reg[0]].h as f64 / 640.0);
            // (a gyro edge has no observations to disagree with)
            let keep: Vec<bool> = ee
                .iter()
                .zip(&self.edges)
                .map(|(e, edge)| edge.inliers.is_empty() || *e <= limit_e)
                .collect();
            let dropped_edges = keep.iter().filter(|k| !**k).count();
            if dropped_edges > 0 && round < 2 && self.edges.len() - dropped_edges >= 2 {
                self.log += &format!("; dropped {dropped_edges} inconsistent match sets");
                let mut k = 0;
                self.edges.retain(|_| {
                    k += 1;
                    keep[k - 1]
                });
                round += 1;
                continue;
            }
            break (reg, obs, cam, poses, fixed);
        };

        // quarantine: a frame whose own matches still disagree by several pixels is not trusted
        let errs = ba::frame_errors(&poses, &obs, &cam);
        let limit = self.quarantine_px * self.frames[reg[0]].h as f64 / 640.0;
        self.err = vec![0.0; self.frames.len()];
        for (k, &i) in reg.iter().enumerate() {
            self.err[i] = errs[k] * 640.0 / self.frames[i].h as f64;
        }
        let mut dropped = vec![];
        for (k, &i) in reg.iter().enumerate() {
            if errs[k] > limit && k != fixed {
                self.poses[i] = None;
                dropped.push(i);
            }
        }
        if !dropped.is_empty() {
            self.log += &format!(
                "; dropped {} frames with large error ({:?})",
                dropped.len(),
                dropped
            );
        }
        reg.len() - dropped.len()
    }

    /// Forget the frames whose `keep` entry is false. Edges and poses refer to frame numbers, so they are cleared; the next
    /// `solve` matches the remaining frames again.
    pub fn retain(&mut self, keep: &[bool]) {
        let mut i = 0;
        self.frames.retain(|_| {
            i += 1;
            keep.get(i - 1).copied().unwrap_or(true)
        });
        self.edges.clear();
        self.poses = vec![None; self.frames.len()];
        self.err = vec![0.0; self.frames.len()];
    }

    /// World pose of frame `i` in the app's convention (camera-to-world, x right, y up, looking down −z),
    /// column-major, plus the depth scale. None if the frame was not registered.
    pub fn pose_gl(&self, i: usize) -> Option<([f32; 16], f32)> {
        let p = self.poses.get(i)?.as_ref()?;
        // CV (x right, y down, z forward) → GL (x right, y up, looks −z): flip y and z, in the
        // camera frame AND in the world frame, so the first camera is upright and floors are down.
        let f = [1.0, -1.0, -1.0];
        let mut m = [0f32; 16];
        for r in 0..3 {
            for c in 0..3 {
                m[4 * c + r] = (f[r] * f[c] * p.r[r][c]) as f32;
            }
            m[12 + r] = (f[r] * p.p[r]) as f32;
        }
        m[15] = 1.0;
        Some((m, p.ls.exp() as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic room, cameras on an orbit that comes back to the start; depth with a different
    /// scale error per frame; descriptors are shared per 3D point (as real matches would be).
    /// `gap`: from this frame on the descriptors are a different set, so nothing matches across the gap (a blurry stretch);
    /// `gyro`: every frame also gets its true orientation (what the phone's gyro would say).
    fn synthetic_room(gap: Option<usize>, gyro: bool) -> (Sfm, Vec<(R, V)>) {
        let mut seed = 99u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1_000_000) as f64 / 1_000_000.0
        };
        // points on the four walls + floor + ceiling of a 5 x 3 x 4 m room around the origin
        let mut pts: Vec<V> = vec![];
        for _ in 0..1400 {
            let (a, b) = (rnd(), rnd());
            pts.push(match (rnd() * 6.0) as usize {
                0 => [-2.5, a * 3.0 - 1.5, b * 4.0 - 2.0],
                1 => [2.5, a * 3.0 - 1.5, b * 4.0 - 2.0],
                2 => [a * 5.0 - 2.5, b * 3.0 - 1.5, -2.0],
                3 => [a * 5.0 - 2.5, b * 3.0 - 1.5, 2.0],
                4 => [a * 5.0 - 2.5, -1.5, b * 4.0 - 2.0],
                _ => [a * 5.0 - 2.5, 1.5, b * 4.0 - 2.0],
            });
        }
        let descs: Vec<[u64; 4]> = (0..pts.len())
            .map(|_| {
                [
                    rnd().to_bits() ^ 0x1234,
                    (rnd() * 1e9) as u64 * 7919,
                    (rnd() * 1e9) as u64 * 104729,
                    (rnd() * 1e9) as u64 * 1299709,
                ]
            })
            .collect();
        let descs2: Vec<[u64; 4]> = descs
            .iter()
            .map(|d| [!d[0], d[1] ^ 0xdead_beef, d[2] ^ 0xfeed, d[3] ^ 0xface_cafe])
            .collect();
        let (w, h) = (480usize, 640usize);
        let fov = 1.15f64;
        let f = 0.5 * h as f64 / (0.5 * fov).tan();
        let mut sfm = Sfm::new(fov);
        // camera path: stand near the centre, turn a full circle (loop), small sideways drift
        let n = 24;
        let mut truth: Vec<(R, V)> = vec![];
        for k in 0..n {
            let yaw = k as f64 / n as f64 * std::f64::consts::TAU * 0.96;
            let r = exp([0.0, yaw, 0.0]);
            let pos = [0.25 * (yaw * 2.0).sin(), 0.0, 0.2 * (yaw).cos()];
            truth.push((r, pos));
            let sc = 0.8 + 0.4 * rnd();
            let mut fr = Frame {
                w,
                h,
                xy: vec![],
                desc: vec![],
                z: vec![],
                gyro: gyro.then_some(r),
            };
            for (pi, p) in pts.iter().enumerate() {
                let c = apply_t(&r, sub(*p, pos)); // camera coords (z forward)
                if c[2] < 0.3 {
                    continue;
                }
                let (u, v) = (
                    f * c[0] / c[2] + w as f64 / 2.0,
                    f * c[1] / c[2] + h as f64 / 2.0,
                );
                if u < 5.0 || v < 5.0 || u > w as f64 - 5.0 || v > h as f64 - 5.0 {
                    continue;
                }
                fr.xy.push([
                    (u + (rnd() - 0.5) * 0.8) as f32,
                    (v + (rnd() - 0.5) * 0.8) as f32,
                ]);
                let mut d = if gap.is_some_and(|g| k >= g) {
                    descs2[pi]
                } else {
                    descs[pi]
                };
                d[0] ^= 1 << ((rnd() * 60.0) as u32); // a little descriptor noise
                fr.desc.push(d);
                fr.z.push((c[2] / sc * (1.0 + (rnd() - 0.5) * 0.06)) as f32);
            }
            sfm.frames.push(fr);
        }
        (sfm, truth)
    }

    /// Worst rotation error (degrees) of the placed frames relative to frame 0, against the truth (gauge-free).
    fn worst_rotation_error(sfm: &Sfm, truth: &[(R, V)]) -> f64 {
        let cvr = |i: usize| sfm.poses[i].unwrap().r; // camera→world in the CV convention
        (0..truth.len())
            .filter(|&i| sfm.poses[i].is_some())
            .map(|i| {
                let est = mul(&transpose(&cvr(0)), &cvr(i)); // frame i relative to frame 0
                let tru = mul(&transpose(&truth[0].0), &truth[i].0);
                angle(&mul(&transpose(&est), &tru)).to_degrees()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn recovers_a_loop_of_cameras_with_scale_errors_in_the_depth() {
        let (mut sfm, truth) = synthetic_room(None, false);
        let n = truth.len();
        let reg = sfm.solve();
        eprintln!("{}", sfm.log);
        assert_eq!(reg, n, "registered {reg}/{n}");
        let worst = worst_rotation_error(&sfm, &truth);
        assert!(worst < 1.5, "worst rotation error {worst}°");
        // positions: similarity-align estimate to truth, then check the residual
        let src: Vec<V> = (0..n).map(|i| sfm.poses[i].unwrap().p).collect();
        let dst: Vec<V> = truth.iter().map(|t| t.1).collect();
        let sim = umeyama(&src, &dst).unwrap();
        let err = (0..n)
            .map(|i| norm(sub(sim.apply(src[i]), dst[i])))
            .fold(0.0, f64::max);
        assert!(err < 0.08, "worst position error {err} m");
    }

    #[test]
    fn a_featureless_gap_splits_the_solve_and_the_gyro_bridges_it() {
        let n = 24;
        // without the gyro only the component of the best connected frame is placed
        let (mut plain, _) = synthetic_room(Some(12), false);
        let reg_plain = plain.solve();
        assert!(reg_plain < n, "expected a split, placed {reg_plain}/{n}");
        // with the gyro the rotation carries across the gap and every frame is placed
        let (mut sfm, truth) = synthetic_room(Some(12), true);
        let reg = sfm.solve();
        eprintln!("{}", sfm.log);
        assert_eq!(reg, n, "placed {reg}/{n} (without gyro {reg_plain})");
        assert!(sfm.log.contains("bridged by the gyro"));
        let worst = worst_rotation_error(&sfm, &truth);
        assert!(
            worst < 3.0,
            "worst rotation error {worst}° with the gyro bridge"
        );
        // translation across the gap is unknown (held), so positions are only roughly right: well inside the 0.5 m drift
        let src: Vec<V> = (0..n).map(|i| sfm.poses[i].unwrap().p).collect();
        let dst: Vec<V> = truth.iter().map(|t| t.1).collect();
        let sim = umeyama(&src, &dst).unwrap();
        let err = (0..n)
            .map(|i| norm(sub(sim.apply(src[i]), dst[i])))
            .fold(0.0, f64::max);
        assert!(err < 0.6, "worst position error {err} m");
    }

    #[test]
    fn the_gyro_changes_nothing_when_the_features_connect_everything() {
        let (mut a, _) = synthetic_room(None, false);
        let (mut b, truth) = synthetic_room(None, true);
        assert_eq!((a.solve(), b.solve()), (24, 24));
        assert!(!b.log.contains("bridged"), "{}", b.log);
        assert!(worst_rotation_error(&b, &truth) < 1.5);
    }

    #[test]
    fn the_root_comes_from_the_largest_component_not_from_the_densest_pocket() {
        let edge = |i: usize, j: usize, inliers: usize| Edge {
            i,
            j,
            sim: Sim3 {
                s: 1.0,
                r: I3,
                t: [0.0; 3],
            },
            inliers: vec![(0, 0); inliers],
        };
        // a tight pocket 0-1-2 with 500 inliers per edge, and a chain 3-4-5-6-7 with 50 per edge
        let mut edges = vec![edge(0, 1, 500), edge(1, 2, 500), edge(0, 2, 500)];
        edges.extend((3..7).map(|i| edge(i, i + 1, 50)));
        let mut deg = vec![0usize; 8];
        for e in &edges {
            deg[e.i] += e.inliers.len();
            deg[e.j] += e.inliers.len();
        }
        let root = choose_root(8, &edges, &deg).unwrap();
        assert!((3..8).contains(&root), "root {root} is in the small pocket");
        assert_eq!(choose_root(3, &[], &[0, 0, 0]), None);
    }

    #[test]
    fn retain_drops_frames_and_the_rest_solves_again() {
        let mut s = Sfm::new(1.0);
        for _ in 0..4 {
            s.frames.push(Frame::from_image(
                &[0u8; 64 * 64],
                64,
                64,
                &[1.0; 16],
                4,
                4,
                100,
            ));
        }
        s.poses = vec![None; 4];
        s.retain(&[false, true, true, false]);
        assert_eq!((s.frames.len(), s.poses.len(), s.err.len()), (2, 2, 2));
        assert_eq!(s.solve(), 0); // plain images: nothing to connect, but it must not panic
    }

    /// Dev harness: `SFM_DUMP=dir cargo test --release real_dump -- --ignored --nocapture`
    /// (dir holds meta.txt "w h dw dh" and kNNN.rgba / kNNN.f32 written by the browser).
    #[test]
    #[ignore]
    fn real_dump() {
        let Ok(dir) = std::env::var("SFM_DUMP") else {
            return;
        };
        let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap();
        let v: Vec<usize> = meta
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let fov: f64 = std::env::var("FOV")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(67.0f64)
            .to_radians();
        let mut sfm = Sfm::new(fov);
        let mut i = 0;
        while let Ok(rgba) = std::fs::read(format!("{dir}/k{i:03}.rgba")) {
            let d = std::fs::read(format!("{dir}/k{i:03}.f32")).unwrap();
            let depth: Vec<f32> = d
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let gray: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| ((299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32) / 1000) as u8)
                .collect();
            sfm.frames.push(Frame::from_image(
                &gray, v[0], v[1], &depth, v[2], v[3], 1200,
            ));
            i += 1;
        }
        if let Ok(q) = std::env::var("QUAR") {
            sfm.quarantine_px = q.parse().unwrap();
        }
        // SWEEP=1: placed frames per field of view (vertical, degrees of the long side as in the app), to see what connects
        if std::env::var("SWEEP").is_ok() {
            let (w, h) = (v[0] as f64, v[1] as f64);
            for deg in (50..=130).step_by(10) {
                let long = (deg as f64).to_radians();
                sfm.fov_y = if w >= h {
                    2.0 * ((long / 2.0).tan() * h / w).atan()
                } else {
                    long
                };
                let reg = sfm.solve();
                let errs: Vec<f64> = (0..sfm.frames.len())
                    .filter(|&k| sfm.poses[k].is_some())
                    .map(|k| sfm.err[k])
                    .collect();
                let mean = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
                eprintln!(
                    "fov {deg:3}°: placed {reg:2}/{}  mean err {mean:.2} px  edges {}",
                    sfm.frames.len(),
                    sfm.edges.len()
                );
            }
        }
        if std::env::var("COMPONENTS").is_ok() {
            let long = std::env::var("FOV")
                .ok()
                .and_then(|x| x.parse::<f64>().ok())
                .unwrap_or(90.0)
                .to_radians();
            let (w, h) = (v[0] as f64, v[1] as f64);
            sfm.fov_y = if w >= h {
                2.0 * ((long / 2.0).tan() * h / w).atan()
            } else {
                long
            };
            sfm.solve();
            let n = sfm.frames.len();
            let mut comp: Vec<usize> = (0..n).collect();
            fn find(c: &mut Vec<usize>, i: usize) -> usize {
                if c[i] != i {
                    let r = find(c, c[i]);
                    c[i] = r;
                }
                c[i]
            }
            for e in &sfm.edges {
                let (a, b) = (find(&mut comp, e.i), find(&mut comp, e.j));
                comp[a] = b;
            }
            let mut sizes = std::collections::BTreeMap::new();
            for i in 0..n {
                let r = find(&mut comp, i);
                sizes.entry(r).or_insert_with(Vec::new).push(i);
            }
            let mut v2: Vec<&Vec<usize>> = sizes.values().collect();
            v2.sort_by_key(|c| std::cmp::Reverse(c.len()));
            for c in v2.iter().take(8) {
                eprintln!("component of {:2}: {:?}", c.len(), c);
            }
            let placed: Vec<usize> = (0..n).filter(|&k| sfm.poses[k].is_some()).collect();
            eprintln!("placed {:?}", placed);
        }
        let nf: Vec<usize> = sfm.frames.iter().map(|f| f.xy.len()).collect();
        eprintln!("{} frames, features per frame: {:?}", i, nf);
        let t = std::time::Instant::now();
        let reg = sfm.solve();
        eprintln!("registered {reg}; {}; {:?}", sfm.log, t.elapsed());
        eprintln!(
            "missing: {:?}",
            (0..sfm.frames.len())
                .filter(|&k| sfm.poses[k].is_none())
                .collect::<Vec<_>>()
        );
        for k in 0..sfm.frames.len().saturating_sub(1) {
            let m = orb::match_features(&sfm.frames[k].desc, &sfm.frames[k + 1].desc, 0.8);
            eprint!("{}:{} ", k, m.len());
        }
        eprintln!();
        if let Some(e) = sfm.edges.first() {
            eprintln!(
                "first edge {}→{} inliers {} s {:.2}",
                e.i,
                e.j,
                e.inliers.len(),
                e.sim.s
            );
        }
    }
}
