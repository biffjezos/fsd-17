//! Flatten the fused map: points that sit on a wall, floor or ceiling but have slightly wrong depth
//! (they form several thin sheets next to each other) are moved onto one plane per surface.
//!
//! Directions come from the room's Manhattan axes plus any other big plane. Along each direction the
//! offsets of the points whose normal follows it are clustered; every cluster collapses to its centre.

use crate::layout::manhattan_axes;
use crate::map::NO_CLASS;
use crate::math::{xform_point, Intr, M4};
use crate::splat::{find_planes, normals};

type V = [f64; 3];

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Debug, Default, Clone)]
pub struct FlatStats {
    pub directions: usize,
    pub surfaces: usize,
    pub snapped: usize,
    pub points: usize,
    /// The surfaces that were flattened onto: (unit normal, offset along it).
    pub planes: Vec<(V, f64)>,
}

const BIN: f64 = 0.03;
/// A cluster counts as a wall / floor / ceiling only if it is thin and large. Thickness is judged on points that
/// were seen more than once (a single sighting may be a wrong-depth ghost; repeated sightings are real shape):
/// a blanket or a bed has real relief and fails this test, so it keeps its detail.
/// Flat enough to be a plane whatever its colour.
const VERY_FLAT: f64 = 0.035;
const MAX_SPREAD: f64 = 0.05;
/// Thicker than that is allowed for a large surface of plain colour (depth noise grows with distance).
const MAX_SPREAD_PLAIN: f64 = 0.10;
const PLAIN_COLOUR: f64 = 35.0;
/// Smallest area (m²) of a flat surface.
const MIN_AREA: f64 = 0.5;

/// ADE20K classes that are building structure: wall, building, floor, ceiling, windowpane, door, painting.
pub fn structural_class(c: u8) -> bool {
    matches!(c, 0 | 1 | 3 | 5 | 8 | 14 | 22)
}

/// Class of surfel `i`; `NO_CLASS` when no labels were given.
fn class_of(cls: &[u8], i: usize) -> u8 {
    cls.get(i).copied().unwrap_or(NO_CLASS)
}

/// Outcome of the wall test: `strict` = flatten it; `relaxed` = flatten it if it is the ceiling or the floor.
struct Verdict {
    strict: bool,
    relaxed: bool,
}

fn judge_surface(
    pos: &[f32],
    col: &[u8],
    wt: &[f32],
    cls: &[u8],
    axis: V,
    centre: f64,
    members: &[usize],
) -> Verdict {
    let a = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let cr = |p: V, q: V| {
        [
            p[1] * q[2] - p[2] * q[1],
            p[2] * q[0] - p[0] * q[2],
            p[0] * q[1] - p[1] * q[0],
        ]
    };
    let c = cr(axis, a);
    let l = dot(c, c).sqrt().max(1e-12);
    let u = [c[0] / l, c[1] / l, c[2] / l];
    let v = cr(axis, u);
    let (mut us, mut vs): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    let mut off: Vec<f64> = vec![];
    let repeated = members.iter().filter(|&&i| wt[i] >= 2.0).count();
    let use_repeated = repeated * 4 >= members.len();
    for &i in members {
        let q = [
            pos[i * 4] as f64,
            pos[i * 4 + 1] as f64,
            pos[i * 4 + 2] as f64,
        ];
        us.push(dot(q, u));
        vs.push(dot(q, v));
        if !use_repeated || wt[i] >= 2.0 {
            off.push(dot(q, axis) - centre);
        }
    }
    off.sort_by(|a, b| a.total_cmp(b));
    let med = off[off.len() / 2];
    let mut dev: Vec<f64> = off.iter().map(|o| (o - med).abs()).collect();
    dev.sort_by(|a, b| a.total_cmp(b));
    let spread = 1.4826 * dev[dev.len() / 2];
    us.sort_by(|a, b| a.total_cmp(b));
    vs.sort_by(|a, b| a.total_cmp(b));
    let pct = |s: &[f64], f: f64| s[((s.len() - 1) as f64 * f) as usize];
    let area = (pct(&us, 0.97) - pct(&us, 0.03)) * (pct(&vs, 0.97) - pct(&vs, 0.03));
    #[cfg(test)]
    eprintln!(
        "cluster axis {:.2?} n {} spread {spread:.3} area {area:.2} repeated {repeated}",
        axis,
        members.len()
    );
    // plain colour is the other sign of a wall (low-texture surfaces are the planar regions of the literature)
    let (mut s, mut s2) = ([0.0f64; 3], [0.0f64; 3]);
    for &i in members {
        for k in 0..3 {
            let c = col[i * 4 + k] as f64;
            s[k] += c;
            s2[k] += c * c;
        }
    }
    let nm = members.len() as f64;
    let cstd = ((0..3)
        .map(|k| (s2[k] / nm - (s[k] / nm).powi(2)).max(0.0))
        .sum::<f64>()
        / 3.0)
        .sqrt();
    #[cfg(test)]
    eprintln!("   colour std {cstd:.1}");
    // Semantic labels decide when most of the surface is labelled (ManhattanSDF / PlanarGS: planar priors
    // only on wall-like regions): structure is flat whatever the depth noise, furniture and bedding never are.
    let labelled = members
        .iter()
        .filter(|&&i| class_of(cls, i) != NO_CLASS)
        .count();
    if labelled * 10 >= members.len() * 3 {
        let structural = members
            .iter()
            .filter(|&&i| structural_class(class_of(cls, i)))
            .count() as f64
            / labelled as f64;
        if structural >= 0.6 {
            let ok = area >= 0.3 && spread <= 0.15;
            return Verdict {
                strict: ok,
                relaxed: ok,
            };
        }
        if structural <= 0.3 {
            return Verdict {
                strict: false,
                relaxed: false,
            };
        }
    }
    Verdict {
        strict: area >= MIN_AREA
            && (spread <= VERY_FLAT
                || (cstd <= PLAIN_COLOUR
                    && (spread <= MAX_SPREAD || (spread <= MAX_SPREAD_PLAIN && area >= 2.5)))),
        // the floor and the ceiling are the extreme flat surfaces along gravity: a looser test is enough
        relaxed: area >= 1.5 && cstd <= 45.0 && spread <= 0.12,
    }
}
/// How closely a point's normal must follow a direction to count for it (cosine, about 22°).
const ALIGN: f64 = 0.92;

/// Offsets along `axis` for points whose normal follows it, clustered into surfaces.
/// Returns (centre, member point indices) per surface, biggest first.
#[allow(clippy::too_many_arguments)]
fn surfaces(
    pos: &[f32],
    nrm: &[f32],
    col: &[u8],
    wt: &[f32],
    cls: &[u8],
    skip: &[bool],
    axis: V,
    reach: f64,
    min_pts: usize,
) -> Vec<(f64, Vec<usize>, Verdict)> {
    let n = pos.len() / 4;
    let mut items: Vec<(f64, usize)> = vec![];
    for i in 0..n {
        if skip[i] {
            continue;
        }
        let m = [
            nrm[i * 3] as f64,
            nrm[i * 3 + 1] as f64,
            nrm[i * 3 + 2] as f64,
        ];
        if dot(m, axis).abs() < ALIGN {
            continue;
        }
        let q = [
            pos[i * 4] as f64,
            pos[i * 4 + 1] as f64,
            pos[i * 4 + 2] as f64,
        ];
        items.push((dot(q, axis), i));
    }
    if items.len() < min_pts {
        return vec![];
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let lo = items[items.len() / 200].0;
    let hi = items[items.len() - 1 - items.len() / 200].0;
    let nb = (((hi - lo) / BIN) as usize + 2).min(40_000);
    let mut hist = vec![0usize; nb];
    for &(o, _) in &items {
        if o >= lo && o <= hi {
            hist[((o - lo) / BIN) as usize] += 1;
        }
    }
    let w = (reach / BIN) as usize;
    let mut alive = vec![true; items.len()];
    let mut out = vec![];
    for _ in 0..24 {
        // densest window of ±w bins that is not yet claimed
        let mut best = (0usize, 0usize);
        let mut run: usize = hist[..=w.min(nb - 1)].iter().sum();
        for c in 0..nb {
            if c > 0 {
                if c + w < nb {
                    run += hist[c + w];
                }
                if c > w {
                    run -= hist[c - w - 1];
                }
            }
            if run > best.0 {
                best = (run, c);
            }
        }
        if best.0 < min_pts {
            break;
        }
        // mean-shift to the cluster centre, then claim everything within reach
        let mut centre = lo + (best.1 as f64 + 0.5) * BIN;
        for _ in 0..6 {
            let (mut s, mut k) = (0.0, 0.0);
            for (t, &(o, _)) in items.iter().enumerate() {
                if alive[t] && (o - centre).abs() < reach {
                    s += o;
                    k += 1.0;
                }
            }
            if k > 0.0 {
                centre = s / k;
            }
        }
        let mut members = vec![];
        for (t, &(o, i)) in items.iter().enumerate() {
            if alive[t] && (o - centre).abs() < reach {
                alive[t] = false;
                members.push(i);
                if o >= lo && o <= hi {
                    hist[((o - lo) / BIN) as usize] -= 1;
                }
            }
        }
        if members.len() >= min_pts {
            let v = judge_surface(pos, col, wt, cls, axis, centre, &members);
            out.push((centre, members, v));
        }
    }
    out
}

/// Move points onto planes, in place. `reach` is how far (metres) from a plane's centre a point may
/// lie and still be pulled onto it.
/// `up` is the direction of gravity (opposite), used to find the floor and the ceiling.
pub fn flatten(
    pos: &mut [f32],
    col: &[u8],
    wt: &[f32],
    cls: &[u8],
    reach: f64,
    up: V,
) -> FlatStats {
    let n = pos.len() / 4;
    let mut st = FlatStats {
        points: n,
        ..Default::default()
    };
    if n < 500 {
        return st;
    }
    let nrm = normals(pos);
    let planes = find_planes(pos, &nrm, 24);
    let pn: Vec<(V, usize)> = planes
        .iter()
        .map(|p| {
            let v = [p.n[0] as f64, p.n[1] as f64, p.n[2] as f64];
            let l = dot(v, v).sqrt().max(1e-12);
            ([v[0] / l, v[1] / l, v[2] / l], p.count)
        })
        .collect();
    let mut dirs: Vec<V> = manhattan_axes(&pn).map(|a| a.to_vec()).unwrap_or_default();
    let min_pts = (n / 150).clamp(150, 2000);
    let mut by_count = pn.clone();
    by_count.sort_by_key(|p| std::cmp::Reverse(p.1));
    for (v, c) in by_count {
        if c >= min_pts * 2 && dirs.iter().all(|d| dot(*d, v).abs() < 0.95) {
            dirs.push(v);
        }
    }
    st.directions = dirs.len();
    let corner_ok = corners_clear(&dirs.iter().map(|d| (*d, 0.0)).collect::<Vec<_>>(), up);
    let mut done = vec![false; n];
    let mut found: Vec<(V, f64)> = vec![];
    for axis in dirs {
        let all = surfaces(pos, &nrm, col, wt, cls, &done, axis, reach, min_pts);
        let vertical = dot(axis, up).abs() > 0.85;
        let height = |c: f64| c * dot(axis, up).signum();
        let relaxed: Vec<usize> = (0..all.len()).filter(|&k| all[k].2.relaxed).collect();
        // the ceiling is built only once two walls meet at a clear corner
        let top = if corner_ok {
            relaxed
                .iter()
                .copied()
                .max_by(|&a, &b| height(all[a].0).total_cmp(&height(all[b].0)))
        } else {
            None
        };
        let bottom = relaxed
            .iter()
            .copied()
            .min_by(|&a, &b| height(all[a].0).total_cmp(&height(all[b].0)));
        for (k, (centre, members, verdict)) in all.into_iter().enumerate() {
            let structural = verdict.strict || (vertical && (Some(k) == top || Some(k) == bottom));
            // a sheet labelled floor or ceiling that is clearly not level is a depth error (a tilted second
            // floor), not a floor: it is left for the pass below to pull onto the level one
            let level = dot(axis, up).abs() > 0.94;
            let flat_class = members
                .iter()
                .filter(|&&i| matches!(class_of(cls, i), 3 | 5))
                .count()
                * 10
                >= members.len() * 6;
            if !structural || (flat_class && !level) {
                continue;
            }
            st.surfaces += 1;
            found.push((axis, centre));
            for i in members {
                let q = [
                    pos[i * 4] as f64,
                    pos[i * 4 + 1] as f64,
                    pos[i * 4 + 2] as f64,
                ];
                let shift = centre - dot(q, axis);
                for k in 0..3 {
                    pos[i * 4 + k] += (axis[k] * shift) as f32;
                }
                done[i] = true;
                st.snapped += 1;
            }
        }
    }
    // points whose normal was unreliable but that lie right on a found surface follow it as well
    for i in 0..n {
        if done[i] || (class_of(cls, i) != NO_CLASS && !structural_class(class_of(cls, i))) {
            continue;
        }
        let q = [
            pos[i * 4] as f64,
            pos[i * 4 + 1] as f64,
            pos[i * 4 + 2] as f64,
        ];
        // labelled structure may be pulled in from further away, but only onto a surface of the right
        // orientation: floor and ceiling onto a horizontal one (this removes the tilted second floor that
        // depth errors make), walls onto a vertical one
        let c = class_of(cls, i);
        let (r, only): (f64, Option<bool>) = match c {
            3 | 5 => (reach * 5.0, Some(true)),
            0 | 1 | 8 | 14 | 22 => (reach * 2.5, Some(false)),
            _ => (reach, None),
        };
        let near = found
            .iter()
            .filter(|&&(a, _)| only.is_none_or(|v| (dot(a, up).abs() > 0.85) == v))
            .map(|&(a, c)| (c - dot(q, a), a))
            .filter(|(s, _)| s.abs() < r)
            .min_by(|x, y| x.0.abs().total_cmp(&y.0.abs()));
        if let Some((shift, a)) = near {
            for k in 0..3 {
                pos[i * 4 + k] += (a[k] * shift) as f32;
            }
            st.snapped += 1;
        }
    }
    st.planes = found;
    st
}

/// Two clearly different walls meet at a corner: at least two vertical surfaces whose normals are about 90° apart.
/// Only then is the ceiling worth building (until the corners are clear its plane would be a guess in the air).
pub fn corners_clear(planes: &[(V, f64)], up: V) -> bool {
    let walls: Vec<V> = planes
        .iter()
        .map(|p| p.0)
        .filter(|a| dot(*a, up).abs() < 0.3)
        .collect();
    walls
        .iter()
        .enumerate()
        .any(|(i, a)| walls[i + 1..].iter().any(|b| dot(*a, *b).abs() < 0.2))
}

/// Gravity as the found surfaces see it: the mean of the normals of the (nearly) level surfaces, signed like `up`.
/// A room is level, so this is truer than any estimate from camera directions. None if there is no level surface.
pub fn level_up(planes: &[(V, f64)], up: V) -> Option<V> {
    let mut s = [0.0; 3];
    let mut n = 0;
    for (a, _) in planes {
        let d = dot(*a, up);
        if d.abs() > 0.85 {
            for k in 0..3 {
                s[k] += a[k] * d.signum();
            }
            n += 1;
        }
    }
    let l = dot(s, s).sqrt();
    if n > 0 && l > 1e-9 {
        return Some([s[0] / l, s[1] / l, s[2] / l]);
    }
    // no floor / ceiling seen (a camera looking straight at a wall): walls are vertical, so gravity is perpendicular to them.
    // Two walls fix it completely (their common perpendicular); one wall only removes the part of the old estimate that
    // points along the wall's normal, which is exactly the "tower of Pisa" tilt of a wall seen by a tilted camera.
    let walls: Vec<V> = planes
        .iter()
        .map(|p| p.0)
        .filter(|a| dot(*a, up).abs() < 0.4)
        .collect();
    let first = *walls.first()?;
    let second = walls.iter().find(|b| dot(first, **b).abs() < 0.9);
    let cand = match second {
        Some(b) => cross(first, *b),
        None => {
            let d = dot(up, first);
            [
                up[0] - first[0] * d,
                up[1] - first[1] * d,
                up[2] - first[2] * d,
            ]
        }
    };
    let l = dot(cand, cand).sqrt();
    if l < 1e-9 {
        return None;
    }
    let sg = if dot(cand, up) >= 0.0 { 1.0 } else { -1.0 };
    Some([sg * cand[0] / l, sg * cand[1] / l, sg * cand[2] / l])
}

/// Second pass: depth that was seen on a wall, floor or ceiling is moved along its own camera ray onto the
/// surface found in the first pass. A monocular depth map tilts a floor differently in every view (the more
/// the camera looks down, the more), which stacks tilted copies of the floor; the ray–plane intersection puts
/// every view's floor on the one level plane. Returns the corrected depth (0 stays 0).
#[allow(clippy::too_many_arguments)]
pub fn refine_depth(
    depth: &[f32],
    labels: &[u8],
    dw: usize,
    dh: usize,
    intr: &Intr,
    cam_to_world: &M4,
    planes: &[(V, f64)],
    up: V,
) -> Vec<f32> {
    let mut out = depth.to_vec();
    if labels.len() != dw * dh || planes.is_empty() {
        return out;
    }
    let c = [
        cam_to_world[12] as f64,
        cam_to_world[13] as f64,
        cam_to_world[14] as f64,
    ];
    for y in 0..dh {
        for x in 0..dw {
            let i = y * dw + x;
            let d = depth[i];
            let (limit, level) = match labels[i] {
                3 | 5 => (1.2, true),
                0 | 1 | 8 | 14 | 22 => (0.5, false),
                _ => continue,
            };
            if d <= 0.0 {
                continue;
            }
            let (u, v) = ((x as f32 + 0.5) / dw as f32, (y as f32 + 0.5) / dh as f32);
            let q = xform_point(cam_to_world, intr.unproject(u, v, d));
            let q = [q[0] as f64, q[1] as f64, q[2] as f64];
            let dir = [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
            let best = planes
                .iter()
                .filter(|(a, _)| (dot(*a, up).abs() > 0.94) == level)
                .map(|&(a, o)| (o - dot(a, q), a, o))
                .filter(|(s, _, _)| s.abs() < limit)
                .min_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
            let Some((_, a, o)) = best else { continue };
            let len = dot(dir, dir).sqrt().max(1e-9);
            let slope = dot(a, dir);
            if slope.abs() / len < 0.05 {
                continue; // the ray grazes the plane: the intersection would be wild
            }
            let t = (o - dot(a, c)) / slope;
            if t > 0.4 && t < 3.0 {
                out[i] = (d as f64 * t) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod refine {
    use super::*;
    use crate::math::perspective;

    #[test]
    fn floor_pixels_with_a_tilted_depth_land_on_the_level_floor() {
        let (w, h) = (40usize, 30usize);
        let fov = 1.0f32;
        let proj = perspective(fov, w as f32 / h as f32, 0.05, 100.0);
        let intr = Intr::from_proj(&proj);
        let id: M4 = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let th = (fov / 2.0).tan();
        let (mut depth, mut labels) = (vec![0f32; w * h], vec![255u8; w * h]);
        for y in 0..h {
            let yn = 1.0 - 2.0 * (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                if yn < -0.2 {
                    let d_true = 1.4 / (-yn * th);
                    // the further down the picture, the more the depth overshoots (a tilted floor)
                    depth[y * w + x] = d_true * (1.0 + 0.4 * (-yn));
                    labels[y * w + x] = 3;
                }
            }
        }
        let planes = vec![([0.0, 1.0, 0.0], -1.4)];
        let out = refine_depth(&depth, &labels, w, h, &intr, &id, &planes, [0.0, 1.0, 0.0]);
        let mut worst = 0f32;
        for i in 0..w * h {
            if labels[i] == 3 {
                let (x, y) = (i % w, i / w);
                let q = intr.unproject(
                    (x as f32 + 0.5) / w as f32,
                    (y as f32 + 0.5) / h as f32,
                    out[i],
                );
                worst = worst.max((q[1] + 1.4).abs());
            }
        }
        assert!(worst < 0.01, "worst floor error {worst} m");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_sheets_of_one_wall_become_one() {
        let mut seed = 5u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let mut pos = vec![];
        // floor, ceiling, wall x=0, and wall z=0 seen as three sheets 0, 6 and 11 cm apart
        for _ in 0..6000 {
            pos.extend([r() * 4.0, 0.0, r() * 3.0, 0.03]);
            pos.extend([r() * 4.0, 2.5, r() * 3.0, 0.03]);
            pos.extend([0.0, r() * 2.5, r() * 3.0, 0.03]);
            let z = [0.0, 0.06, 0.11][(r() * 3.0) as usize % 3];
            pos.extend([r() * 4.0, r() * 2.5, z, 0.03]);
        }
        let wt = vec![3.0f32; pos.len() / 4];
        let col = vec![200u8; pos.len()];
        let s = flatten(&mut pos, &col, &wt, &[], 0.12, [0.0, 1.0, 0.0]);
        eprintln!("{s:?}");
        assert!(s.surfaces >= 4, "{s:?}");
        let mut zs: Vec<f32> = (0..pos.len() / 4)
            .filter(|&i| {
                pos[i * 4] > 0.2
                    && pos[i * 4 + 2] < 0.2
                    && pos[i * 4 + 1] > 0.2
                    && pos[i * 4 + 1] < 2.3
            })
            .map(|i| pos[i * 4 + 2])
            .collect();
        zs.sort_by(|a, b| a.total_cmp(b));
        let med = zs[zs.len() / 2];
        let tight = zs.iter().filter(|z| (**z - med).abs() < 0.02).count();
        assert!(
            tight as f32 / zs.len() as f32 > 0.97,
            "only {tight} of {} in one sheet",
            zs.len()
        );
    }
}

#[cfg(test)]
mod keeps_relief {
    use super::*;

    #[test]
    fn a_patterned_blanket_keeps_its_relief_while_the_walls_go_flat() {
        let mut seed = 77u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let (mut pos, mut col) = (vec![], vec![]);
        let mut add = |p: [f32; 3], c: [u8; 3]| {
            pos.extend([p[0], p[1], p[2], 0.03]);
            col.extend([c[0], c[1], c[2], 255]);
        };
        for _ in 0..8000 {
            // two walls and a floor, plain colour, each seen with 3 cm depth noise
            add([r() * 4.0, r() * 2.5, (r() - 0.5) * 0.06], [225, 225, 220]);
            add([(r() - 0.5) * 0.06, r() * 2.5, r() * 4.0], [225, 225, 220]);
            add(
                [r() * 4.0, (r() - 0.5) * 0.06 - 0.02, r() * 4.0],
                [190, 170, 140],
            );
        }
        let blanket: Vec<usize> = (3 * 8000..3 * 8000 + 3000).collect();
        for _ in 0..3000 {
            // a blanket on a bed: 1.6 x 1 m, folds up to 8 cm high, loud pattern
            let (x, z) = (1.0 + r() * 1.6, 1.0 + r() * 1.0);
            let y = 0.5 + 0.08 * (x * 9.0).sin() * (z * 7.0).cos();
            let c = if ((x * 12.0) as i32 + (z * 12.0) as i32) % 2 == 0 {
                [30, 90, 200]
            } else {
                [230, 230, 240]
            };
            add([x, y, z], c);
        }
        let before: Vec<f32> = blanket.iter().map(|&i| pos[i * 4 + 1]).collect();
        let wt = vec![3.0f32; pos.len() / 4];
        let s = flatten(&mut pos, &col, &wt, &[], 0.2, [0.0, 1.0, 0.0]);
        let after: Vec<f32> = blanket.iter().map(|&i| pos[i * 4 + 1]).collect();
        let moved = before
            .iter()
            .zip(&after)
            .filter(|(a, b)| (**a - **b).abs() > 1e-4)
            .count();
        assert!(s.surfaces >= 3, "{s:?}");
        assert!(moved < 300, "{moved} of 3000 blanket points were flattened");
        // the walls are flat now
        let mut zs: Vec<f32> = (0..8000).map(|k| pos[(k * 3) * 4 + 2]).collect();
        zs.sort_by(|a, b| a.total_cmp(b));
        let med = zs[zs.len() / 2];
        let tight = zs.iter().filter(|z| (**z - med).abs() < 0.005).count();
        assert!(
            tight > 7000,
            "only {tight} of 8000 wall points are on the plane"
        );
    }

    #[test]
    fn a_wall_alone_levels_a_tilted_camera() {
        // camera pitched 12 degrees: the estimated up is rotated about x; the wall's normal is the true horizontal +z seen from it
        let t = 12f64.to_radians();
        let up = [0.0, t.cos(), t.sin()]; // wrong: leans along the wall normal
        let wall = [([0.0, 0.0, 1.0], -2.0)];
        let u = level_up(&wall, up).unwrap();
        assert!(
            dot(u, wall[0].0).abs() < 1e-9,
            "up must be perpendicular to the wall: {u:?}"
        );
        assert!(u[1] > 0.999, "{u:?}");
        // two walls fix it completely
        let walls = [([0.0, 0.0, 1.0], -2.0), ([1.0, 0.0, 0.0], -3.0)];
        let u2 = level_up(&walls, up).unwrap();
        assert!((u2[1] - 1.0).abs() < 1e-9, "{u2:?}");
    }

    #[test]
    fn labels_override_the_geometry_guess() {
        let mut seed = 9u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let (mut pos, mut col, mut cls) = (vec![], vec![], vec![]);
        let mut add = |p: [f32; 3], c: [u8; 3], k: u8| {
            pos.extend([p[0], p[1], p[2], 0.03]);
            col.extend([c[0], c[1], c[2], 255]);
            cls.push(k);
        };
        for _ in 0..6000 {
            // a wall that is thick (+-6 cm) and has a loud pattern: geometry alone would keep it as relief
            let c = if r() < 0.5 {
                [30, 90, 200]
            } else {
                [230, 230, 240]
            };
            add([r() * 4.0, r() * 2.5, (r() - 0.5) * 0.12], c, 0);
            add([(r() - 0.5) * 0.12, r() * 2.5, r() * 4.0], c, 0);
            add([r() * 4.0, (r() - 0.5) * 0.12, r() * 4.0], c, 3);
        }
        // a perfectly smooth, plain mattress top that geometry alone would flatten
        let bed: Vec<usize> = (18000..21000).collect();
        for _ in 0..3000 {
            add(
                [1.0 + r() * 1.6, 0.5 + (r() - 0.5) * 0.01, 1.0 + r()],
                [200, 200, 200],
                7,
            );
        }
        let before: Vec<f32> = bed.iter().map(|&i| pos[i * 4 + 1]).collect();
        let wt = vec![3.0f32; pos.len() / 4];
        flatten(&mut pos, &col, &wt, &cls, 0.2, [0.0, 1.0, 0.0]);
        let moved = bed
            .iter()
            .zip(&before)
            .filter(|(&i, b)| (pos[i * 4 + 1] - **b).abs() > 1e-4)
            .count();
        assert!(moved < 100, "{moved} of 3000 bed points were flattened");
        let mut zs: Vec<f32> = (0..6000).map(|k| pos[(k * 3) * 4 + 2]).collect();
        zs.sort_by(|a, b| a.total_cmp(b));
        let med = zs[zs.len() / 2];
        let tight = zs.iter().filter(|z| (**z - med).abs() < 0.005).count();
        assert!(
            tight > 5000,
            "only {tight} of 6000 labelled wall points are flat"
        );
    }

    #[test]
    fn a_tilted_second_floor_labelled_floor_is_pulled_onto_the_real_floor() {
        let mut seed = 21u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let (mut pos, mut col, mut cls) = (vec![], vec![], vec![]);
        let mut add = |p: [f32; 3], k: u8| {
            pos.extend([p[0], p[1], p[2], 0.03]);
            col.extend([190u8, 170, 140, 255]);
            cls.push(k);
        };
        for _ in 0..6000 {
            add([r() * 4.0, (r() - 0.5) * 0.04, r() * 4.0], 3);
            add([r() * 4.0, r() * 2.5, (r() - 0.5) * 0.04], 0);
        }
        // a sheet rising at 25 degrees above the floor, also labelled floor
        let ramp: Vec<usize> = (12000..13500).collect();
        for _ in 0..1500 {
            let z = 1.0 + r() * 1.5;
            add(
                [r() * 4.0, 0.1 + (z - 1.0) * 25f32.to_radians().tan(), z],
                3,
            );
        }
        let wt = vec![3.0f32; pos.len() / 4];
        flatten(&mut pos, &col, &wt, &cls, 0.2, [0.0, 1.0, 0.0]);
        let on_floor = ramp
            .iter()
            .filter(|&&i| pos[i * 4 + 1].abs() < 0.03)
            .count();
        assert!(
            on_floor > 1200,
            "only {on_floor} of 1500 ramp points are on the floor"
        );
    }
}

#[cfg(test)]
mod ceilings {
    use super::*;

    #[test]
    fn a_noisy_ceiling_is_flattened_but_an_equally_noisy_table_top_is_not() {
        let mut seed = 3u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let (mut pos, mut col) = (vec![], vec![]);
        let mut add = |p: [f32; 3], c: u8| {
            pos.extend([p[0], p[1], p[2], 0.03]);
            col.extend([c, c, c, 255]);
        };
        for _ in 0..6000 {
            add([r() * 2.0, 0.0 + (r() - 0.5) * 0.04, r() * 2.0], 120); // floor, flat
            add(
                [r() * 2.0, 2.5 + (r() - 0.5) * 0.16, r() * 2.0],
                if r() < 0.5 { 90 } else { 170 },
            ); // noisy ceiling, mixed colours
            add(
                [r() * 1.6, 0.8 + (r() - 0.5) * 0.16, r() * 1.6],
                if r() < 0.5 { 90 } else { 170 },
            ); // table top, same noise
        }
        // two walls meeting at a corner: only then is the ceiling built
        for _ in 0..3000 {
            add([(r() - 0.5) * 0.02, r() * 2.5, r() * 2.0], 200);
            add([r() * 2.0, r() * 2.5, (r() - 0.5) * 0.02], 200);
        }
        let wt = vec![3.0f32; pos.len() / 4];
        let table: Vec<usize> = (0..18000).filter(|i| i % 3 == 2).collect();
        let (c0, t0): (Vec<f32>, Vec<f32>) = (
            (0..18000)
                .filter(|i| i % 3 == 1)
                .map(|i| pos[i * 4 + 1])
                .collect(),
            table.iter().map(|&i| pos[i * 4 + 1]).collect(),
        );
        flatten(&mut pos, &col, &wt, &[], 0.2, [0.0, 1.0, 0.0]);
        let spread = |v: Vec<f32>| {
            let (lo, hi) = v
                .iter()
                .fold((f32::MAX, f32::MIN), |a, y| (a.0.min(*y), a.1.max(*y)));
            hi - lo
        };
        let c1: Vec<f32> = (0..18000)
            .filter(|i| i % 3 == 1)
            .map(|i| pos[i * 4 + 1])
            .collect();
        let t1: Vec<f32> = table.iter().map(|&i| pos[i * 4 + 1]).collect();
        let flat = c1.iter().filter(|y| (**y - 2.5).abs() < 0.01).count();
        assert!(
            spread(c0) > 0.12 && flat * 100 > c1.len() * 95,
            "ceiling should flatten: {flat} of {}",
            c1.len()
        );
        assert!(
            spread(t1.clone()) > 0.12,
            "table top must keep its relief ({})",
            spread(t1)
        );
        let _ = t0;
    }
}

#[cfg(test)]
mod dev {
    use super::*;

    /// Dev harness: FLAT_DIR holds map_pos.f32 / map_col.u8 exported from the app; writes flat_pos.f32.
    #[test]
    #[ignore]
    fn real_flatten() {
        let Ok(dir) = std::env::var("FLAT_DIR") else {
            return;
        };
        let reach: f64 = std::env::var("REACH")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(0.12);
        let bytes = std::fs::read(format!("{dir}/map_pos.f32")).unwrap();
        let mut pos: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let t = std::time::Instant::now();
        let wt: Vec<f32> = std::fs::read(format!("{dir}/map_w.f32"))
            .map(|b| {
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            })
            .unwrap_or_else(|_| vec![3.0; pos.len() / 4]);
        let col = std::fs::read(format!("{dir}/map_col.u8")).unwrap();
        let s = flatten(&mut pos, &col, &wt, &[], reach, [0.0, 1.0, 0.0]);
        eprintln!("{s:?} in {:?}", t.elapsed());
        let out: Vec<u8> = pos.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/flat_pos.f32"), out).unwrap();
    }
}
