//! Flatten the fused map: points that sit on a wall, floor or ceiling but have slightly wrong depth
//! (they form several thin sheets next to each other) are moved onto one plane per surface.
//!
//! Directions come from the room's Manhattan axes plus any other big plane. Along each direction the
//! offsets of the points whose normal follows it are clustered; every cluster collapses to its centre.

use crate::layout::manhattan_axes;
use crate::splat::{find_planes, normals};

type V = [f64; 3];

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FlatStats {
    pub directions: usize,
    pub surfaces: usize,
    pub snapped: usize,
    pub points: usize,
}

const BIN: f64 = 0.03;
/// How closely a point's normal must follow a direction to count for it (cosine, about 22°).
const ALIGN: f64 = 0.92;

/// Offsets along `axis` for points whose normal follows it, clustered into surfaces.
/// Returns (centre, member point indices) per surface, biggest first.
fn surfaces(
    pos: &[f32],
    nrm: &[f32],
    skip: &[bool],
    axis: V,
    reach: f64,
    min_pts: usize,
) -> Vec<(f64, Vec<usize>)> {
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
            out.push((centre, members));
        }
    }
    out
}

/// Move points onto planes, in place. `reach` is how far (metres) from a plane's centre a point may
/// lie and still be pulled onto it.
pub fn flatten(pos: &mut [f32], reach: f64) -> FlatStats {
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
    let mut done = vec![false; n];
    let mut found: Vec<(V, f64)> = vec![];
    for axis in dirs {
        for (centre, members) in surfaces(pos, &nrm, &done, axis, reach, min_pts) {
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
        if done[i] {
            continue;
        }
        let q = [
            pos[i * 4] as f64,
            pos[i * 4 + 1] as f64,
            pos[i * 4 + 2] as f64,
        ];
        let near = found
            .iter()
            .map(|&(a, c)| (c - dot(q, a), a))
            .filter(|(s, _)| s.abs() < reach)
            .min_by(|x, y| x.0.abs().total_cmp(&y.0.abs()));
        if let Some((shift, a)) = near {
            for k in 0..3 {
                pos[i * 4 + k] += (a[k] * shift) as f32;
            }
            st.snapped += 1;
        }
    }
    st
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
        let s = flatten(&mut pos, 0.12);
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
        let s = flatten(&mut pos, reach);
        eprintln!("{s:?} in {:?}", t.elapsed());
        let out: Vec<u8> = pos.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/flat_pos.f32"), out).unwrap();
    }
}
