//! Room layout from the surfel map: big planes → the room's dominant axes (walls meet at 90°) →
//! duplicate planes merged → one rectangle per wall / floor / ceiling.
//! Output per rectangle: 4 corners (12 floats, in order around the edge) + mean colour r g b (0-255).

use crate::splat::{find_planes, normals};

type V = [f64; 3];

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V) -> V {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Three orthogonal axes that explain the most plane points, or None with fewer than two usable planes.
pub(crate) fn manhattan_axes(planes: &[(V, usize)]) -> Option<[V; 3]> {
    let mut best: Option<(f64, [V; 3])> = None;
    for (i, (ni, _)) in planes.iter().enumerate() {
        for (nj, _) in planes.iter().skip(i + 1) {
            if dot(*ni, *nj).abs() > 0.3 {
                continue;
            }
            let a = *ni;
            let b = unit([
                nj[0] - dot(*nj, a) * a[0],
                nj[1] - dot(*nj, a) * a[1],
                nj[2] - dot(*nj, a) * a[2],
            ]);
            let c = cross(a, b);
            let score: f64 = planes
                .iter()
                .map(|(n, k)| {
                    let m = dot(*n, a).abs().max(dot(*n, b).abs()).max(dot(*n, c).abs());
                    if m > 0.9 {
                        *k as f64 * m
                    } else {
                        0.0
                    }
                })
                .sum();
            if best.as_ref().is_none_or(|x| score > x.0) {
                best = Some((score, [a, b, c]));
            }
        }
    }
    best.map(|b| b.1)
}

/// Rectangles of the room, 15 floats each (see module doc).
pub fn room_layout(pos: &[f32], col: &[u8]) -> Vec<f32> {
    let n = pos.len() / 4;
    if n < 500 {
        return vec![];
    }
    let nrm = normals(pos);
    let planes = find_planes(pos, &nrm, 14);
    let pn: Vec<(V, usize)> = planes
        .iter()
        .map(|p| (unit([p.n[0] as f64, p.n[1] as f64, p.n[2] as f64]), p.count))
        .collect();
    let Some(axes) = manhattan_axes(&pn) else {
        return vec![];
    };
    // every point goes to the axis its normal follows; points are grouped per axis by their offset along it
    let tol = |p: &[f32]| 0.06 + 0.02 * ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt();
    let in_plane: Vec<bool> = {
        // only points that lie on one of the detected planes (the rest is furniture and clutter)
        (0..n)
            .map(|i| {
                let q = &pos[i * 4..i * 4 + 3];
                let m = &nrm[i * 3..i * 3 + 3];
                planes.iter().any(|p| {
                    ((p.n[0] * q[0] + p.n[1] * q[1] + p.n[2] * q[2] + p.d) as f64).abs() < tol(q)
                        && (m[0] * p.n[0] + m[1] * p.n[1] + m[2] * p.n[2]).abs() > 0.75
                })
            })
            .collect()
    };
    let mut out = vec![];
    for (ai, axis) in axes.iter().enumerate() {
        // points on this axis: normal within ~25° of it
        let mut pts: Vec<(f64, usize)> = vec![];
        for i in 0..n {
            if !in_plane[i] {
                continue;
            }
            let m = &nrm[i * 3..i * 3 + 3];
            if dot([m[0] as f64, m[1] as f64, m[2] as f64], *axis).abs() < 0.9 {
                continue;
            }
            let q = [
                pos[i * 4] as f64,
                pos[i * 4 + 1] as f64,
                pos[i * 4 + 2] as f64,
            ];
            pts.push((dot(q, *axis), i));
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        // 1D clustering of offsets: a gap of more than 12 cm starts a new plane (duplicates from drift merge)
        let mut start = 0;
        while start < pts.len() {
            let mut end = start + 1;
            while end < pts.len() && pts[end].0 - pts[end - 1].0 < 0.12 {
                end += 1;
            }
            let group = &pts[start..end];
            start = end;
            if group.len() < 400 {
                continue;
            }
            let off = group[group.len() / 2].0;
            let (u, v) = {
                let a = if axis[0].abs() < 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let u = unit(cross(*axis, a));
                (u, cross(*axis, u))
            };
            let (mut us, mut vs): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
            let mut c = [0.0f64; 3];
            for &(_, i) in group {
                let q = [
                    pos[i * 4] as f64,
                    pos[i * 4 + 1] as f64,
                    pos[i * 4 + 2] as f64,
                ];
                us.push(dot(q, u));
                vs.push(dot(q, v));
                for k in 0..3 {
                    c[k] += col[i * 4 + k] as f64 / group.len() as f64;
                }
            }
            us.sort_by(|a, b| a.total_cmp(b));
            vs.sort_by(|a, b| a.total_cmp(b));
            let pct = |s: &[f64], f: f64| s[((s.len() - 1) as f64 * f) as usize];
            let (u0, u1, v0, v1) = (
                pct(&us, 0.03),
                pct(&us, 0.97),
                pct(&vs, 0.03),
                pct(&vs, 0.97),
            );
            if (u1 - u0) * (v1 - v0) < 0.3 {
                continue;
            }
            for (cu, cv) in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)] {
                for k in 0..3 {
                    out.push((axis[k] * off + u[k] * cu + v[k] * cv) as f32);
                }
            }
            out.extend([c[0] as f32, c[1] as f32, c[2] as f32]);
        }
        let _ = ai;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rotated_box_room_with_a_doubled_wall_gives_six_rectangles() {
        let mut seed = 11u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f64 / 16777216.0
        };
        // room 4 x 2.5 x 3 m in its own frame, rotated about all three axes
        let rot = |p: V| -> V {
            let (a, b, c) = (0.5f64, 0.3f64, 0.2f64);
            let (x, y, z) = (
                p[0],
                p[1] * a.cos() - p[2] * a.sin(),
                p[1] * a.sin() + p[2] * a.cos(),
            );
            let (x, z) = (x * b.cos() + z * b.sin(), -x * b.sin() + z * b.cos());
            [x * c.cos() - y * c.sin(), x * c.sin() + y * c.cos(), z]
        };
        let (w, h, d) = (4.0, 2.5, 3.0);
        let mut pos = vec![];
        let mut col = vec![];
        let mut add = |p: V, colr: [u8; 3]| {
            let q = rot(p);
            pos.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32, 0.05]);
            col.extend_from_slice(&[colr[0], colr[1], colr[2], 255]);
        };
        let noise = |r: &mut dyn FnMut() -> f64| (r() - 0.5) * 0.02;
        for _ in 0..9000 {
            add([r() * w, noise(&mut r), r() * d], [200, 200, 200]); // floor
            add([r() * w, h + noise(&mut r), r() * d], [250, 250, 250]); // ceiling
            add([noise(&mut r), r() * h, r() * d], [180, 120, 90]); // wall x=0
            add([w + noise(&mut r), r() * h, r() * d], [90, 120, 180]); // wall x=w
            add([r() * w, r() * h, noise(&mut r)], [120, 180, 90]); // wall z=0
            add([r() * w, r() * h, d + noise(&mut r)], [200, 200, 100]); // wall z=d
        }
        for _ in 0..3000 {
            add([noise(&mut r) + 0.07, r() * h, r() * d], [180, 120, 90]); // the same wall, drifted 7 cm
        }
        let lay = room_layout(&pos, &col);
        let k = lay.len() / 15;
        assert_eq!(k, 6, "expected 6 rectangles, got {k}");
        // total area of the rectangles ≈ the room's surface area (2·(4·3 + 4·2.5 + 3·2.5) = 59)
        let mut area = 0.0;
        for i in 0..k {
            let c = &lay[i * 15..i * 15 + 12];
            let e1 = [c[3] - c[0], c[4] - c[1], c[5] - c[2]];
            let e2 = [c[9] - c[0], c[10] - c[1], c[11] - c[2]];
            let cr = cross(
                [e1[0] as f64, e1[1] as f64, e1[2] as f64],
                [e2[0] as f64, e2[1] as f64, e2[2] as f64],
            );
            area += dot(cr, cr).sqrt();
        }
        assert!((area - 59.0).abs() < 8.0, "area {area}");
    }
}
