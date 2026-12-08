//! Objects as boxes: every group of surfels that carries the same non-structural class (bed, table, chair, tv, laptop ...) and
//! hangs together in space becomes one box, aligned to the room's grid (edges parallel to the walls, one axis up).
//! Boxes are the first, coarse model of everything that is not wall / floor / ceiling; real pixels paint their faces later.

use crate::flatten::structural_class;
use crate::map::NO_CLASS;
use std::collections::HashMap;

type V = [f64; 3];

/// A grid-aligned box: point = a·ax[0] + b·ax[1] + h·ax[2] with a, b, h in the given ranges (ax[2] is up).
#[derive(Clone, Debug)]
pub struct Obox {
    pub cls: u8,
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub h: [f64; 2],
    pub ax: [V; 3],
    pub col: [u8; 3],
    pub n: usize,
}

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

/// The room's horizontal grid axes: wall directions modulo 90° (circular mean), or any horizontal axis if there is no wall.
pub fn grid_axes(wall_normals: &[V], up: V) -> (V, V) {
    let up = unit(up);
    let seed = if up[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let e1 = unit(cross(up, seed));
    let e2 = cross(up, e1);
    let (mut sx, mut sy) = (0.0, 0.0);
    for &n in wall_normals {
        if dot(n, up).abs() < 0.3 {
            let t = dot(n, e2).atan2(dot(n, e1));
            sx += (4.0 * t).cos();
            sy += (4.0 * t).sin();
        }
    }
    let yaw = if sx == 0.0 && sy == 0.0 {
        0.0
    } else {
        sy.atan2(sx) / 4.0
    };
    let a = [
        e1[0] * yaw.cos() + e2[0] * yaw.sin(),
        e1[1] * yaw.cos() + e2[1] * yaw.sin(),
        e1[2] * yaw.cos() + e2[2] * yaw.sin(),
    ];
    (a, cross(up, a))
}

fn pct(v: &mut [f64], lo: f64, hi: f64) -> [f64; 2] {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n < 50 {
        return [v[0], v[n - 1]];
    }
    [
        v[((n - 1) as f64 * lo) as usize],
        v[((n - 1) as f64 * hi) as usize],
    ]
}

/// Boxes of the non-structural labelled surfels. `voxel`: how far apart points may be and still belong to one object (m).
pub fn object_boxes(
    pos: &[f32],
    col: &[u8],
    cls: &[u8],
    up: V,
    wall_normals: &[V],
    voxel: f64,
    min_points: usize,
) -> Vec<Obox> {
    let up = unit(up);
    let (ax_a, ax_b) = grid_axes(wall_normals, up);
    let key = |i: usize| {
        let p = &pos[i * 4..i * 4 + 3];
        (
            (p[0] as f64 / voxel).floor() as i32,
            (p[1] as f64 / voxel).floor() as i32,
            (p[2] as f64 / voxel).floor() as i32,
            cls[i],
        )
    };
    let mut vox: HashMap<(i32, i32, i32, u8), Vec<usize>> = HashMap::new();
    for (i, &c) in cls.iter().enumerate().take(pos.len() / 4) {
        if c == NO_CLASS || structural_class(c) {
            continue;
        }
        vox.entry(key(i)).or_default().push(i);
    }
    // connected components over neighbouring voxels of the same class
    let keys: Vec<_> = vox.keys().copied().collect();
    let idx: HashMap<_, _> = keys.iter().enumerate().map(|(k, &v)| (v, k)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (k, &(x, y, z, c)) in keys.iter().enumerate() {
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(&j) = idx.get(&(x + dx, y + dy, z + dz, c)) {
                        let (a, b) = (find(&mut parent, k), find(&mut parent, j));
                        if a != b {
                            parent[a] = b;
                        }
                    }
                }
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for (k, key) in keys.iter().enumerate() {
        let r = find(&mut parent, k);
        groups.entry(r).or_default().extend(&vox[key]);
    }
    let mut out = vec![];
    for (_, pts) in groups {
        if pts.len() < min_points {
            continue;
        }
        let at = |i: usize| {
            [
                pos[i * 4] as f64,
                pos[i * 4 + 1] as f64,
                pos[i * 4 + 2] as f64,
            ]
        };
        let (mut va, mut vb, mut vh) = (vec![], vec![], vec![]);
        let mut sum = [0.0f64; 3];
        for &i in &pts {
            let p = at(i);
            va.push(dot(p, ax_a));
            vb.push(dot(p, ax_b));
            vh.push(dot(p, up));
            for (k, s) in sum.iter_mut().enumerate() {
                *s += col[i * 4 + k] as f64;
            }
        }
        let (mut a, mut b, mut h) = (
            pct(&mut va, 0.02, 0.98),
            pct(&mut vb, 0.02, 0.98),
            pct(&mut vh, 0.02, 0.98),
        );
        // only the visible skin is known: a box is at least 6 cm thick (growing down from a seen top, sideways otherwise)
        for r in [&mut a, &mut b] {
            if r[1] - r[0] < 0.06 {
                let m = (r[0] + r[1]) / 2.0;
                *r = [m - 0.03, m + 0.03];
            }
        }
        if h[1] - h[0] < 0.06 {
            h[0] = h[1] - 0.06;
        }
        let (da, db, dh) = (a[1] - a[0], b[1] - b[0], h[1] - h[0]);
        if da * db * dh < 0.002 || da.max(db).max(dh) > 4.5 {
            continue;
        }
        let n = pts.len() as f64;
        out.push(Obox {
            cls: cls[pts[0]],
            a,
            b,
            h,
            ax: [ax_a, ax_b, up],
            col: [(sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8],
            n: pts.len(),
        });
    }
    out.sort_by_key(|x| std::cmp::Reverse(x.n));
    out
}

/// Support: a box stands on the floor or on the box below it (laptop on table, bed on the floor). Its bottom is lowered
/// onto that support if the gap is at most `max_drop` (the box was only seen from above / the side); boxes that float
/// higher than that keep their own bottom.
pub fn settle(boxes: &mut [Obox], floor_h: Option<f64>, max_drop: f64) {
    let tops: Vec<Obox> = boxes.to_vec();
    for (i, b) in boxes.iter_mut().enumerate() {
        let overlap = |x: [f64; 2], y: [f64; 2]| (x[1].min(y[1]) - x[0].max(y[0])).max(0.0);
        let area = (b.a[1] - b.a[0]) * (b.b[1] - b.b[0]);
        let mut support = floor_h;
        for (j, t) in tops.iter().enumerate() {
            if j == i || t.h[1] > b.h[0] + 0.15 || t.h[1] < b.h[0] - max_drop {
                continue; // not below this box
            }
            let ov = overlap(b.a, t.a) * overlap(b.b, t.b);
            if ov > 0.3 * area && t.h[1] > support.unwrap_or(f64::MIN) {
                support = Some(t.h[1]);
            }
        }
        if let Some(s) = support {
            if b.h[0] > s && b.h[0] - s <= max_drop {
                b.h[0] = s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turned_table_and_a_laptop_on_it_become_two_grid_aligned_boxes() {
        let mut seed = 5u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f64 / 16777216.0
        };
        let yaw = 20f64.to_radians();
        let (ca, sa) = (yaw.cos(), yaw.sin());
        let world = |a: f64, b: f64, h: f64| [a * ca - b * sa, h, a * sa + b * ca]; // up = +y
        let mut pos = vec![];
        let mut col = vec![];
        let mut cls = vec![];
        let mut add = |p: [f64; 3], c: u8| {
            pos.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32, 0.02]);
            col.extend_from_slice(&[100, 80, 60, 255]);
            cls.push(c);
        };
        for _ in 0..4000 {
            add(world(r() * 1.2, r() * 0.7, 0.72 + r() * 0.02), 15); // table top 1.2 x 0.7 at 0.72 m
        }
        for _ in 0..800 {
            add(
                world(0.4 + r() * 0.35, 0.2 + r() * 0.25, 0.75 + r() * 0.02),
                134,
            ); // laptop on it
        }
        for _ in 0..500 {
            add(world(r() * 3.0, r() * 3.0, 0.0), 3); // floor: structural, ignored
        }
        // two walls fix the grid: normals along the turned axes
        let walls = [[ca, 0.0, sa], [-sa, 0.0, ca]];
        let boxes = object_boxes(&pos, &col, &cls, [0.0, 1.0, 0.0], &walls, 0.12, 30);
        assert_eq!(boxes.len(), 2, "{boxes:?}");
        let t = boxes.iter().find(|b| b.cls == 15).unwrap();
        let (ea, eb) = ((t.a[1] - t.a[0]), (t.b[1] - t.b[0]));
        let (ea, eb) = (ea.max(eb), ea.min(eb));
        assert!(
            (ea - 1.2).abs() < 0.1 && (eb - 0.7).abs() < 0.1,
            "{ea} {eb}"
        );
        let l = boxes.iter().find(|b| b.cls == 134).unwrap();
        assert!(l.h[0] > t.h[0] + 0.02, "laptop is on top of the table");
    }
}
