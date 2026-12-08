//! Surface normals for the surfel map, so each surfel can be drawn as a flat
//! 3D Gaussian (a thin ellipse lying in the surface) instead of a round dot.

use crate::flatten::structural_class;
use crate::map::NO_CLASS;
use crate::math::{xform_point, Intr, M4};
use std::collections::HashMap;

/// Unit normal per point (3 floats each) from a local plane fit over nearby points.
/// `pos` is x, y, z, radius per point. Points with too few neighbours get (0, 0, 0):
/// the renderer then draws them as round dots.
pub fn normals(pos: &[f32]) -> Vec<f32> {
    let n = pos.len() / 4;
    let mut out = vec![0.0f32; n * 3];
    if n == 0 {
        return out;
    }
    let mut radii: Vec<f32> = (0..n).map(|i| pos[i * 4 + 3]).collect();
    radii.sort_by(|a, b| a.total_cmp(b));
    let cell = (radii[n / 2] * 3.0).max(1e-3);
    let key = |p: &[f32]| -> (i32, i32, i32) {
        (
            (p[0] / cell).floor() as i32,
            (p[1] / cell).floor() as i32,
            (p[2] / cell).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for i in 0..n {
        grid.entry(key(&pos[i * 4..i * 4 + 3]))
            .or_default()
            .push(i as u32);
    }
    for i in 0..n {
        let p = &pos[i * 4..i * 4 + 4];
        let (kx, ky, kz) = key(p);
        let reach = (p[3] * 3.0).max(cell * 0.75);
        let (mut c, mut cnt) = ([0.0f64; 3], 0.0f64);
        let mut near: Vec<[f64; 3]> = vec![];
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(v) = grid.get(&(kx + dx, ky + dy, kz + dz)) else {
                        continue;
                    };
                    for &j in v {
                        let q = &pos[j as usize * 4..j as usize * 4 + 3];
                        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= reach * reach {
                            near.push([q[0] as f64, q[1] as f64, q[2] as f64]);
                            for k in 0..3 {
                                c[k] += q[k] as f64;
                            }
                            cnt += 1.0;
                        }
                    }
                }
            }
        }
        if cnt < 5.0 {
            continue;
        }
        for v in c.iter_mut() {
            *v /= cnt;
        }
        let mut cov = [[0.0f64; 3]; 3];
        for q in &near {
            let d = [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
            for a in 0..3 {
                for b in 0..3 {
                    cov[a][b] += d[a] * d[b];
                }
            }
        }
        // smallest eigenvector of cov = largest of (trace·I − cov): power iteration
        let tr = cov[0][0] + cov[1][1] + cov[2][2];
        let mut v = [0.577, 0.577, 0.577];
        for _ in 0..24 {
            let mut w = [0.0f64; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let m = if a == b { tr - cov[a][b] } else { -cov[a][b] };
                    w[a] += m * v[b];
                }
            }
            let l = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            if l < 1e-18 {
                break;
            }
            v = [w[0] / l, w[1] / l, w[2] / l];
        }
        for k in 0..3 {
            out[i * 3 + k] = v[k] as f32;
        }
    }
    out
}

/// A detected plane: unit normal `n` and offset `d` (n·x + d = 0), and how many points lie on it.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub n: [f32; 3],
    pub d: f32,
    pub count: usize,
    /// In-plane axes of the texture / cells (zero = pick any, see `plane_basis`). Set by `snap_planes`: u lies flat on the world grid.
    pub u: [f32; 3],
    pub v: [f32; 3],
}

fn dist(pl: &Plane, p: &[f32]) -> f32 {
    pl.n[0] * p[0] + pl.n[1] * p[1] + pl.n[2] * p[2] + pl.d
}

/// Find the big flat surfaces (ceiling, floor, walls) with RANSAC over points + normals.
/// Each plane is refit to its inliers, and its inliers are removed before the next search.
pub fn find_planes(pos: &[f32], nrm: &[f32], max_planes: usize) -> Vec<Plane> {
    let n = pos.len() / 4;
    let mut left: Vec<u32> = (0..n as u32)
        .filter(|&i| nrm[i as usize * 3..i as usize * 3 + 3] != [0.0, 0.0, 0.0])
        .collect();
    let mut out = vec![];
    let mut seed = 0x9e3779b9u32;
    let mut rnd = |m: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % m.max(1)
    };
    let tol = |p: &[f32]| 0.05 + 0.025 * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    for _ in 0..max_planes {
        if left.len() < 300 {
            break;
        }
        let sample: Vec<u32> = (0..left.len().min(3000))
            .map(|_| left[rnd(left.len())])
            .collect();
        let mut best: Option<(usize, Plane)> = None;
        for _ in 0..160 {
            let i = left[rnd(left.len())] as usize;
            let (p, nn) = (&pos[i * 4..i * 4 + 3], &nrm[i * 3..i * 3 + 3]);
            let pl = Plane {
                n: [nn[0], nn[1], nn[2]],
                d: -(nn[0] * p[0] + nn[1] * p[1] + nn[2] * p[2]),
                count: 0,
                u: [0.0; 3],
                v: [0.0; 3],
            };
            let score = sample
                .iter()
                .filter(|&&j| {
                    let j = j as usize;
                    let q = &pos[j * 4..j * 4 + 3];
                    let m = &nrm[j * 3..j * 3 + 3];
                    dist(&pl, q).abs() < tol(q)
                        && (m[0] * pl.n[0] + m[1] * pl.n[1] + m[2] * pl.n[2]).abs() > 0.75
                })
                .count();
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pl));
            }
        }
        let Some((score, mut pl)) = best else {
            break;
        };
        if score * left.len() < sample.len() * (left.len() / 50).max(300) {
            break; // under ~2% of what is left: not a real plane
        }
        // refit on all inliers: plane through their centroid, normal = smallest principal axis
        for _ in 0..2 {
            let inl: Vec<usize> = left
                .iter()
                .map(|&j| j as usize)
                .filter(|&j| {
                    let q = &pos[j * 4..j * 4 + 3];
                    let m = &nrm[j * 3..j * 3 + 3];
                    dist(&pl, q).abs() < tol(q)
                        && (m[0] * pl.n[0] + m[1] * pl.n[1] + m[2] * pl.n[2]).abs() > 0.75
                })
                .collect();
            if inl.len() < 50 {
                break;
            }
            let k = inl.len() as f64;
            let mut c = [0.0f64; 3];
            for &j in &inl {
                for a in 0..3 {
                    c[a] += pos[j * 4 + a] as f64 / k;
                }
            }
            let mut cov = [[0.0f64; 3]; 3];
            for &j in &inl {
                let d = [
                    pos[j * 4] as f64 - c[0],
                    pos[j * 4 + 1] as f64 - c[1],
                    pos[j * 4 + 2] as f64 - c[2],
                ];
                for a in 0..3 {
                    for b in 0..3 {
                        cov[a][b] += d[a] * d[b];
                    }
                }
            }
            let tr = cov[0][0] + cov[1][1] + cov[2][2];
            let mut v = [pl.n[0] as f64, pl.n[1] as f64, pl.n[2] as f64];
            for _ in 0..30 {
                let mut w = [0.0f64; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        w[a] += (if a == b { tr - cov[a][b] } else { -cov[a][b] }) * v[b];
                    }
                }
                let l = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-30);
                v = [w[0] / l, w[1] / l, w[2] / l];
            }
            pl.n = [v[0] as f32, v[1] as f32, v[2] as f32];
            pl.d = -(v[0] * c[0] + v[1] * c[1] + v[2] * c[2]) as f32;
            pl.count = inl.len();
        }
        if pl.count < 300 {
            break;
        }
        left.retain(|&j| {
            let j = j as usize;
            let q = &pos[j * 4..j * 4 + 3];
            let m = &nrm[j * 3..j * 3 + 3];
            !(dist(&pl, q).abs() < tol(q)
                && (m[0] * pl.n[0] + m[1] * pl.n[1] + m[2] * pl.n[2]).abs() > 0.75)
        });
        out.push(pl);
    }
    out
}

/// Splats for drawing: points on a plane are flattened onto it and merged into big flat cells
/// (a ceiling becomes a few hundred splats, perfectly flat); everything else is kept as is.
/// Output is 11 floats per splat: x y z radius, nx ny nz, r g b a (0-255), and the count of merged points is dropped.
pub fn planar_splats(
    pos: &[f32],
    nrm: &[f32],
    col: &[u8],
    planes: &[Plane],
    cls: &[u8],
    cell: f32,
) -> Splatted {
    let n = pos.len() / 4;
    let mut owner = vec![u8::MAX; n];
    for i in 0..n {
        let (q, m) = (&pos[i * 4..i * 4 + 3], &nrm[i * 3..i * 3 + 3]);
        if m == [0.0, 0.0, 0.0] {
            continue;
        }
        // bed, curtains, shelves... keep their own depth: only wall-like or unlabelled points join a plane
        if let Some(&c) = cls.get(i) {
            if keeps_own_depth(c) {
                continue;
            }
        }
        let tol = 0.05 + 0.025 * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let mut best = (tol, u8::MAX);
        for (k, pl) in planes.iter().enumerate() {
            let d = dist(pl, q).abs();
            if d < best.0 && (m[0] * pl.n[0] + m[1] * pl.n[1] + m[2] * pl.n[2]).abs() > 0.75 {
                best = (d, k as u8);
            }
        }
        owner[i] = best.1;
    }
    let mut out = Vec::with_capacity(n * 11);
    let mut cell_out: Vec<f32> = vec![];
    let mut meta: Vec<(u8, i32, i32)> = vec![];
    type Acc = ([f64; 3], [f64; 4], f64);
    let mut cells: HashMap<(u8, i32, i32), Acc> = HashMap::new();
    for i in 0..n {
        let q = &pos[i * 4..i * 4 + 3];
        let c = &col[i * 4..i * 4 + 4];
        if owner[i] == u8::MAX {
            out.extend_from_slice(&[
                q[0],
                q[1],
                q[2],
                pos[i * 4 + 3],
                nrm[i * 3],
                nrm[i * 3 + 1],
                nrm[i * 3 + 2],
                c[0] as f32,
                c[1] as f32,
                c[2] as f32,
                c[3] as f32,
            ]);
            continue;
        }
        let pl = &planes[owner[i] as usize];
        let d = dist(pl, q);
        let f = [q[0] - d * pl.n[0], q[1] - d * pl.n[1], q[2] - d * pl.n[2]]; // flattened onto the plane
        let (u, v) = plane_basis(pl);
        let (x, y) = (
            f[0] * u[0] + f[1] * u[1] + f[2] * u[2],
            f[0] * v[0] + f[1] * v[1] + f[2] * v[2],
        );
        let e = cells
            .entry((
                owner[i],
                (x / cell).floor() as i32,
                (y / cell).floor() as i32,
            ))
            .or_insert(([0.0; 3], [0.0; 4], 0.0));
        for (acc, v) in e.0.iter_mut().zip(f) {
            *acc += v as f64;
        }
        for (acc, v) in e.1.iter_mut().zip(c) {
            *acc += *v as f64;
        }
        e.2 += 1.0;
    }
    // holes inside a flat surface (nothing seen there: occlusion, a window's dark glass) are closed:
    // an empty cell with filled cells to its left, right, above and below within `REACH` cells takes their colour
    const REACH: i32 = 8;
    let mut fills: Vec<(u8, i32, i32, [f64; 4])> = vec![];
    for (k, pl) in planes.iter().enumerate() {
        let k = k as u8;
        let keys: Vec<(i32, i32)> = cells
            .keys()
            .filter(|c| c.0 == k)
            .map(|c| (c.1, c.2))
            .collect();
        if keys.len() < 150 {
            continue;
        }
        let (x0, x1) = (
            keys.iter().map(|c| c.0).min().unwrap(),
            keys.iter().map(|c| c.0).max().unwrap(),
        );
        let (y0, y1) = (
            keys.iter().map(|c| c.1).min().unwrap(),
            keys.iter().map(|c| c.1).max().unwrap(),
        );
        if (x1 - x0 + 1) as i64 * (y1 - y0 + 1) as i64 > 4_000_000 {
            continue;
        }
        let colour = |x: i32, y: i32| -> Option<[f64; 4]> {
            cells
                .get(&(k, x, y))
                .map(|(_, c, w)| [c[0] / w, c[1] / w, c[2] / w, c[3] / w])
        };
        for y in y0..=y1 {
            for x in x0..=x1 {
                if cells.contains_key(&(k, x, y)) {
                    continue;
                }
                let mut seen = [None; 4];
                for (j, (dx, dy)) in [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().enumerate() {
                    for r in 1..=REACH {
                        if let Some(c) = colour(x + dx * r, y + dy * r) {
                            seen[j] = Some(c);
                            break;
                        }
                    }
                }
                if seen.iter().all(|s| s.is_some()) {
                    let mut m = [0.0; 4];
                    for c in seen.iter().flatten() {
                        for t in 0..4 {
                            m[t] += c[t] / 4.0;
                        }
                    }
                    fills.push((k, x, y, m));
                }
            }
        }
        let _ = pl;
    }
    for ((k, cx, cy), (p, c, w)) in cells.iter() {
        let pl = &planes[*k as usize];
        meta.push((*k, *cx, *cy));
        cell_out.extend_from_slice(&[
            (p[0] / w) as f32,
            (p[1] / w) as f32,
            (p[2] / w) as f32,
            cell * 0.75,
            pl.n[0],
            pl.n[1],
            pl.n[2],
            (c[0] / w) as f32,
            (c[1] / w) as f32,
            (c[2] / w) as f32,
            (c[3] / w) as f32,
        ]);
    }
    for (k, x, y, m) in fills {
        let pl = &planes[k as usize];
        meta.push((k, x, y));
        let (u, v) = plane_basis(pl);
        let (fx, fy) = ((x as f32 + 0.5) * cell, (y as f32 + 0.5) * cell);
        let p = [
            u[0] * fx + v[0] * fy - pl.n[0] * pl.d,
            u[1] * fx + v[1] * fy - pl.n[1] * pl.d,
            u[2] * fx + v[2] * fy - pl.n[2] * pl.d,
        ];
        cell_out.extend_from_slice(&[
            p[0],
            p[1],
            p[2],
            cell * 0.75,
            pl.n[0],
            pl.n[1],
            pl.n[2],
            m[0] as f32,
            m[1] as f32,
            m[2] as f32,
            m[3] as f32,
        ]);
    }
    Splatted {
        rest: out,
        cells: cell_out,
        meta,
    }
}

/// Result of `planar_splats`: points that are on no plane, and one flat cell per occupied (or hole-filled)
/// cell of every plane (`meta` = plane index, cell x, cell y).
pub struct Splatted {
    pub rest: Vec<f32>,
    pub cells: Vec<f32>,
    pub meta: Vec<(u8, i32, i32)>,
}

impl Splatted {
    /// Rest and cells together, 11 floats per splat.
    pub fn all(mut self) -> Vec<f32> {
        self.rest.append(&mut self.cells);
        self.rest
    }
}

/// A flat surface as a texture: 4 corners (c00, c10, c11, c01; xyz each) and an RGBA image whose
/// transparent texels are not part of the surface.
pub struct PlaneTex {
    pub corners: [f32; 12],
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

/// How far (texels) a hole in a flat surface is filled in from its edges.
const FILL_REACH: usize = 10;

/// Guess the texels of a flat surface that no frame has seen: colour is carried in from the nearest seen
/// texels and relaxed so it blends with the colours around the hole, up to `reach` texels away. Seen texels are never touched; the
/// textures are rebuilt from the map every time, so a frame that later sees the spot replaces the guess.
pub fn fill_holes(rgba: &mut [u8], w: usize, h: usize, reach: usize) {
    let mut dist = vec![u16::MAX; w * h];
    let mut queue = std::collections::VecDeque::new();
    for i in 0..w * h {
        if rgba[i * 4 + 3] > 0 {
            dist[i] = 0;
            queue.push_back(i);
        }
    }
    let mut guessed = vec![];
    while let Some(i) = queue.pop_front() {
        let d = dist[i];
        if d as usize >= reach {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let mut nb = [usize::MAX; 4];
        if x > 0 {
            nb[0] = i - 1;
        }
        if x + 1 < w {
            nb[1] = i + 1;
        }
        if y > 0 {
            nb[2] = i - w;
        }
        if y + 1 < h {
            nb[3] = i + w;
        }
        for j in nb {
            if j != usize::MAX && dist[j] == u16::MAX {
                dist[j] = d + 1;
                for k in 0..3 {
                    rgba[j * 4 + k] = rgba[i * 4 + k];
                }
                guessed.push(j);
                queue.push_back(j);
            }
        }
    }
    // blend into the surroundings: relax the guessed texels towards the average of their neighbours (seen texels stay
    // fixed), which is a smooth interpolation of the colours around the hole instead of a copy of the nearest one
    let mut cur: Vec<[f32; 3]> = (0..w * h)
        .map(|i| {
            [
                rgba[i * 4] as f32,
                rgba[i * 4 + 1] as f32,
                rgba[i * 4 + 2] as f32,
            ]
        })
        .collect();
    for _ in 0..40 {
        let prev = cur.clone();
        for &i in &guessed {
            let (x, y) = (i % w, i / w);
            let (mut acc, mut n) = ([0f32; 3], 0f32);
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if dist[j] != u16::MAX {
                    for k in 0..3 {
                        acc[k] += prev[j][k];
                    }
                    n += 1.0;
                }
            }
            if n > 0.0 {
                for k in 0..3 {
                    cur[i][k] = acc[k] / n;
                }
            }
        }
    }
    for &i in &guessed {
        for k in 0..3 {
            rgba[i * 4 + k] = cur[i][k].round().clamp(0.0, 255.0) as u8;
        }
        rgba[i * 4 + 3] = 255;
    }
}

/// Textures for the planes: every plane's cells are written into one image.
pub fn plane_textures(sp: &Splatted, planes: &[Plane], cell: f32) -> Vec<PlaneTex> {
    let mut out = vec![];
    for (k, pl) in planes.iter().enumerate() {
        let items: Vec<(i32, i32, usize)> = sp
            .meta
            .iter()
            .enumerate()
            .filter(|(_, m)| m.0 as usize == k)
            .map(|(i, m)| (m.1, m.2, i))
            .collect();
        if items.len() < 100 {
            continue;
        }
        let (x0, x1) = (
            items.iter().map(|c| c.0).min().unwrap(),
            items.iter().map(|c| c.0).max().unwrap(),
        );
        let (y0, y1) = (
            items.iter().map(|c| c.1).min().unwrap(),
            items.iter().map(|c| c.1).max().unwrap(),
        );
        let (w, h) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
        if w > 1500 || h > 1500 {
            continue;
        }
        let mut rgba = vec![0u8; w * h * 4];
        for &(x, y, i) in &items {
            let o = ((y - y0) as usize * w + (x - x0) as usize) * 4;
            let c = &sp.cells[i * 11 + 7..i * 11 + 10];
            rgba[o] = c[0] as u8;
            rgba[o + 1] = c[1] as u8;
            rgba[o + 2] = c[2] as u8;
            rgba[o + 3] = 255;
        }
        // small holes are blended shut; what no frame has seen stays transparent (alpha 0) inside the rectangle
        fill_holes(&mut rgba, w, h, FILL_REACH);
        let (u, v) = plane_basis(pl);
        let at = |x: f32, y: f32| {
            [
                u[0] * x + v[0] * y - pl.n[0] * pl.d,
                u[1] * x + v[1] * y - pl.n[1] * pl.d,
                u[2] * x + v[2] * y - pl.n[2] * pl.d,
            ]
        };
        let (fx0, fx1) = (x0 as f32 * cell, (x1 + 1) as f32 * cell);
        let (fy0, fy1) = (y0 as f32 * cell, (y1 + 1) as f32 * cell);
        let mut corners = [0.0f32; 12];
        for (j, (x, y)) in [(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)]
            .iter()
            .enumerate()
        {
            corners[j * 3..j * 3 + 3].copy_from_slice(&at(*x, *y));
        }
        out.push(PlaneTex {
            corners,
            w,
            h,
            rgba,
        });
    }
    out
}

/// Things that stand in front of a wall / floor with a depth of their own and must not be flattened onto it (bed, sofa, chairs,
/// table, curtains). Everything else that is labelled (a TV or shelf on the wall, a painting, a door) is part of the wall's picture.
pub fn keeps_own_depth(c: u8) -> bool {
    matches!(c, 7 | 15 | 18 | 19 | 23 | 30 | 12 | 126)
}

/// Make the planes obey the room: floor / ceiling exactly level (normal = ±up), walls exactly vertical and square to each
/// other (yaw = circular mean of the walls' directions modulo 90°), the texture's `u` axis flat on that world grid.
/// Offsets are refit on the points near each plane. Tilted planes (ramps, stairs) are left as they are.
pub fn snap_planes(planes: &mut [Plane], pos: &[f32], up: [f64; 3]) {
    let ul = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    if ul < 1e-9 {
        return;
    }
    let up = [up[0] / ul, up[1] / ul, up[2] / ul];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let unit = |a: [f64; 3]| {
        let l = dot(a, a).sqrt().max(1e-12);
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let seed = if up[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let e1 = unit(cross(up, seed));
    let e2 = cross(up, e1);
    // wall yaw modulo 90°
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for p in planes.iter() {
        let n = [p.n[0] as f64, p.n[1] as f64, p.n[2] as f64];
        if dot(n, up).abs() < 0.3 {
            let t = dot(n, e2).atan2(dot(n, e1));
            let w = p.count as f64;
            sx += w * (4.0 * t).cos();
            sy += w * (4.0 * t).sin();
        }
    }
    let yaw = sy.atan2(sx) / 4.0;
    let axis_a = [
        e1[0] * yaw.cos() + e2[0] * yaw.sin(),
        e1[1] * yaw.cos() + e2[1] * yaw.sin(),
        e1[2] * yaw.cos() + e2[2] * yaw.sin(),
    ];
    let axis_b = cross(up, axis_a);
    let tol = |p: &[f32]| 0.05 + 0.025 * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    for pl in planes.iter_mut() {
        let n0 = [pl.n[0] as f64, pl.n[1] as f64, pl.n[2] as f64];
        let nu = dot(n0, up);
        let (n, u) = if nu.abs() >= 0.85 {
            let n = if nu > 0.0 {
                up
            } else {
                [-up[0], -up[1], -up[2]]
            };
            (n, axis_a)
        } else if nu.abs() < 0.3 {
            let (a, b) = (dot(n0, axis_a), dot(n0, axis_b));
            let (ax, c) = if a.abs() >= b.abs() {
                (axis_a, a)
            } else {
                (axis_b, b)
            };
            let n = if c >= 0.0 {
                ax
            } else {
                [-ax[0], -ax[1], -ax[2]]
            };
            (n, unit(cross(up, n)))
        } else {
            continue;
        };
        // refit the offset on the points that were on the old plane
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for i in 0..pos.len() / 4 {
            let q = &pos[i * 4..i * 4 + 3];
            if dist(pl, q).abs() < tol(q) {
                sum += dot(n, [q[0] as f64, q[1] as f64, q[2] as f64]);
                cnt += 1;
            }
        }
        if cnt < 20 {
            continue;
        }
        let v = cross(n, u);
        pl.n = [n[0] as f32, n[1] as f32, n[2] as f32];
        pl.d = -(sum / cnt as f64) as f32;
        pl.u = [u[0] as f32, u[1] as f32, u[2] as f32];
        pl.v = [v[0] as f32, v[1] as f32, v[2] as f32];
    }
}

/// One real camera frame kept for texturing: colour image, its (metric, scene-scaled) depth, projection and pose.
pub struct View {
    pub rgba: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub depth: Vec<f32>,
    pub dw: usize,
    pub dh: usize,
    /// Semantic class per depth pixel (may be empty).
    pub labels: Vec<u8>,
    pub intr: Intr,
    pub cam_to_world: M4,
}

/// Texel size (metres) of a texture built from real frames.
const REAL_TEXEL: f32 = 0.015;

/// Rebuild a plane texture from the real camera frames: every texel looks at the frames that see its spot on the
/// plane (not hidden by something in front, judged by the frame's depth) and takes the colour from the ones that
/// look at it most squarely and from closest, blended. The coarse texture stays as the fallback where no frame
/// sees a texel, and the remaining holes are guessed from their edges as before.
pub fn texture_from_views(tex: &mut PlaneTex, cell: f32, views: &[View], objects: bool) {
    if views.is_empty() {
        return;
    }
    let f = ((cell / REAL_TEXEL).round() as usize).clamp(1, 6);
    let f = f.min(2048 / tex.w.max(tex.h).max(1)).max(1);
    if f == 1 {
        return;
    }
    let (w, h) = (tex.w * f, tex.h * f);
    let c = &tex.corners;
    let e1 = [c[3] - c[0], c[4] - c[1], c[5] - c[2]];
    let e2 = [c[9] - c[0], c[10] - c[1], c[11] - c[2]];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if nl < 1e-9 {
        return;
    }
    let n = [n[0] / nl, n[1] / nl, n[2] / nl];
    let inv: Vec<M4> = views
        .iter()
        .map(|v| rigid_inverse(&v.cam_to_world))
        .collect();
    let mut out = vec![0u8; w * h * 4];
    let mut cand: Vec<(f32, [f32; 3])> = Vec::with_capacity(views.len());
    for y in 0..h {
        let fy = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let fx = (x as f32 + 0.5) / w as f32;
            let p = [
                c[0] + e1[0] * fx + e2[0] * fy,
                c[1] + e1[1] * fx + e2[1] * fy,
                c[2] + e1[2] * fx + e2[2] * fy,
            ];
            cand.clear();
            for (v, m) in views.iter().zip(&inv) {
                let pc = xform_point(m, p);
                let Some((u, vv, d)) = v.intr.project(pc) else {
                    continue;
                };
                if !(0.02..0.98).contains(&u) || !(0.02..0.98).contains(&vv) {
                    continue;
                }
                // is the surface at this pixel the plane (and not something standing in front of it)?
                let (dx, dy) = (
                    ((u * v.dw as f32) as usize).min(v.dw - 1),
                    ((vv * v.dh as f32) as usize).min(v.dh - 1),
                );
                let dm = v.depth[dy * v.dw + dx];
                let lab = v.labels.get(dy * v.dw + dx).copied().unwrap_or(NO_CLASS);
                if objects {
                    // an object's box face, painted by every frame that sees it unobstructed. The box only outlines the
                    // object, so the depth need not match; nothing may stand in front of the face, and a pixel showing
                    // wall / floor / ceiling is the background behind the box, not the object.
                    if dm > 0.0 && dm < d - (0.2 + 0.09 * d) {
                        continue;
                    }
                    if lab != NO_CLASS && structural_class(lab) {
                        continue;
                    }
                } else {
                    if dm <= 0.0 || (dm - d).abs() > 0.12 + 0.06 * d {
                        continue;
                    }
                    // a curtain, a bed or a shelf in front of the wall is not the wall: it keeps its own depth as loose points
                    if keeps_own_depth(lab) {
                        continue;
                    }
                }
                // how squarely the frame looks at the plane
                let cam = [
                    v.cam_to_world[12] - p[0],
                    v.cam_to_world[13] - p[1],
                    v.cam_to_world[14] - p[2],
                ];
                let cl = (cam[0] * cam[0] + cam[1] * cam[1] + cam[2] * cam[2])
                    .sqrt()
                    .max(1e-6);
                let cosv = ((cam[0] * n[0] + cam[1] * n[1] + cam[2] * n[2]) / cl).abs();
                if cosv < 0.25 {
                    continue;
                }
                // bilinear colour
                let (px, py) = (
                    (u * v.w as f32 - 0.5).clamp(0.0, v.w as f32 - 1.001),
                    (vv * v.h as f32 - 0.5).clamp(0.0, v.h as f32 - 1.001),
                );
                let (x0, y0) = (px as usize, py as usize);
                let (tx, ty) = (px - x0 as f32, py - y0 as f32);
                let mut col = [0f32; 3];
                for (k, cv) in col.iter_mut().enumerate() {
                    let g = |xx: usize, yy: usize| v.rgba[(yy * v.w + xx) * 4 + k] as f32;
                    *cv = (g(x0, y0) * (1.0 - tx) + g(x0 + 1, y0) * tx) * (1.0 - ty)
                        + (g(x0, y0 + 1) * (1.0 - tx) + g(x0 + 1, y0 + 1) * tx) * ty;
                }
                cand.push((cosv * cosv / d.max(0.3), col));
            }
            let o = (y * w + x) * 4;
            if let Some(best) = cand.iter().map(|c| c.0).max_by(|a, b| a.total_cmp(b)) {
                let (mut acc, mut ws) = ([0f32; 3], 0f32);
                for (sc, col) in cand.iter().filter(|c| c.0 >= 0.6 * best) {
                    for k in 0..3 {
                        acc[k] += col[k] * sc;
                    }
                    ws += sc;
                }
                for k in 0..3 {
                    out[o + k] = (acc[k] / ws).round() as u8;
                }
                out[o + 3] = 255;
            } else {
                // no frame sees it: the coarse texel (if it had data) is the fallback
                let (cx, cy) = (x / f, y / f);
                let co = (cy * tex.w + cx) * 4;
                out[o..o + 4].copy_from_slice(&tex.rgba[co..co + 4]);
            }
        }
    }
    tex.w = w;
    tex.h = h;
    tex.rgba = out;
}

/// Inverse of a rigid transform (rotation + translation).
fn rigid_inverse(m: &M4) -> M4 {
    let mut o = [0f32; 16];
    for r in 0..3 {
        for c in 0..3 {
            o[4 * c + r] = m[4 * r + c];
        }
    }
    for r in 0..3 {
        o[12 + r] = -(o[r] * m[12] + o[4 + r] * m[13] + o[8 + r] * m[14]);
    }
    o[15] = 1.0;
    o
}

/// Two unit axes lying in the plane.
fn plane_basis(pl: &Plane) -> ([f32; 3], [f32; 3]) {
    if pl.u != [0.0; 3] {
        return (pl.u, pl.v);
    }
    let a = if pl.n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let c = [
        pl.n[1] * a[2] - pl.n[2] * a[1],
        pl.n[2] * a[0] - pl.n[0] * a[2],
        pl.n[0] * a[1] - pl.n[1] * a[0],
    ];
    let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let u = [c[0] / l, c[1] / l, c[2] / l];
    let v = [
        pl.n[1] * u[2] - pl.n[2] * u[1],
        pl.n[2] * u[0] - pl.n[0] * u[2],
        pl.n[0] * u[1] - pl.n[1] * u[0],
    ];
    (u, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skewed_planes_snap_to_a_level_floor_and_square_vertical_walls() {
        let pos: Vec<f32> = vec![0.0; 4 * 100];
        let mk = |n: [f32; 3]| Plane {
            n,
            d: 0.0,
            count: 1000,
            u: [0.0; 3],
            v: [0.0; 3],
        };
        // walls turned by 30° about up and tilted by a few degrees, the floor tilted by 4°
        let (c, s) = (30f32.to_radians().cos(), 30f32.to_radians().sin());
        let mut planes = vec![mk([c, 0.05, s]), mk([-s, -0.04, c]), mk([0.07, 0.997, 0.0])];
        snap_planes(&mut planes, &pos, [0.0, 1.0, 0.0]);
        for p in &planes[..2] {
            assert!(p.n[1].abs() < 1e-6, "wall not vertical: {:?}", p.n);
            assert!(p.u[1].abs() < 1e-6, "u not on the grid: {:?}", p.u);
        }
        let d: f32 = (0..3).map(|k| planes[0].n[k] * planes[1].n[k]).sum();
        assert!(d.abs() < 1e-5, "walls not square: {d}");
        assert!((planes[2].n[1] - 1.0).abs() < 1e-6 && planes[2].u[1].abs() < 1e-6);
    }

    #[test]
    fn a_plane_is_painted_from_the_frame_that_sees_it_unless_something_stands_in_front() {
        use crate::math::perspective;
        let (iw, ih) = (64usize, 48usize);
        let proj = perspective(1.0, iw as f32 / ih as f32, 0.05, 100.0);
        let id: M4 = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let mk = |depth: f32| View {
            rgba: [10u8, 200, 30, 255].repeat(iw * ih),
            w: iw,
            h: ih,
            depth: vec![depth; iw * ih],
            labels: vec![],
            dw: iw,
            dh: ih,
            intr: Intr::from_proj(&proj),
            cam_to_world: id,
        };
        // a 0.5 x 0.5 m patch of the wall z = -3, in front of the camera
        let corners = [
            -0.25, -0.25, -3.0, 0.25, -0.25, -3.0, 0.25, 0.25, -3.0, -0.25, 0.25, -3.0,
        ];
        let blank = || PlaneTex {
            corners,
            w: 10,
            h: 10,
            rgba: vec![0u8; 10 * 10 * 4],
        };
        let mut seen = blank();
        texture_from_views(&mut seen, 0.05, &[mk(3.0)], false);
        assert!(seen.w > 10, "the texture got finer");
        let o = (seen.h / 2 * seen.w + seen.w / 2) * 4;
        assert_eq!(&seen.rgba[o..o + 4], &[10, 200, 30, 255]);
        let mut hidden = blank();
        texture_from_views(&mut hidden, 0.05, &[mk(1.0)], false);
        assert!(
            hidden.rgba.chunks(4).all(|p| p[3] == 0),
            "something in front: the frame must not paint the wall"
        );
    }

    #[test]
    fn holes_in_a_flat_surface_are_filled_near_seen_texels_only() {
        let (w, h) = (60usize, 5usize);
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in (0..10).chain(50..60) {
                let o = (y * w + x) * 4;
                rgba[o..o + 4].copy_from_slice(&[200, 100, 50, 255]);
            }
        }
        let seen = rgba.clone();
        fill_holes(&mut rgba, w, h, 10);
        let at = |x: usize| rgba[(2 * w + x) * 4 + 3];
        assert_eq!(at(15), 255, "a hole 5 texels from the edge is filled");
        assert_eq!(
            at(30),
            0,
            "the middle, 20 texels from any data, stays empty"
        );
        for i in 0..w * h {
            if seen[i * 4 + 3] > 0 {
                assert_eq!(&rgba[i * 4..i * 4 + 4], &seen[i * 4..i * 4 + 4]);
            }
        }
        assert!(
            rgba[(2 * w + 15) * 4] > 190,
            "a guess takes the colour around it"
        );
    }

    #[test]
    fn a_flat_wall_gets_a_normal_pointing_out_of_it() {
        // points on the plane z = 2, tilted wall: also a plane y = 0.3 x
        let mut pos = vec![];
        for i in 0..30 {
            for j in 0..30 {
                let (x, z) = (i as f32 * 0.05, j as f32 * 0.05);
                pos.extend_from_slice(&[x, 0.3 * x, z, 0.04]);
            }
        }
        let nrm = normals(&pos);
        let want = {
            let l = (0.3f32 * 0.3 + 1.0).sqrt();
            [-0.3 / l, 1.0 / l, 0.0]
        };
        let mut good = 0;
        for i in 0..pos.len() / 4 {
            let n = &nrm[i * 3..i * 3 + 3];
            let d = (n[0] * want[0] + n[1] * want[1] + n[2] * want[2]).abs();
            if d > 0.98 {
                good += 1;
            }
        }
        assert!(good > 800, "only {good} of 900 normals were right");
    }

    #[test]
    fn a_noisy_ceiling_becomes_one_flat_plane_with_few_splats() {
        let mut pos = vec![];
        let mut seed = 7u32;
        let mut r = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        // ceiling at y = 1.2 with +-1.5 cm noise, 4 m x 4 m, and a wall at z = -2
        for _ in 0..12000 {
            pos.extend_from_slice(&[
                r() * 4.0 - 2.0,
                1.2 + (r() - 0.5) * 0.03,
                r() * 4.0 - 2.0,
                0.04,
            ]);
        }
        for _ in 0..6000 {
            pos.extend_from_slice(&[
                r() * 4.0 - 2.0,
                r() * 2.4 - 1.2,
                -2.0 + (r() - 0.5) * 0.03,
                0.04,
            ]);
        }
        let n = pos.len() / 4;
        let mut nrm = vec![0.0; n * 3];
        for i in 0..n {
            if i < 12000 {
                nrm[i * 3 + 1] = 1.0
            } else {
                nrm[i * 3 + 2] = 1.0
            }
        }
        let col = vec![200u8; n * 4];
        let planes = find_planes(&pos, &nrm, 4);
        assert!(planes.len() >= 2, "found {} planes", planes.len());
        let ceil = planes
            .iter()
            .find(|p| p.n[1].abs() > 0.759)
            .expect("no ceiling plane");
        assert!(
            (ceil.d.abs() - 1.2).abs() < 0.01,
            "ceiling offset {}",
            ceil.d
        );
        let sp = planar_splats(&pos, &nrm, &col, &planes, &[], 0.08).all();
        let cnt = sp.len() / 11;
        assert!(cnt < n / 3, "{cnt} splats from {n} points");
        // every flattened ceiling splat lies exactly on the plane
        let mut worst = 0.0f32;
        for k in 0..cnt {
            let s = &sp[k * 11..k * 11 + 11];
            if s[5].abs() > 0.759 {
                worst = worst.max((s[1] - 1.2).abs());
            }
        }
        assert!(worst < 0.01, "ceiling splat off the plane by {worst}");
    }
}
