//! ORB-style features: FAST corners, intensity-centroid orientation, rotated BRIEF descriptors
//! (256 bits), and brute-force Hamming matching with ratio test + cross-check.

pub struct Features {
    pub xy: Vec<[f32; 2]>,
    pub desc: Vec<[u64; 4]>,
}

const CIRCLE: [(i32, i32); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];
const BORDER: usize = 20;
const PATCH: i32 = 15;
const FAST_T: i32 = 4;

/// 256 test pairs inside a 31x31 patch, fixed pseudo-random Gaussian-ish layout.
fn pattern() -> &'static [[i8; 4]; 256] {
    use std::sync::OnceLock;
    static P: OnceLock<[[i8; 4]; 256]> = OnceLock::new();
    P.get_or_init(|| {
        let mut s = 0x2545F491u32;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32) / (u32::MAX as f32)
        };
        let mut g = move || (rnd() + rnd() + rnd() + rnd() - 2.0) * 7.5; // ~N(0, 4.3) -> inside the patch
        let mut out = [[0i8; 4]; 256];
        for o in out.iter_mut() {
            for v in o.iter_mut() {
                *v = g().round().clamp(-(PATCH as f32), PATCH as f32) as i8;
            }
        }
        out
    })
}

fn box_blur(g: &[u8], w: usize, h: usize) -> Vec<u8> {
    // 5x5 box blur through an integral image
    let mut ii = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0u32;
        for x in 0..w {
            row += g[y * w + x] as u32;
            ii[(y + 1) * (w + 1) + x + 1] = ii[y * (w + 1) + x + 1] + row;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, x1, y0, y1) = (
                x.saturating_sub(2),
                (x + 3).min(w),
                y.saturating_sub(2),
                (y + 3).min(h),
            );
            let s = ii[y1 * (w + 1) + x1] + ii[y0 * (w + 1) + x0]
                - ii[y0 * (w + 1) + x1]
                - ii[y1 * (w + 1) + x0];
            out[y * w + x] = (s / ((x1 - x0) * (y1 - y0)) as u32) as u8;
        }
    }
    out
}

/// FAST-9 score (0 = not a corner).
fn fast_score(g: &[u8], w: usize, x: usize, y: usize, t: i32) -> i32 {
    let c = g[y * w + x] as i32;
    let at = |k: usize| {
        let (dx, dy) = CIRCLE[k];
        g[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as i32
    };
    // quick reject on the four compass points
    let (mut br, mut da) = (0, 0);
    for k in [0usize, 4, 8, 12] {
        let v = at(k);
        if v > c + t {
            br += 1;
        } else if v < c - t {
            da += 1;
        }
    }
    if br < 3 && da < 3 {
        return 0;
    }
    let mut d = [0i32; 16];
    for (k, dk) in d.iter_mut().enumerate() {
        *dk = at(k) - c;
    }
    for sign in [1i32, -1] {
        let mut run = 0;
        for k in 0..32 {
            if sign * d[k % 16] > t {
                run += 1;
                if run >= 9 {
                    return d.iter().map(|v| v.abs()).sum::<i32>().max(1);
                }
            } else {
                run = 0;
            }
        }
    }
    0
}

/// Pyramid as in ORB-SLAM (Mur-Artal et al. 2015): 8 levels, scale factor 1.2. Walking towards a wall changes the scale of
/// everything by 1.2-1.5x between keyframes; a corner is only matched when it is also described at a similar scale.
const LEVELS: usize = 8;
const SCALE: f32 = 1.2;

/// Bilinear resize (pixel centres aligned).
fn resize(g: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh];
    for y in 0..nh {
        let sy = ((y as f32 + 0.5) * h as f32 / nh as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, fy) = (sy as usize, sy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..nw {
            let sx = ((x as f32 + 0.5) * w as f32 / nw as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, fx) = (sx as usize, sx.fract());
            let x1 = (x0 + 1).min(w - 1);
            let p = |xx: usize, yy: usize| g[yy * w + xx] as f32;
            let v = (p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx) * (1.0 - fy)
                + (p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx) * fy;
            out[y * nw + x] = (v + 0.5) as u8;
        }
    }
    out
}

/// Features from an 8-level image pyramid (scale 1.2). The budget `max` is split over the levels as a geometric series
/// (finest level most), keypoints are returned in the coordinates of the original image.
pub fn extract(gray: &[u8], w: usize, h: usize, max: usize) -> Features {
    let f = 1.0 / SCALE;
    let norm = (1.0 - f.powi(LEVELS as i32)) / (1.0 - f);
    let mut out = Features {
        xy: vec![],
        desc: vec![],
    };
    let mut cur = gray.to_vec();
    let (mut cw, mut ch) = (w, h);
    for lvl in 0..LEVELS {
        let sc = SCALE.powi(lvl as i32);
        if lvl > 0 {
            let (nw, nh) = (
                (w as f32 / sc).round() as usize,
                (h as f32 / sc).round() as usize,
            );
            if nw < 2 * BORDER + 4 || nh < 2 * BORDER + 4 {
                break;
            }
            cur = resize(&cur, cw, ch, nw, nh);
            (cw, ch) = (nw, nh);
        }
        let budget = ((max as f32 * f.powi(lvl as i32) / norm).round() as usize).max(1);
        let l = extract_level(&cur, cw, ch, budget);
        for (p, d) in l.xy.iter().zip(&l.desc) {
            // level pixel centre -> original image coordinates
            out.xy.push([
                (p[0] + 0.5) * w as f32 / cw as f32 - 0.5,
                (p[1] + 0.5) * h as f32 / ch as f32 - 0.5,
            ]);
            out.desc.push(*d);
        }
    }
    out
}

fn extract_level(gray: &[u8], w: usize, h: usize, max: usize) -> Features {
    let mut f = Features {
        xy: vec![],
        desc: vec![],
    };
    if w < 2 * BORDER + 4 || h < 2 * BORDER + 4 {
        return f;
    }
    let sm = box_blur(gray, w, h);
    // best corner per 14 px cell
    let cell = 14usize;
    let (cw, ch) = (w.div_ceil(cell), h.div_ceil(cell));
    let mut best = vec![(0i32, 0usize, 0usize); cw * ch];
    for y in BORDER..h - BORDER {
        for x in BORDER..w - BORDER {
            let s = fast_score(&sm, w, x, y, FAST_T);
            if s > 0 {
                let b = &mut best[(y / cell) * cw + x / cell];
                if s > b.0 {
                    *b = (s, x, y);
                }
            }
        }
    }
    let mut pts: Vec<(i32, usize, usize)> = best.into_iter().filter(|b| b.0 > 0).collect();
    pts.sort_by_key(|b| std::cmp::Reverse(b.0));
    pts.truncate(max);
    let pat = pattern();
    for (_, x, y) in pts {
        // orientation: intensity centroid in a circular patch
        let (mut m10, mut m01) = (0f32, 0f32);
        for dy in -PATCH..=PATCH {
            for dx in -PATCH..=PATCH {
                if dx * dx + dy * dy > PATCH * PATCH {
                    continue;
                }
                let v = sm[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as f32;
                m10 += dx as f32 * v;
                m01 += dy as f32 * v;
            }
        }
        let a = m01.atan2(m10);
        let (ca, sa) = (a.cos(), a.sin());
        let mut d = [0u64; 4];
        for (k, p) in pat.iter().enumerate() {
            let rot = |px: i8, py: i8| {
                let (px, py) = (px as f32, py as f32);
                let rx = (ca * px - sa * py).round() as i32;
                let ry = (sa * px + ca * py).round() as i32;
                sm[(y as i32 + ry.clamp(-PATCH, PATCH)) as usize * w
                    + (x as i32 + rx.clamp(-PATCH, PATCH)) as usize]
            };
            if rot(p[0], p[1]) < rot(p[2], p[3]) {
                d[k / 64] |= 1 << (k % 64);
            }
        }
        f.xy.push([x as f32, y as f32]);
        f.desc.push(d);
    }
    f
}

#[inline]
pub fn hamming(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    (a[0] ^ b[0]).count_ones()
        + (a[1] ^ b[1]).count_ones()
        + (a[2] ^ b[2]).count_ones()
        + (a[3] ^ b[3]).count_ones()
}

/// Mutual best matches that also pass the ratio test. Returns (index in a, index in b).
pub fn match_features(a: &[[u64; 4]], b: &[[u64; 4]], ratio: f32) -> Vec<(u32, u32)> {
    let best2 = |q: &[u64; 4], set: &[[u64; 4]]| {
        let (mut d1, mut d2, mut i1) = (u32::MAX, u32::MAX, 0usize);
        for (i, s) in set.iter().enumerate() {
            let d = hamming(q, s);
            if d < d1 {
                d2 = d1;
                d1 = d;
                i1 = i;
            } else if d < d2 {
                d2 = d;
            }
        }
        (d1, d2, i1)
    };
    let mut out = vec![];
    for (i, q) in a.iter().enumerate() {
        let (d1, d2, j) = best2(q, b);
        if d1 > 80 || (d1 as f32) > ratio * d2 as f32 {
            continue;
        }
        let (_, _, back) = best2(&b[j], a);
        if back == i {
            out.push((i as u32, j as u32));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random overlapping rectangles on a big canvas, cropped at an offset: plenty of real corners.
    fn scene(w: usize, h: usize, ox: i32, oy: i32) -> Vec<u8> {
        let (cwid, chei) = (400usize, 340usize);
        let mut canvas = vec![128u8; cwid * chei];
        let mut s = 12345u32;
        let mut r = move |m: u32| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) % m
        };
        for _ in 0..260 {
            let (x0, y0, rw, rh, v) = (
                r(380) as usize,
                r(320) as usize,
                6 + r(30) as usize,
                6 + r(30) as usize,
                r(256) as u8,
            );
            for y in y0..(y0 + rh).min(chei) {
                for x in x0..(x0 + rw).min(cwid) {
                    canvas[y * cwid + x] = v;
                }
            }
        }
        let mut g = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                g[y * w + x] =
                    canvas[((y as i32 + oy + 20) as usize) * cwid + (x as i32 + ox + 20) as usize];
            }
        }
        g
    }

    #[test]
    fn matches_survive_a_shift() {
        let (w, h) = (200, 160);
        let a = extract(&scene(w, h, 0, 0), w, h, 400);
        let b = extract(&scene(w, h, 7, -4), w, h, 400); // content moves by (-7, +4)
        assert!(
            a.xy.len() > 20 && b.xy.len() > 20,
            "{} {}",
            a.xy.len(),
            b.xy.len()
        );
        let m = match_features(&a.desc, &b.desc, 0.85);
        let good = m
            .iter()
            .filter(|&&(i, j)| {
                let (p, q) = (a.xy[i as usize], b.xy[j as usize]);
                (q[0] - p[0] + 7.0).abs() < 1.5 && (q[1] - p[1] - 4.0).abs() < 1.5
            })
            .count();
        assert!(
            m.len() >= 20 && good as f32 > 0.8 * m.len() as f32,
            "{} matches, {} right",
            m.len(),
            good
        );
    }

    /// The same scene seen from 1.6x further away (a few steps back): what the pyramid is for.
    #[test]
    fn matches_survive_a_scale_change() {
        let (w, h) = (300, 240);
        let a_img = scene(w, h, 0, 0);
        let (bw, bh) = (188usize, 150usize); // 1/1.6
        let b_img = resize(&a_img, w, h, bw, bh);
        let a = extract(&a_img, w, h, 800);
        let b = extract(&b_img, bw, bh, 800);
        let m = match_features(&a.desc, &b.desc, 0.85);
        let k = w as f32 / bw as f32;
        let good = m
            .iter()
            .filter(|&&(i, j)| {
                let (p, q) = (a.xy[i as usize], b.xy[j as usize]);
                ((q[0] + 0.5) * k - 0.5 - p[0]).abs() < 3.0
                    && ((q[1] + 0.5) * k - 0.5 - p[1]).abs() < 3.0
            })
            .count();
        assert!(
            good >= 25 && good as f32 > 0.7 * m.len() as f32,
            "{} matches, {} right",
            m.len(),
            good
        );
    }
}
