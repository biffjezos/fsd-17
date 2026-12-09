//! Rotation from video alone (the phone gives no gyro): track corners between consecutive frames with pyramidal
//! Lucas-Kanade and fit the dominant image motion as a similarity transform (shift, roll, scale) with RANSAC.
//! The shift at the image centre, with a focal length, is the camera's yaw and pitch change; the scale term absorbs
//! most of the expansion that forward motion causes. Browser-free so it can be tested against exactly known motion.

/// A grey image, row-major, values 0..255.
#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

impl Gray {
    /// From RGBA bytes (what a canvas gives), using the Rec. 601 weights.
    pub fn from_rgba(w: usize, h: usize, rgba: &[u8]) -> Gray {
        let d = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .take(w * h)
            .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
            .collect();
        Gray { w, h, d }
    }
    #[inline]
    fn px(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.d[y * self.w + x]
    }
    /// Bilinear sample at a real position (pixel centres at integers).
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (xi, yi) = (x0 as isize, y0 as isize);
        let a = self.px(xi, yi) * (1.0 - fx) + self.px(xi + 1, yi) * fx;
        let b = self.px(xi, yi + 1) * (1.0 - fx) + self.px(xi + 1, yi + 1) * fx;
        a * (1.0 - fy) + b * fy
    }
    fn half(&self) -> Gray {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let mut d = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = ((2 * x) as isize, (2 * y) as isize);
                d.push(
                    (self.px(sx, sy)
                        + self.px(sx + 1, sy)
                        + self.px(sx, sy + 1)
                        + self.px(sx + 1, sy + 1))
                        / 4.0,
                );
            }
        }
        Gray { w, h, d }
    }
}

/// Image pyramid, level 0 = full size.
pub struct Pyr(Vec<Gray>);

impl Pyr {
    pub fn new(g: Gray, levels: usize) -> Pyr {
        let mut v = vec![g];
        for _ in 1..levels {
            let next = v.last().map(Gray::half);
            match next {
                Some(n) if n.w >= 16 && n.h >= 16 => v.push(n),
                _ => break,
            }
        }
        Pyr(v)
    }
    pub fn base(&self) -> &Gray {
        &self.0[0]
    }
}

/// Shi-Tomasi corners: the best one in each cell of a grid, in the rows `y0..y1` only (far field first).
pub fn corners(g: &Gray, cols: usize, rows: usize, y0: usize, y1: usize) -> Vec<(f32, f32)> {
    let (w, h) = (g.w, g.h);
    let y1 = y1.min(h);
    if w < 16 || y1 < y0 + 16 {
        return vec![];
    }
    // min eigenvalue of the structure tensor over a 5x5 window
    let mut score = vec![0f32; w * h];
    let grad = |x: usize, y: usize| {
        let (xi, yi) = (x as isize, y as isize);
        (
            (g.px(xi + 1, yi) - g.px(xi - 1, yi)) * 0.5,
            (g.px(xi, yi + 1) - g.px(xi, yi - 1)) * 0.5,
        )
    };
    for y in y0.max(4)..y1.saturating_sub(4) {
        for x in 4..w - 4 {
            let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
            for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    let (ix, iy) = grad((x as isize + dx) as usize, (y as isize + dy) as usize);
                    a += ix * ix;
                    b += ix * iy;
                    c += iy * iy;
                }
            }
            let tr = a + c;
            let det = a * c - b * b;
            score[y * w + x] = tr / 2.0 - ((tr * tr / 4.0 - det).max(0.0)).sqrt();
        }
    }
    let mut out = vec![];
    let (cw, ch) = (w as f32 / cols as f32, (y1 - y0) as f32 / rows as f32);
    for r in 0..rows {
        for c in 0..cols {
            let (xa, xb) = (
                (c as f32 * cw) as usize,
                (((c + 1) as f32 * cw) as usize).min(w),
            );
            let (ya, yb) = (
                y0 + (r as f32 * ch) as usize,
                (y0 + ((r + 1) as f32 * ch) as usize).min(y1),
            );
            let mut best = (0f32, 0usize, 0usize);
            for y in ya..yb {
                for x in xa..xb {
                    let s = score[y * w + x];
                    if s > best.0 {
                        best = (s, x, y);
                    }
                }
            }
            if best.0 > 30.0 {
                out.push((best.1 as f32, best.2 as f32));
            }
        }
    }
    out
}

/// Pyramidal Lucas-Kanade: where each point of `prev` went in `next` (None when it could not be followed).
pub fn track(prev: &Pyr, next: &Pyr, pts: &[(f32, f32)]) -> Vec<Option<(f32, f32)>> {
    let levels = prev.0.len().min(next.0.len());
    const R: isize = 7;
    pts.iter()
        .map(|&(px, py)| {
            let mut g = (0f32, 0f32);
            for lv in (0..levels).rev() {
                let (a, b) = (&prev.0[lv], &next.0[lv]);
                let s = (1u32 << lv) as f32;
                let (cx, cy) = (px / s, py / s);
                // gradient matrix over the window, from the first image
                let (mut gxx, mut gxy, mut gyy) = (0f32, 0f32, 0f32);
                let mut win = Vec::with_capacity(((2 * R + 1) * (2 * R + 1)) as usize);
                for dy in -R..=R {
                    for dx in -R..=R {
                        let (x, y) = (cx + dx as f32, cy + dy as f32);
                        let ix = (a.at(x + 1.0, y) - a.at(x - 1.0, y)) * 0.5;
                        let iy = (a.at(x, y + 1.0) - a.at(x, y - 1.0)) * 0.5;
                        gxx += ix * ix;
                        gxy += ix * iy;
                        gyy += iy * iy;
                        win.push((x, y, ix, iy, a.at(x, y)));
                    }
                }
                let det = gxx * gyy - gxy * gxy;
                if det < 1e-3 || gxx + gyy < 1.0 {
                    if lv == 0 {
                        return None;
                    }
                    g = (g.0 * 2.0, g.1 * 2.0);
                    continue;
                }
                let mut d = (0f32, 0f32);
                for _ in 0..10 {
                    let (mut bx, mut by) = (0f32, 0f32);
                    for &(x, y, ix, iy, v) in &win {
                        let e = v - b.at(x + g.0 + d.0, y + g.1 + d.1);
                        bx += ix * e;
                        by += iy * e;
                    }
                    let step = ((gyy * bx - gxy * by) / det, (gxx * by - gxy * bx) / det);
                    d = (d.0 + step.0, d.1 + step.1);
                    if step.0.abs() + step.1.abs() < 0.01 {
                        break;
                    }
                }
                g = (g.0 + d.0, g.1 + d.1);
                if lv > 0 {
                    g = (g.0 * 2.0, g.1 * 2.0);
                }
            }
            let (nx, ny) = (px + g.0, py + g.1);
            let base = &next.0[0];
            if nx < 2.0 || ny < 2.0 || nx > base.w as f32 - 3.0 || ny > base.h as f32 - 3.0 {
                return None;
            }
            // a point that does not look the same any more was lost
            let diff: f32 = (-3isize..=3)
                .map(|k| (prev.0[0].at(px + k as f32, py) - base.at(nx + k as f32, ny)).abs())
                .sum::<f32>()
                / 7.0;
            (diff < 40.0).then_some((nx, ny))
        })
        .collect()
}

/// Image motion between two frames, in pixels of the working image, about its centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    /// Shift of the picture content at the image centre (x right, y down).
    pub dx: f32,
    pub dy: f32,
    /// Roll of the content about the centre (radians, positive = clockwise on screen).
    pub roll: f32,
    /// Size change of the content (1 = none; above 1 = moving forward).
    pub scale: f32,
    /// Points that agree with this motion, and how many were followed.
    pub inliers: usize,
    pub tracked: usize,
}

/// A point and where it went (both in centred coordinates).
pub type Pair = ((f32, f32), (f32, f32));

fn sim_from(pairs: &[Pair]) -> Option<(f32, f32, f32, f32)> {
    let n = pairs.len() as f32;
    if pairs.len() < 2 {
        return None;
    }
    let (mut mx, mut my, mut mx2, mut my2) = (0f32, 0f32, 0f32, 0f32);
    for &((x, y), (u, v)) in pairs {
        mx += x;
        my += y;
        mx2 += u;
        my2 += v;
    }
    let (mx, my, mx2, my2) = (mx / n, my / n, mx2 / n, my2 / n);
    let (mut num_a, mut num_b, mut den) = (0f32, 0f32, 0f32);
    for &((x, y), (u, v)) in pairs {
        let (dx, dy, du, dv) = (x - mx, y - my, u - mx2, v - my2);
        num_a += dx * du + dy * dv;
        num_b += dx * dv - dy * du;
        den += dx * dx + dy * dy;
    }
    if den < 1e-3 {
        return None;
    }
    let (a, b) = (num_a / den, num_b / den);
    Some((a, b, mx2 - (a * mx - b * my), my2 - (b * mx + a * my)))
}

/// Dominant similarity motion of `pairs` (points in centred coordinates) by RANSAC; threshold in pixels.
pub fn fit_similarity(pairs: &[Pair], thr: f32) -> Option<Motion> {
    if pairs.len() < 6 {
        return None;
    }
    let err = |m: &(f32, f32, f32, f32), p: &Pair| {
        let ((x, y), (u, v)) = *p;
        let (ex, ey) = (m.0 * x - m.1 * y + m.2 - u, m.1 * x + m.0 * y + m.3 - v);
        (ex * ex + ey * ey).sqrt()
    };
    let mut seed = 0x9E3779B9u32;
    let mut rnd = |n: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % n
    };
    let mut best: Option<((f32, f32, f32, f32), usize)> = None;
    for _ in 0..150 {
        let (i, j) = (rnd(pairs.len()), rnd(pairs.len()));
        if i == j {
            continue;
        }
        let Some(m) = sim_from(&[pairs[i], pairs[j]]) else {
            continue;
        };
        let sc = (m.0 * m.0 + m.1 * m.1).sqrt();
        if !(0.8..1.25).contains(&sc) {
            continue;
        }
        let n = pairs.iter().filter(|p| err(&m, p) < thr).count();
        if best.is_none_or(|b| n > b.1) {
            best = Some((m, n));
        }
    }
    let (mut m, _) = best?;
    // refit on the inliers, twice
    for _ in 0..2 {
        let inl: Vec<_> = pairs.iter().copied().filter(|p| err(&m, p) < thr).collect();
        m = sim_from(&inl)?;
    }
    let inliers = pairs.iter().filter(|p| err(&m, p) < thr).count();
    Some(Motion {
        dx: m.2,
        dy: m.3,
        roll: m.1.atan2(m.0),
        scale: (m.0 * m.0 + m.1 * m.1).sqrt(),
        inliers,
        tracked: pairs.len(),
    })
}

/// Feeds frames one by one and returns the motion since the previous one.
pub struct Estimator {
    prev: Option<Pyr>,
}

impl Default for Estimator {
    fn default() -> Self {
        Self::new()
    }
}

impl Estimator {
    pub fn new() -> Estimator {
        Estimator { prev: None }
    }
    /// `far_fraction`: only the top part of the picture is used (the far field moves with rotation, the near
    /// ground mostly with translation).
    pub fn push(&mut self, g: Gray, far_fraction: f32) -> Option<Motion> {
        let pyr = Pyr::new(g, 3);
        let out = self.prev.as_ref().and_then(|prev| {
            let b = prev.base();
            let y1 = (b.h as f32 * far_fraction) as usize;
            let pts = corners(b, 16, 8, 0, y1);
            let moved = track(prev, &pyr, &pts);
            let (cx, cy) = (b.w as f32 / 2.0, b.h as f32 / 2.0);
            let pairs: Vec<_> = pts
                .iter()
                .zip(moved)
                .filter_map(|(p, q)| q.map(|q| ((p.0 - cx, p.1 - cy), (q.0 - cx, q.1 - cy))))
                .collect();
            fit_similarity(&pairs, 1.0)
        });
        self.prev = Some(pyr);
        out
    }
}

/// Camera yaw change in degrees (positive = turned right) for a content shift `dx` at the image centre,
/// given the horizontal field of view the image spans.
pub fn yaw_deg(dx: f32, width: usize, hfov_deg: f32) -> f32 {
    let f = (width as f32 / 2.0) / (hfov_deg.to_radians() / 2.0).tan();
    -(dx / f).atan().to_degrees()
}

/// Camera pitch change in degrees (positive = turned up) for a content shift `dy` (down is positive).
pub fn pitch_deg(dy: f32, width: usize, hfov_deg: f32) -> f32 {
    let f = (width as f32 / 2.0) / (hfov_deg.to_radians() / 2.0).tan();
    (dy / f).atan().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A texture that can be evaluated at any real position, so a shifted/rotated copy has exactly known motion.
    fn texture(x: f32, y: f32) -> f32 {
        let mut v = 128.0;
        let mut s = 12345u32;
        for k in 0..40 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let wl = 5.0 + (k % 8) as f32 * 4.0; // wavelengths 5..33 px
            let ang = (s >> 8) as f32 / 16_777_216.0 * std::f32::consts::TAU;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let ph = (s >> 8) as f32 / 16_777_216.0 * std::f32::consts::TAU;
            v += 14.0 * ((x * ang.cos() + y * ang.sin()) * std::f32::consts::TAU / wl + ph).sin();
        }
        v.clamp(0.0, 255.0)
    }

    fn render(w: usize, h: usize, map: impl Fn(f32, f32) -> (f32, f32)) -> Gray {
        let mut d = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (u, v) = map(x as f32, y as f32);
                d.push(texture(u, v));
            }
        }
        Gray { w, h, d }
    }

    fn run(map: impl Fn(f32, f32) -> (f32, f32)) -> Motion {
        let (w, h) = (320, 180);
        let a = render(w, h, |x, y| (x, y));
        let b = render(w, h, map);
        let mut e = Estimator::new();
        assert!(e.push(a, 0.8).is_none());
        e.push(b, 0.8).expect("a motion")
    }

    #[test]
    fn recovers_a_known_shift() {
        // the content moves by (+3.4, -1.7) px: frame B shows what frame A showed at (x - 3.4, y + 1.7)
        let m = run(|x, y| (x - 3.4, y + 1.7));
        assert!((m.dx - 3.4).abs() < 0.15, "{m:?}");
        assert!((m.dy + 1.7).abs() < 0.15, "{m:?}");
        assert!(
            (m.scale - 1.0).abs() < 0.01 && m.roll.abs() < 0.005,
            "{m:?}"
        );
        assert!(m.inliers * 10 >= m.tracked * 9, "{m:?}");
    }

    #[test]
    fn recovers_a_known_roll_and_expansion() {
        // content rotated by 1.5 degrees clockwise about the centre and enlarged by 2 %
        let (cx, cy) = (160.0f32, 90.0f32);
        let ang = 1.5f32.to_radians();
        let s = 1.02f32;
        let m = run(move |x, y| {
            // inverse of: p' = s R (p - c) + c
            let (dx, dy) = (x - cx, y - cy);
            let (c, si) = (ang.cos(), ang.sin());
            ((c * dx + si * dy) / s + cx, (-si * dx + c * dy) / s + cy)
        });
        assert!((m.roll - ang).abs() < 0.2f32.to_radians(), "{m:?}");
        assert!((m.scale - s).abs() < 0.006, "{m:?}");
        assert!(m.dx.abs() < 0.3 && m.dy.abs() < 0.3, "{m:?}");
    }

    #[test]
    fn a_shift_is_a_yaw_in_the_right_direction() {
        // content moves left (negative dx) when the camera turns right (positive yaw)
        let y = yaw_deg(-10.0, 320, 70.0);
        assert!(y > 0.0);
        // 70 degree field of view across 320 px: centre pixel is about 0.2 deg
        assert!(
            (y - 10.0 / (160.0 / 35f32.to_radians().tan()) * 57.2958).abs() < 0.05,
            "{y}"
        );
        assert!(pitch_deg(10.0, 320, 70.0) > 0.0);
    }

    #[test]
    fn plain_images_give_no_motion_instead_of_a_wrong_one() {
        let flat = Gray {
            w: 320,
            h: 180,
            d: vec![100.0; 320 * 180],
        };
        let mut e = Estimator::new();
        e.push(flat.clone(), 0.8);
        assert!(e.push(flat, 0.8).is_none());
    }
}
