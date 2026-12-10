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
    /// From 8 bit luma bytes.
    pub fn from_luma(w: usize, h: usize, luma: &[u8]) -> Gray {
        Gray {
            w,
            h,
            d: luma.iter().take(w * h).map(|v| *v as f32).collect(),
        }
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
        // inside the picture (the usual case): no clamping, the same arithmetic as below
        if xi >= 0 && yi >= 0 && (xi as usize) + 1 < self.w && (yi as usize) + 1 < self.h {
            let i = yi as usize * self.w + xi as usize;
            let d = &self.d;
            let a = d[i] * (1.0 - fx) + d[i + 1] * fx;
            let b = d[i + self.w] * (1.0 - fx) + d[i + self.w + 1] * fx;
            return a * (1.0 - fy) + b * fy;
        }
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
    // min eigenvalue of the structure tensor over a 5x5 window: gradient products once, then the window sums as running sums
    let mut score = vec![0f32; w * h];
    let (ys, ye) = (y0.max(4), y1.saturating_sub(4));
    if ye > ys && w > 8 {
        let (r0, r1) = (ys - 2, (ye + 2).min(h));
        let rows = r1 - r0;
        let mut prod = vec![[0f32; 3]; rows * w];
        for r in 0..rows {
            let y = (r0 + r) as isize;
            for x in 0..w {
                let xi = x as isize;
                let ix = (g.px(xi + 1, y) - g.px(xi - 1, y)) * 0.5;
                let iy = (g.px(xi, y + 1) - g.px(xi, y - 1)) * 0.5;
                prod[r * w + x] = [ix * ix, ix * iy, iy * iy];
            }
        }
        // horizontal sums over x-2..=x+2 for x in 2..w-2
        let mut hsum = vec![[0f32; 3]; rows * w];
        for r in 0..rows {
            for x in 2..w - 2 {
                let mut a = [0f32; 3];
                for dx in 0..5 {
                    let p = &prod[r * w + x + dx - 2];
                    a[0] += p[0];
                    a[1] += p[1];
                    a[2] += p[2];
                }
                hsum[r * w + x] = a;
            }
        }
        for y in ys..ye {
            let r = y - r0;
            for x in 4..w - 4 {
                let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
                for dy in 0..5 {
                    let p = &hsum[(r + dy - 2) * w + x];
                    a += p[0];
                    b += p[1];
                    c += p[2];
                }
                let tr = a + c;
                let det = a * c - b * b;
                score[y * w + x] = tr / 2.0 - ((tr * tr / 4.0 - det).max(0.0)).sqrt();
            }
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
    track_from(prev, next, pts, &[])
}

/// `track` where the search of point `i` starts at the displacement `init[i]` (pixels of the full picture): a motion prediction.
/// An empty or too short `init` means no prediction for the missing points.
pub fn track_from(
    prev: &Pyr,
    next: &Pyr,
    pts: &[(f32, f32)],
    init: &[(f32, f32)],
) -> Vec<Option<(f32, f32)>> {
    track_window(prev, next, pts, init, 7)
}

/// `track_from` with the half size of the comparison window as a parameter (7 = a 15 x 15 window).
pub fn track_window(
    prev: &Pyr,
    next: &Pyr,
    pts: &[(f32, f32)],
    init: &[(f32, f32)],
    r: isize,
) -> Vec<Option<(f32, f32)>> {
    let levels = prev.0.len().min(next.0.len());
    let r_win = r;
    let top = (1u32 << (levels - 1)) as f32;
    pts.iter()
        .enumerate()
        .map(|(pi, &(px, py))| {
            let i0 = init.get(pi).copied().unwrap_or((0.0, 0.0));
            let mut g = (i0.0 / top, i0.1 / top);
            for lv in (0..levels).rev() {
                let (a, b) = (&prev.0[lv], &next.0[lv]);
                let s = (1u32 << lv) as f32;
                let (cx, cy) = (px / s, py / s);
                // gradient matrix over the window, from the first image
                let (mut gxx, mut gxy, mut gyy) = (0f32, 0f32, 0f32);
                let mut win = Vec::with_capacity(((2 * r_win + 1) * (2 * r_win + 1)) as usize);
                for dy in -r_win..=r_win {
                    for dx in -r_win..=r_win {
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
    /// Camera rotation with forward motion separated out (see `fit_ego`); `None` when too few points.
    pub ego: Option<Ego>,
}

/// Camera rotation between two frames, from the whole flow field (rotation + expansion about the heading point).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ego {
    /// Radians in this step: yaw positive = turned right, pitch positive = turned up, roll positive = content clockwise.
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    /// Where the camera is heading, as angles from the optical axis in degrees (right, up positive);
    /// `None` = no forward motion found, pure rotation.
    pub heading: Option<(f32, f32)>,
    /// Typical misfit of the points to the chosen model, pixels.
    pub misfit: f32,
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

type Sim = (f32, f32, f32, f32);

fn sim_err(m: &Sim, p: &Pair) -> f32 {
    let ((x, y), (u, v)) = *p;
    let (ex, ey) = (m.0 * x - m.1 * y + m.2 - u, m.1 * x + m.0 * y + m.3 - v);
    (ex * ex + ey * ey).sqrt()
}

/// Dominant similarity model of `pairs` by RANSAC, refitted on its inliers; threshold in pixels.
fn loose_model(pairs: &[Pair], thr: f32) -> Option<Sim> {
    if pairs.len() < 6 {
        return None;
    }
    let mut seed = 0x9E3779B9u32;
    let mut rnd = |n: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % n
    };
    let mut best: Option<(Sim, usize)> = None;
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
        let n = pairs.iter().filter(|p| sim_err(&m, p) < thr).count();
        if best.is_none_or(|b| n > b.1) {
            best = Some((m, n));
        }
    }
    let (mut m, _) = best?;
    // refit on the inliers, twice
    for _ in 0..2 {
        let inl: Vec<_> = pairs
            .iter()
            .copied()
            .filter(|p| sim_err(&m, p) < thr)
            .collect();
        m = sim_from(&inl)?;
    }
    Some(m)
}

/// Dominant similarity motion of `pairs` (points in centred coordinates) by RANSAC; threshold in pixels.
pub fn fit_similarity(pairs: &[Pair], thr: f32) -> Option<Motion> {
    let m = loose_model(pairs, thr)?;
    let inliers = pairs.iter().filter(|p| sim_err(&m, p) < thr).count();
    Some(Motion {
        dx: m.2,
        dy: m.3,
        roll: m.1.atan2(m.0),
        scale: (m.0 * m.0 + m.1 * m.1).sqrt(),
        inliers,
        tracked: pairs.len(),
        ego: None,
    })
}

/// Rotation basis flows (content motion in pixels per radian of camera yaw right, pitch up, roll) at the centred
/// point (x, y) for focal length f (pixels). Small-angle, but exact in x and y: rotation flow grows toward the edges.
fn basis(x: f32, y: f32, f: f32) -> [[f32; 2]; 3] {
    [
        [-(f + x * x / f), -(x * y / f)],
        [x * y / f, f + y * y / f],
        [-y, x],
    ]
}

/// Solves the 3x3 system `a w = b`.
fn solve3(a: [[f32; 3]; 3], b: [f32; 3]) -> Option<[f32; 3]> {
    let det = |m: [[f32; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    if d.abs() < 1e-9 {
        return None;
    }
    let mut out = [0f32; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut m = a;
        for r in 0..3 {
            m[r][k] = b[r];
        }
        *o = det(m) / d;
    }
    Some(out)
}

/// For one heading point `p` (None = no forward motion): least squares rotation of the flow `pairs`.
/// With a heading, the flow left over after the rotation must point away from `p` (that is forward motion at any
/// depth), so only the part perpendicular to that direction is fitted. Returns (rotation, misfit in px, kept points).
fn rotation_for(
    pairs: &[Pair],
    f: f32,
    p: Option<(f32, f32)>,
    keep: Option<f32>,
    w: Option<[f32; 3]>,
) -> Option<([f32; 3], f32, usize)> {
    let mut ata = [[0f32; 3]; 3];
    let mut atb = [0f32; 3];
    let mut n = 0usize;
    // one constraint (heading) or two (no heading) per point
    let rows = |q: &Pair| -> Vec<([f32; 3], f32)> {
        let ((x, y), (u, v)) = *q;
        let (fx, fy) = (u - x, v - y);
        let b = basis(x, y, f);
        match p {
            Some((px, py)) => {
                let (ex, ey) = (x - px, y - py);
                let l = (ex * ex + ey * ey).sqrt();
                if l < 15.0 {
                    return vec![];
                }
                let (nx, ny) = (-ey / l, ex / l);
                vec![(
                    [
                        nx * b[0][0] + ny * b[0][1],
                        nx * b[1][0] + ny * b[1][1],
                        nx * b[2][0] + ny * b[2][1],
                    ],
                    nx * fx + ny * fy,
                )]
            }
            None => vec![
                ([b[0][0], b[1][0], b[2][0]], fx),
                ([b[0][1], b[1][1], b[2][1]], fy),
            ],
        }
    };
    let resid = |q: &Pair, w: [f32; 3]| -> f32 {
        rows(q)
            .iter()
            .map(|(a, t)| (a[0] * w[0] + a[1] * w[1] + a[2] * w[2] - t).powi(2))
            .sum::<f32>()
            .sqrt()
    };
    for q in pairs {
        if let (Some(k), Some(w)) = (keep, w) {
            if resid(q, w) > k {
                continue;
            }
        }
        for (a, t) in rows(q) {
            for i in 0..3 {
                for j in 0..3 {
                    ata[i][j] += a[i] * a[j];
                }
                atb[i] += a[i] * t;
            }
            n += 1;
        }
    }
    if n < 12 {
        return None;
    }
    // tiny ridge: a few degrees of freedom are weakly constrained on a narrow set of points
    for (i, r) in ata.iter_mut().enumerate() {
        r[i] += 1e-3 * n as f32;
    }
    let w = solve3(ata, atb)?;
    // misfit over the points that were used, and the contraction penalty (flow must point away from p)
    let mut sum = 0f32;
    let mut cnt = 0usize;
    let mut contract = 0f32;
    for q in pairs {
        let r = rows(q);
        if r.is_empty() {
            continue;
        }
        let e = resid(q, w);
        if let Some(k) = keep {
            if e > k {
                continue;
            }
        }
        sum += e * e;
        cnt += 1;
        if let Some((px, py)) = p {
            let ((x, y), (u, v)) = *q;
            let b = basis(x, y, f);
            let (rx, ry) = (
                u - x - (w[0] * b[0][0] + w[1] * b[1][0] + w[2] * b[2][0]),
                v - y - (w[0] * b[0][1] + w[1] * b[1][1] + w[2] * b[2][1]),
            );
            let (ex, ey) = (x - px, y - py);
            let rad = (rx * ex + ry * ey) / (ex * ex + ey * ey).sqrt().max(1.0);
            contract += rad.min(0.0).powi(2);
        }
    }
    if cnt < 12 {
        return None;
    }
    let misfit = (sum / cnt as f32).sqrt() + (contract / cnt as f32).sqrt();
    Some((w, misfit, cnt))
}

/// Pixels of misfit that a heading 90 degrees off the optical axis must beat (see `fit_ego`).
const AXIS_PRIOR: f32 = 0.05;

/// Camera rotation from the flow of `pairs` (centred coordinates, working pixels) for focal length `f` (pixels).
/// A plain shift/roll/scale fit reads forward motion off the image centre as a pan (measured: a camera pointing 25
/// degrees off the walking direction read as a 57 degree turn over 10 s). Here the flow is explained as camera
/// rotation plus expansion about a heading point, and the heading point is searched.
pub fn fit_ego(pairs: &[Pair], f: f32, may_move_forward: bool) -> Option<Ego> {
    if pairs.len() < 20 {
        return None;
    }
    let rot_only = rotation_for(pairs, f, None, None, None)?;
    if !may_move_forward {
        let w = rot_only.0;
        return Some(Ego {
            yaw: w[0],
            pitch: w[1],
            roll: w[2],
            heading: None,
            misfit: rot_only.1,
        });
    }
    // coarse search over the heading direction, then refine
    let at = |az: f32, el: f32| (f * az.to_radians().tan(), -f * el.to_radians().tan());
    let mut best: Option<(f32, f32, f32, [f32; 3])> = None; // misfit, az, el, rotation
    let try_p = |az: f32, el: f32, best: &mut Option<(f32, f32, f32, [f32; 3])>| {
        if let Some((w, m, _)) = rotation_for(pairs, f, Some(at(az, el)), None, None) {
            // tie-break towards the optical axis: where the picture has no depth variation (one flat wall) every heading
            // on a ridge fits equally well, and the nearest to the axis is the one that can never be worse than a plain shift fit
            let m = m + AXIS_PRIOR * (az * az + el * el).sqrt() / 90.0;
            if best.is_none_or(|b| m < b.0) {
                *best = Some((m, az, el, w));
            }
        }
    };
    let mut az = -80.0;
    while az <= 80.0 {
        let mut el = -80.0;
        while el <= 80.0 {
            try_p(az, el, &mut best);
            el += 10.0;
        }
        az += 10.0;
    }
    let (_, a0, e0, _) = best?;
    let mut step = 5.0;
    let (mut ca, mut ce) = (a0, e0);
    for _ in 0..3 {
        for da in [-1.0, 0.0, 1.0] {
            for de in [-1.0, 0.0, 1.0] {
                try_p(ca + da * step, ce + de * step, &mut best);
            }
        }
        let b = best?;
        ca = b.1;
        ce = b.2;
        step /= 2.0;
    }
    let (m_head, ha, he, w_head) = best?;
    // trim gross outliers (moving objects, tracker slips) at 2.5 robust sigma and refit at the chosen heading
    let trim = (2.5 * m_head.max(0.4)).max(1.0);
    let (w, m, heading) = match rotation_for(pairs, f, Some(at(ha, he)), Some(trim), Some(w_head)) {
        Some((w2, m2, _)) => (w2, m2, Some((ha, he))),
        None => (w_head, m_head, Some((ha, he))),
    };
    // forward motion only if the heading model explains the flow clearly better than rotation alone
    if m < 0.8 * rot_only.1 {
        Some(Ego {
            yaw: w[0],
            pitch: w[1],
            roll: w[2],
            heading,
            misfit: m,
        })
    } else {
        let w = rot_only.0;
        Some(Ego {
            yaw: w[0],
            pitch: w[1],
            roll: w[2],
            heading: None,
            misfit: rot_only.1,
        })
    }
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
    pub fn push(&mut self, g: Gray, far_fraction: f32, hfov_deg: f32) -> Option<Motion> {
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
            let mut m = fit_similarity(&pairs, 1.0)?;
            let f = (b.w as f32 / 2.0) / (hfov_deg.to_radians() / 2.0).tan();
            // gross tracker failures out first (loose, 6 px around the best similarity), then the rotation fit
            let near: Vec<Pair> = match loose_model(&pairs, 6.0) {
                Some(mdl) => pairs
                    .iter()
                    .copied()
                    .filter(|q| sim_err(&mdl, q) < 6.0)
                    .collect(),
                None => pairs.clone(),
            };
            // a heading is only searched when the picture really grows (0.3 % per step); otherwise it would be free to absorb a pan
            m.ego = fit_ego(&near, f, (m.scale - 1.0).abs() > 0.003);
            Some(m)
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
        assert!(e.push(a, 0.8, 70.0).is_none());
        e.push(b, 0.8, 70.0).expect("a motion")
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
        e.push(flat.clone(), 0.8, 70.0);
        assert!(e.push(flat, 0.8, 70.0).is_none());
    }

    /// Flow of a camera that turns by (yaw, pitch, roll) radians and moves forward: rotation flow plus expansion
    /// about the heading point `p`, each point with its own inverse depth.
    fn ego_flow(f: f32, w: [f32; 3], p: Option<(f32, f32)>, n: usize) -> Vec<Pair> {
        let mut seed = 12345u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        (0..n)
            .map(|_| {
                let (x, y) = ((r() - 0.5) * 300.0, (r() - 0.5) * 400.0);
                let b = basis(x, y, f);
                let (mut u, mut v) = (
                    w[0] * b[0][0] + w[1] * b[1][0] + w[2] * b[2][0],
                    w[0] * b[0][1] + w[1] * b[1][1] + w[2] * b[2][1],
                );
                if let Some((px, py)) = p {
                    let q = 0.004 + 0.03 * r(); // 1 / depth, near points expand more
                    u += q * (x - px);
                    v += q * (y - py);
                }
                (
                    (x, y),
                    (x + u + (r() - 0.5) * 0.4, y + v + (r() - 0.5) * 0.4),
                )
            })
            .collect()
    }

    #[test]
    fn rotation_is_separated_from_forward_motion_off_the_centre() {
        let f = 230.0;
        let w = [
            0.6f32.to_radians(),
            -0.2f32.to_radians(),
            0.1f32.to_radians(),
        ];
        // heading 25 degrees to the right: the expansion centre is 107 px right of the image centre
        let p = (f * 25f32.to_radians().tan(), 0.0);
        let pairs = ego_flow(f, w, Some(p), 200);
        let e = fit_ego(&pairs, f, true).expect("ego");
        assert!(
            (e.yaw - w[0]).abs().to_degrees() < 0.05,
            "yaw {} vs {}",
            e.yaw.to_degrees(),
            w[0].to_degrees()
        );
        assert!(
            (e.pitch - w[1]).abs().to_degrees() < 0.05,
            "pitch {}",
            e.pitch.to_degrees()
        );
        assert!(
            (e.roll - w[2]).abs().to_degrees() < 0.1,
            "roll {}",
            e.roll.to_degrees()
        );
        let (az, _) = e.heading.expect("a heading");
        assert!((az - 25.0).abs() < 3.0, "heading {az}");
        // the plain similarity fit reads that same flow as a much bigger turn
        let sim = fit_similarity(&pairs, 3.0).expect("similarity");
        assert!(
            yaw_deg(sim.dx, 320, 70.0).abs() > 1.5 * w[0].to_degrees(),
            "similarity yaw {}",
            yaw_deg(sim.dx, 320, 70.0)
        );
    }

    #[test]
    fn a_pure_pan_is_not_given_a_heading() {
        let f = 230.0;
        let w = [0.8f32.to_radians(), 0.0, 0.0];
        let e = fit_ego(&ego_flow(f, w, None, 200), f, false).expect("ego");
        assert!(e.heading.is_none());
        assert!(
            (e.yaw - w[0]).abs().to_degrees() < 0.05,
            "yaw {}",
            e.yaw.to_degrees()
        );
    }
}
