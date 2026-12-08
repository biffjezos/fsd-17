//! Small 3D geometry toolbox in f64: rotations, similarity transform from point pairs (Horn),
//! symmetric eigen solver, dense Cholesky.

pub type V = [f64; 3];
pub type R = [[f64; 3]; 3];

pub const I3: R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}
pub fn mul(a: &R, b: &R) -> R {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}
pub fn apply(r: &R, v: V) -> V {
    [dot(r[0], v), dot(r[1], v), dot(r[2], v)]
}
pub fn apply_t(r: &R, v: V) -> V {
    [
        r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
        r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
        r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
    ]
}
pub fn transpose(r: &R) -> R {
    [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ]
}

/// Rotation from a rotation vector (Rodrigues).
pub fn exp(w: V) -> R {
    let th = norm(w);
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    let (a, b) = if th < 1e-9 {
        (1.0, 0.5)
    } else {
        (th.sin() / th, (1.0 - th.cos()) / (th * th))
    };
    let mut r = I3;
    for i in 0..3 {
        for j in 0..3 {
            let kk: f64 = (0..3).map(|m| k[i][m] * k[m][j]).sum();
            r[i][j] += a * k[i][j] + b * kk;
        }
    }
    r
}

/// Angle (radians) of a rotation.
pub fn angle(r: &R) -> f64 {
    (((r[0][0] + r[1][1] + r[2][2]) - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos()
}

pub fn quat_to_rot(q: [f64; 4]) -> R {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Eigenvector of the largest eigenvalue of a symmetric 4x4 matrix (Jacobi rotations).
fn top_eigvec4(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..60 {
        let (mut p, mut q, mut m) = (0, 1, 0.0);
        for i in 0..4 {
            for j in i + 1..4 {
                if a[i][j].abs() > m {
                    m = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if m < 1e-14 {
            break;
        }
        let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (c, s) = (th.cos(), th.sin());
        for k in 0..4 {
            let (akp, akq) = (a[k][p], a[k][q]);
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
        }
        for k in 0..4 {
            let (apk, aqk) = (a[p][k], a[q][k]);
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
        }
        for row in v.iter_mut() {
            let (vp, vq) = (row[p], row[q]);
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    [v[0][best], v[1][best], v[2][best], v[3][best]]
}

/// dst ≈ s·R·src + t
#[derive(Clone, Copy, Debug)]
pub struct Sim3 {
    pub s: f64,
    pub r: R,
    pub t: V,
}

impl Sim3 {
    pub fn apply(&self, p: V) -> V {
        add(scale(apply(&self.r, p), self.s), self.t)
    }
}

/// Least-squares similarity transform (Horn's quaternion method, scale from the spread of both sets).
pub fn umeyama(src: &[V], dst: &[V]) -> Option<Sim3> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    let (mut ca, mut cb) = ([0.0; 3], [0.0; 3]);
    for i in 0..n {
        for k in 0..3 {
            ca[k] += src[i][k] / n as f64;
            cb[k] += dst[i][k] / n as f64;
        }
    }
    let mut m = [[0.0; 3]; 3];
    let (mut va, mut vb) = (0.0, 0.0);
    for i in 0..n {
        let (a, b) = (sub(src[i], ca), sub(dst[i], cb));
        va += dot(a, a);
        vb += dot(b, b);
        for x in 0..3 {
            for y in 0..3 {
                m[x][y] += a[x] * b[y];
            }
        }
    }
    if va < 1e-12 || vb < 1e-12 {
        return None;
    }
    let (sxx, sxy, sxz, syx, syy, syz, szx, szy, szz) = (
        m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
    );
    let nm = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let r = quat_to_rot(top_eigvec4(nm));
    let s = (vb / va).sqrt();
    let t = sub(cb, scale(apply(&r, ca), s));
    Some(Sim3 { s, r, t })
}

/// In-place Cholesky solve of (A) x = b for symmetric positive definite A (n×n, row-major).
pub fn cholesky_solve(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 1e-14 {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umeyama_recovers_a_known_similarity() {
        let r = exp([0.3, -0.5, 0.2]);
        let (s, t) = (1.7, [0.4, -1.0, 2.0]);
        let src: Vec<V> = (0..20)
            .map(|i| {
                [
                    (i as f64 * 0.7).sin() * 2.0,
                    (i as f64 * 1.3).cos(),
                    i as f64 * 0.1,
                ]
            })
            .collect();
        let dst: Vec<V> = src
            .iter()
            .map(|p| add(scale(apply(&r, *p), s), t))
            .collect();
        let sim = umeyama(&src, &dst).unwrap();
        assert!((sim.s - s).abs() < 1e-9);
        for p in &src {
            assert!(norm(sub(sim.apply(*p), add(scale(apply(&r, *p), s), t))) < 1e-8);
        }
    }

    #[test]
    fn cholesky_solves() {
        let mut a = vec![4.0, 1.0, 1.0, 3.0];
        let mut b = vec![1.0, 2.0];
        assert!(cholesky_solve(&mut a, &mut b, 2));
        assert!((b[0] - 1.0 / 11.0).abs() < 1e-9 && (b[1] - 7.0 / 11.0).abs() < 1e-9);
    }
}
