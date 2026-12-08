//! Minimal column-major 4x4 / vec3 helpers (WebXR / WebGL convention).

pub type V3 = [f32; 3];
pub type M4 = [f32; 16];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
pub fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-12 {
        scale(a, 1.0 / l)
    } else {
        a
    }
}

/// Rigid camera-to-world transform: p_world = R * p_cam + t.
#[inline]
pub fn xform_point(m: &M4, p: V3) -> V3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// Inverse of a rigid transform applied to a point: p_cam = R^T (p_world - t).
#[inline]
pub fn inv_xform_point(m: &M4, p: V3) -> V3 {
    let d = [p[0] - m[12], p[1] - m[13], p[2] - m[14]];
    [
        m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
        m[4] * d[0] + m[5] * d[1] + m[6] * d[2],
        m[8] * d[0] + m[9] * d[1] + m[10] * d[2],
    ]
}

pub fn translation(m: &M4) -> V3 {
    [m[12], m[13], m[14]]
}

pub fn to_m4(s: &[f32]) -> M4 {
    let mut m = [0.0; 16];
    m.copy_from_slice(&s[..16]);
    m
}

/// Camera-to-world from position + forward direction (camera looks along -Z).
pub fn look_dir(pos: V3, fwd: V3, up: V3) -> M4 {
    let f = norm(fwd);
    let r = norm(cross(f, up));
    let u = cross(r, f);
    [
        r[0], r[1], r[2], 0.0, u[0], u[1], u[2], 0.0, -f[0], -f[1], -f[2], 0.0, pos[0], pos[1],
        pos[2], 1.0,
    ]
}

pub fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> M4 {
    let f = 1.0 / (fovy * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        (far + near) * nf,
        -1.0,
        0.0,
        0.0,
        2.0 * far * near * nf,
        0.0,
    ]
}

/// Pinhole model extracted from a GL projection matrix.
/// Works with off-centre (asymmetric) frusta as delivered by WebXR.
#[derive(Clone, Copy, Debug)]
pub struct Intr {
    pub p0: f32,
    pub p5: f32,
    pub p8: f32,
    pub p9: f32,
}

impl Intr {
    pub fn from_proj(p: &M4) -> Self {
        Intr {
            p0: p[0],
            p5: p[5],
            p8: p[8],
            p9: p[9],
        }
    }

    /// (u, v) in [0,1], v pointing down; d = positive distance along view axis.
    #[inline]
    pub fn unproject(&self, u: f32, v: f32, d: f32) -> V3 {
        let xn = 2.0 * u - 1.0;
        let yn = 1.0 - 2.0 * v;
        [
            d * (xn + self.p8) / self.p0,
            d * (yn + self.p9) / self.p5,
            -d,
        ]
    }

    /// View-space point -> (u, v, d). None when behind the camera.
    #[inline]
    pub fn project(&self, pc: V3) -> Option<(f32, f32, f32)> {
        let d = -pc[2];
        if d <= 1e-3 {
            return None;
        }
        let xn = (self.p0 * pc[0] + self.p8 * pc[2]) / d;
        let yn = (self.p5 * pc[1] + self.p9 * pc[2]) / d;
        Some(((xn + 1.0) * 0.5, (1.0 - yn) * 0.5, d))
    }

    /// Size (metres) of one pixel at distance d for an image `w` pixels wide.
    #[inline]
    pub fn pixel_size(&self, d: f32, w: usize) -> f32 {
        d * 2.0 / (self.p0 * w as f32)
    }
}
