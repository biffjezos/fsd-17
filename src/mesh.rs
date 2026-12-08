//! Depth map -> triangle mesh. Each keyframe becomes a grid mesh whose UVs map
//! straight into that frame's camera image, so it is rendered textured.
//! Triangles that span a depth jump (object edges) are dropped.

use crate::math::*;

pub struct Mesh {
    /// x, y, z, u, v per vertex (world position, texture coordinate).
    pub verts: Vec<f32>,
    pub idx: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    depth: &[f32],
    dw: usize,
    dh: usize,
    proj: &M4,
    pose: &M4,
    stride: usize,
    max_depth: f32,
    max_ratio: f32,
) -> Mesh {
    let stride = stride.max(1);
    let intr = Intr::from_proj(proj);
    let (gw, gh) = (dw.div_ceil(stride), dh.div_ceil(stride));
    let mut vid = vec![u32::MAX; gw * gh];
    let mut verts = Vec::new();
    let mut zs = vec![0f32; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            let (x, y) = (gx * stride, gy * stride);
            let d = depth[y * dw + x];
            if d > 0.1 && d <= max_depth && d.is_finite() {
                let (u, v) = ((x as f32 + 0.5) / dw as f32, (y as f32 + 0.5) / dh as f32);
                let p = xform_point(pose, intr.unproject(u, v, d));
                vid[gy * gw + gx] = (verts.len() / 5) as u32;
                zs[gy * gw + gx] = d;
                verts.extend_from_slice(&[p[0], p[1], p[2], u, v]);
            }
        }
    }
    let mut idx = Vec::new();
    for gy in 0..gh.saturating_sub(1) {
        for gx in 0..gw.saturating_sub(1) {
            let c = [
                gy * gw + gx,
                gy * gw + gx + 1,
                (gy + 1) * gw + gx,
                (gy + 1) * gw + gx + 1,
            ];
            if c.iter().any(|&i| vid[i] == u32::MAX) {
                continue;
            }
            let (mut lo, mut hi) = (f32::MAX, 0f32);
            for &i in &c {
                lo = lo.min(zs[i]);
                hi = hi.max(zs[i]);
            }
            // depth jump, or a surface nearly parallel to the viewing ray (stretched shard)
            let step = intr.pixel_size(lo, dw) * stride as f32;
            if hi > lo * max_ratio || hi - lo > 5.0 * step {
                continue;
            }
            let [a, b, cc, d] = [vid[c[0]], vid[c[1]], vid[c[2]], vid[c[3]]];
            idx.extend_from_slice(&[a, cc, b, b, cc, d]);
        }
    }
    Mesh { verts, idx }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_wall_and_jump() {
        let (w, h) = (16, 12);
        let mut depth = vec![2.0f32; w * h];
        let proj = perspective(1.0, w as f32 / h as f32, 0.1, 50.0);
        let ident = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let m = build(&depth, w, h, &proj, &ident, 1, 10.0, 1.15);
        assert_eq!(m.verts.len() / 5, w * h);
        assert_eq!(m.idx.len(), (w - 1) * (h - 1) * 6);
        // right half much closer: the seam between halves is cut
        for y in 0..h {
            for x in w / 2..w {
                depth[y * w + x] = 0.8;
            }
        }
        let m2 = build(&depth, w, h, &proj, &ident, 1, 10.0, 1.15);
        assert_eq!(m2.idx.len(), (w - 1) * (h - 1) * 6 - (h - 1) * 6);
    }
}
