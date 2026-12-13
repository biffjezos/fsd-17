//! Surfaces for the Render view. A picture's samples form a grid; neighbouring samples are joined into two triangles (colour and depth
//! interpolated across them), except where the depth jumps (the edge of a person, the corner of a building). Loose squares left gaps on
//! every surface that is not facing the original camera: from another angle the ground and the walls broke up into the picture's rows and
//! columns. A software rasteriser with a depth buffer draws the triangles; the newest picture wins over an older one within half a metre.

/// One sample of the grid: its place in the world and the colour the camera saw there.
#[derive(Clone, Copy, Default)]
pub struct Vtx {
    pub p: [f32; 3],
    pub col: [u8; 3],
    /// the kind of surface (0..4, see `render::surface_group`), for the cleaning network
    pub g: u8,
    pub ok: bool,
}

/// A picture's samples as a grid with the edges that must not be joined (a depth jump between the two samples).
#[derive(Default, Clone)]
pub struct Mesh {
    pub nx: usize,
    pub ny: usize,
    pub v: Vec<Vtx>,
    /// the edge from (i, j) to (i + 1, j) is a depth jump
    pub cut_r: Vec<bool>,
    /// the edge from (i, j) to (i, j + 1) is a depth jump
    pub cut_d: Vec<bool>,
    /// the grid square at (i, j) is not made into triangles although its corners exist: it was seen at a grazing angle or lies next to
    /// a depth jump, where the picture's colour would be smeared over it (empty = none)
    pub skip: Vec<bool>,
}

impl Mesh {
    pub fn is_empty(&self) -> bool {
        self.v.iter().all(|v| !v.ok)
    }

    /// The cells (grid squares) that become two triangles: all four corners exist and none of the four edges is cut.
    pub(crate) fn cell_ok(&self, i: usize, j: usize) -> bool {
        let at = |a: usize, b: usize| b * self.nx + a;
        let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
        !self.skip.get(a).copied().unwrap_or(false)
            && self.v[a].ok
            && self.v[b].ok
            && self.v[c].ok
            && self.v[d].ok
            && !self.cut_r[a]
            && !self.cut_r[c]
            && !self.cut_d[a]
            && !self.cut_d[b]
    }
}

/// A projected corner: screen position, 1 / depth, colour.
#[derive(Clone, Copy)]
struct Pv {
    x: f32,
    y: f32,
    iz: f32,
    col: [f32; 3],
    g: u8,
}

/// The pixel buffer (RGBA, alpha 0 where nothing was drawn), the depth buffer and which picture wrote each pixel.
pub struct Raster {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
    pub zb: Vec<f32>,
    who: Vec<u8>,
    pub tris: usize,
    /// alpha says which kind of surface was drawn (`cleantrain::alpha_of`) instead of 255 (the cleaning network's input)
    pub classes: bool,
}

impl Raster {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            px: vec![0; w * h * 4],
            zb: vec![f32::INFINITY; w * h],
            who: vec![0; w * h],
            tris: 0,
            classes: false,
        }
    }

    /// A rasteriser that continues a picture drawn before (its colours and view distances), to add more surfaces to it.
    pub fn from_parts(w: usize, h: usize, px: Vec<u8>, zb: Vec<f32>) -> Self {
        assert!(
            px.len() == w * h * 4 && zb.len() == w * h,
            "picture and depth buffer do not match the size"
        );
        Self {
            w,
            h,
            px,
            zb,
            who: vec![0; w * h],
            tris: 0,
            classes: false,
        }
    }

    #[inline]
    fn put(&mut self, o: usize, k: u8, fz: f32, col: [u8; 3], g: u8) {
        if fz < self.zb[o] || (self.who[o] != k && fz <= self.zb[o] + 0.5) {
            self.zb[o] = fz;
            self.who[o] = k;
            let a = if self.classes {
                birdseye_core::cleantrain::alpha_of(g as usize)
            } else {
                255
            };
            self.px[o * 4..o * 4 + 4].copy_from_slice(&[col[0], col[1], col[2], a]);
        }
    }

    /// Draws one picture's surfaces. `proj` maps a world point to (screen x, screen y, depth) or None when it is behind the camera;
    /// `shade` darkens the picture (older ones).
    pub fn mesh(
        &mut self,
        k: u8,
        shade: f32,
        m: &Mesh,
        proj: &dyn Fn([f32; 3]) -> Option<[f32; 3]>,
    ) {
        if m.nx < 2 || m.ny < 2 {
            return;
        }
        let pv: Vec<Option<Pv>> =
            m.v.iter()
                .map(|v| {
                    if !v.ok {
                        return None;
                    }
                    let s = proj(v.p)?;
                    Some(Pv {
                        x: s[0],
                        y: s[1],
                        iz: 1.0 / s[2],
                        col: v.col.map(|c| c as f32 * shade),
                        g: v.g,
                    })
                })
                .collect();
        for j in 0..m.ny - 1 {
            for i in 0..m.nx - 1 {
                if !m.cell_ok(i, j) {
                    continue;
                }
                let at = |a: usize, b: usize| pv[b * m.nx + a];
                let (Some(a), Some(b), Some(c), Some(d)) =
                    (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1))
                else {
                    continue;
                };
                self.tri(k, &a, &b, &c);
                self.tri(k, &b, &d, &c);
            }
        }
    }

    fn tri(&mut self, k: u8, a: &Pv, b: &Pv, c: &Pv) {
        let (minx, maxx) = (a.x.min(b.x).min(c.x), a.x.max(b.x).max(c.x));
        let (miny, maxy) = (a.y.min(b.y).min(c.y), a.y.max(b.y).max(c.y));
        let x0 = (minx - 0.5).ceil().max(0.0);
        let x1 = (maxx - 0.5).floor().min(self.w as f32 - 1.0);
        let y0 = (miny - 0.5).ceil().max(0.0);
        let y1 = (maxy - 0.5).floor().min(self.h as f32 - 1.0);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-9 {
            return;
        }
        let inv = 1.0 / area;
        self.tris += 1;
        let eps = -1e-4;
        for y in y0 as usize..=y1 as usize {
            let py = y as f32 + 0.5;
            for x in x0 as usize..=x1 as usize {
                let px = x as f32 + 0.5;
                let w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * inv;
                let w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * inv;
                let w2 = 1.0 - w0 - w1;
                if w0 < eps || w1 < eps || w2 < eps {
                    continue;
                }
                let iz = w0 * a.iz + w1 * b.iz + w2 * c.iz;
                let fz = 1.0 / iz;
                let o = y * self.w + x;
                if fz < self.zb[o] || (self.who[o] != k && fz <= self.zb[o] + 0.5) {
                    let col = [0, 1, 2].map(|i| {
                        (w0 * a.col[i] + w1 * b.col[i] + w2 * c.col[i]).clamp(0.0, 255.0) as u8
                    });
                    self.put(o, k, fz, col, a.g);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane tilted away from the camera, sampled on a grid and seen from the side: the surface stays closed (no pixel gaps between
    /// the grid's rows), which loose squares sized for the original view do not manage.
    #[test]
    fn a_slanted_plane_stays_closed_and_a_depth_jump_stays_open() {
        let (nx, ny) = (20, 20);
        let mut m = Mesh {
            nx,
            ny,
            v: vec![Vtx::default(); nx * ny],
            cut_r: vec![false; nx * ny],
            cut_d: vec![false; nx * ny],
            skip: vec![],
        };
        for j in 0..ny {
            for i in 0..nx {
                // a floor: x across, z grows with the row (like the ground seen from a camera above it)
                m.v[j * nx + i] = Vtx {
                    p: [i as f32 * 0.5, 0.0, 2.0 + j as f32 * 0.5],
                    col: [200, 100, 50],
                    g: 0,
                    ok: true,
                };
            }
        }
        // seen from straight above, 20 pixels per metre
        let proj = |p: [f32; 3]| Some([p[0] * 20.0 + 10.0, p[2] * 20.0 - 30.0, 5.0 + p[1]]);
        let mut r = Raster::new(260, 260);
        r.mesh(0, 1.0, &m, &proj);
        let (mut covered, mut total) = (0, 0);
        for y in 11..198 {
            for x in 11..198 {
                total += 1;
                if r.px[(y * 260 + x) * 4 + 3] == 255 {
                    covered += 1;
                }
            }
        }
        assert_eq!(covered, total, "holes inside a closed surface");
        // cut the middle row: a gap must stay open
        for i in 0..nx {
            m.cut_d[9 * nx + i] = true;
        }
        let mut r = Raster::new(260, 260);
        r.mesh(0, 1.0, &m, &proj);
        let y_mid = (2.0 + 9.5 * 0.5) * 20.0 - 30.0;
        assert_eq!(
            r.px[((y_mid as usize) * 260 + 100) * 4 + 3],
            0,
            "a depth jump must stay open"
        );
    }

    /// A picture continued with more surfaces (the cleaning network's polygons): an undrawn pixel gets the colour, a pixel with a nearer
    /// surface keeps its own.
    #[test]
    fn a_continued_picture_keeps_nearer_surfaces_and_fills_the_rest() {
        let (w, h) = (40usize, 40usize);
        let mut px = vec![0u8; w * h * 4];
        let mut zb = vec![f32::INFINITY; w * h];
        let near = 5 * w + 5;
        px[near * 4..near * 4 + 4].copy_from_slice(&[9, 9, 9, 255]);
        zb[near] = 2.0;
        let v = |x: f32, y: f32| Vtx {
            p: [x, y, 0.0],
            col: [200, 100, 50],
            g: 0,
            ok: true,
        };
        let m = Mesh {
            nx: 2,
            ny: 2,
            v: vec![v(0.0, 0.0), v(30.0, 0.0), v(0.0, 30.0), v(30.0, 30.0)],
            cut_r: vec![false; 4],
            cut_d: vec![false; 4],
            skip: vec![],
        };
        let proj = |p: [f32; 3]| Some([p[0], p[1], 6.0]);
        let mut r = Raster::from_parts(w, h, px, zb);
        r.mesh(0, 1.0, &m, &proj);
        assert_eq!(
            &r.px[near * 4..near * 4 + 4],
            &[9, 9, 9, 255],
            "a nearer surface was overwritten"
        );
        let o = 20 * w + 20;
        assert_eq!(
            &r.px[o * 4..o * 4 + 4],
            &[200, 100, 50, 255],
            "the hole was not filled"
        );
    }
}
