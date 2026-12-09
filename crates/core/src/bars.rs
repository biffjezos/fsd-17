//! Finds black bars (letterbox / pillarbox) that are part of the video file, not of the picture.
//! Feed it RGBA frames spread over the clip; a column or row that never gets brighter than `LIMIT` is a bar.

const LIMIT: f32 = 24.0;

pub struct Bars {
    w: usize,
    h: usize,
    col: Vec<f32>,
    row: Vec<f32>,
}

impl Bars {
    pub fn new(w: usize, h: usize) -> Bars {
        Bars {
            w,
            h,
            col: vec![0.0; w],
            row: vec![0.0; h],
        }
    }

    /// One frame of `w`x`h` RGBA bytes.
    pub fn add(&mut self, rgba: &[u8]) {
        for y in 0..self.h {
            for x in 0..self.w {
                let p = &rgba[(y * self.w + x) * 4..];
                let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                self.col[x] = self.col[x].max(l);
                self.row[y] = self.row[y].max(l);
            }
        }
    }

    /// (left, top, width, height) of the picture area in the pixels of the frames given.
    /// Never cuts more than a third of an axis: a dark scene is not a bar.
    pub fn picture(&self) -> (usize, usize, usize, usize) {
        fn cut(v: &[f32]) -> (usize, usize) {
            let n = v.len();
            let a = v.iter().take_while(|m| **m < LIMIT).count();
            let b = v.iter().rev().take_while(|m| **m < LIMIT).count();
            if a + b < n / 3 {
                (a, b)
            } else {
                (0, 0)
            }
        }
        let (l, r) = cut(&self.col);
        let (t, b) = cut(&self.row);
        (l, t, self.w - l - r, self.h - t - b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bright, textured frame with `l`/`r` black columns and `t`/`b` black rows.
    fn frame(
        w: usize,
        h: usize,
        (l, r, t, b): (usize, usize, usize, usize),
        seed: usize,
    ) -> Vec<u8> {
        let mut d = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let inside = x >= l && x < w - r && y >= t && y < h - b;
                let v = if inside {
                    90 + ((x * 7 + y * 13 + seed * 31) % 120) as u8
                } else {
                    0
                };
                let i = (y * w + x) * 4;
                d[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        d
    }

    #[test]
    fn finds_exact_pillarbox_and_letterbox() {
        let mut b = Bars::new(100, 60);
        for s in 0..3 {
            b.add(&frame(100, 60, (15, 10, 0, 0), s));
        }
        assert_eq!(b.picture(), (15, 0, 75, 60));
        let mut b = Bars::new(100, 60);
        b.add(&frame(100, 60, (0, 0, 8, 6), 0));
        assert_eq!(b.picture(), (0, 8, 100, 46));
    }

    #[test]
    fn a_dark_scene_is_not_a_bar() {
        let mut b = Bars::new(100, 60);
        b.add(&vec![5u8; 100 * 60 * 4]);
        assert_eq!(b.picture(), (0, 0, 100, 60));
    }

    #[test]
    fn full_frame_has_no_bars() {
        let mut b = Bars::new(64, 48);
        b.add(&frame(64, 48, (0, 0, 0, 0), 1));
        assert_eq!(b.picture(), (0, 0, 64, 48));
    }
}
