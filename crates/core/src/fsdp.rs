//! `FSDP`: the picture the page sends to the compute server (`crates/server`), the same code on both sides.
//!
//! One picture = one network input at the size the network takes (depth: a square of 196, 266 or 518 px; segmentation: 2:1, or turned for a
//! portrait picture). The page has already averaged the camera picture down to that size, so the server resizes nothing.
//!
//! Layout (little endian): `FSDP`, version (1), kind (0 depth, 1 segmentation), mode (0 = `Mode::Sub420`, 1 = `Mode::Lossless`), width (u16),
//! height (u16), length of the compressed body (u32), then the body: three planes as prediction residuals, deflated. A request is one or more
//! such pictures one after the other.
//!
//! * `Lossless`: the planes are G, R-G and B-G (all full size, differences modulo 256 around 128). The server gets exactly the bytes the
//!   page had.
//! * `Sub420`: Y, Cb, Cr (BT.601 full range, integer arithmetic) with the chroma planes at half the size (each the mean of a 2x2 block,
//!   rebuilt by bilinear interpolation). Smaller, but not lossless: the networks' answers change (measured in `crates/server/tests/frame.rs`,
//!   see CLAUDE.md for the numbers). A grey picture is exact in both modes.

use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;

const MAGIC: &[u8; 4] = b"FSDP";
const VERSION: u8 = 1;
const HEAD: usize = 4 + 1 + 1 + 1 + 2 + 2 + 4;
/// A side may not be longer than this (the networks take at most about 1036 px).
pub const MAX_SIDE: usize = 4096;
/// deflate level: 1 = fastest. Measured in `tests`, see the numbers in CLAUDE.md.
const LEVEL: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Depth,
    Seg,
}

impl Kind {
    fn byte(self) -> u8 {
        match self {
            Kind::Depth => 0,
            Kind::Seg => 1,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Depth => "depth",
            Kind::Seg => "segmentation",
        }
    }
}

/// How the colour is stored (see the top of the file).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Sub420,
    Lossless,
}

impl Mode {
    fn byte(self) -> u8 {
        match self {
            Mode::Sub420 => 0,
            Mode::Lossless => 1,
        }
    }
}

/// A decoded picture: interleaved RGB bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub kind: Kind,
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

fn chroma_dims(w: usize, h: usize) -> (usize, usize) {
    (w.div_ceil(2), h.div_ceil(2))
}

/// RGB -> (Y, Cb, Cr) of one pixel, 0..=255 each, BT.601 full range.
fn to_ycc(r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    let y = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
    let cb = (-11059 * r - 21709 * g + 32768 * b + 8421376) >> 16;
    let cr = (32768 * r - 27439 * g - 5329 * b + 8421376) >> 16;
    (y.clamp(0, 255), cb.clamp(0, 255), cr.clamp(0, 255))
}

fn to_rgb(y: i32, cb: i32, cr: i32) -> [u8; 3] {
    let (cb, cr) = (cb - 128, cr - 128);
    let r = y + ((91881 * cr + 32768) >> 16);
    let g = y - ((22554 * cb + 46802 * cr + 32768) >> 16);
    let b = y + ((116130 * cb + 32768) >> 16);
    [
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    ]
}

/// Interleaved RGB -> planes Y (w x h), Cb and Cr (chroma_dims).
fn split(w: usize, h: usize, rgb: &[u8]) -> [Vec<u8>; 3] {
    let (cw, ch) = chroma_dims(w, h);
    let mut y = vec![0u8; w * h];
    let mut sum = vec![[0i32; 2]; cw * ch];
    let mut cnt = vec![0i32; cw * ch];
    for py in 0..h {
        for px in 0..w {
            let i = (py * w + px) * 3;
            let (yy, cb, cr) = to_ycc(rgb[i] as i32, rgb[i + 1] as i32, rgb[i + 2] as i32);
            y[py * w + px] = yy as u8;
            let c = (py / 2) * cw + px / 2;
            sum[c][0] += cb;
            sum[c][1] += cr;
            cnt[c] += 1;
        }
    }
    let mut cb = vec![0u8; cw * ch];
    let mut cr = vec![0u8; cw * ch];
    for c in 0..cw * ch {
        cb[c] = ((sum[c][0] + cnt[c] / 2) / cnt[c]) as u8;
        cr[c] = ((sum[c][1] + cnt[c] / 2) / cnt[c]) as u8;
    }
    [y, cb, cr]
}

/// A chroma value at pixel `p` along an axis (chroma samples sit between pixel pairs): 3/4 the nearer sample, 1/4 the next one.
/// Returns the two sample indices and the weight (out of 4) of the first.
fn tap(p: usize, n: usize) -> (usize, usize) {
    let k = p / 2;
    let other = if p.is_multiple_of(2) {
        k.saturating_sub(1)
    } else {
        (k + 1).min(n - 1)
    };
    (k, other)
}

/// Planes -> interleaved RGB (chroma rebuilt by bilinear interpolation).
fn join(w: usize, h: usize, planes: &[Vec<u8>; 3]) -> Vec<u8> {
    let (cw, ch) = chroma_dims(w, h);
    let mut out = vec![0u8; w * h * 3];
    for py in 0..h {
        let (y0, y1) = tap(py, ch);
        for px in 0..w {
            let (x0, x1) = tap(px, cw);
            let mix = |pl: &[u8]| {
                let v = |y: usize, x: usize| pl[y * cw + x] as i32;
                // weights 3/4 and 1/4 on each axis -> 9, 3, 3, 1 out of 16
                (9 * v(y0, x0) + 3 * v(y0, x1) + 3 * v(y1, x0) + v(y1, x1) + 8) >> 4
            };
            let rgb = to_rgb(
                planes[0][py * w + px] as i32,
                mix(&planes[1]),
                mix(&planes[2]),
            );
            out[(py * w + px) * 3..(py * w + px) * 3 + 3].copy_from_slice(&rgb);
        }
    }
    out
}

/// Prediction of a sample from its decoded neighbours: the median edge detector of LOCO-I (the median of left, above and left + above -
/// above-left), which follows an edge instead of smearing across it.
fn predict(a: i32, b: i32, c: i32) -> i32 {
    if c >= a.max(b) {
        a.min(b)
    } else if c <= a.min(b) {
        a.max(b)
    } else {
        a + b - c
    }
}

pub(crate) fn residuals(w: usize, h: usize, p: &[u8], out: &mut Vec<u8>) {
    for y in 0..h {
        for x in 0..w {
            let a = if x > 0 {
                p[y * w + x - 1] as i32
            } else if y > 0 {
                p[(y - 1) * w] as i32
            } else {
                0
            };
            let b = if y > 0 { p[(y - 1) * w + x] as i32 } else { a };
            let c = if x > 0 && y > 0 {
                p[(y - 1) * w + x - 1] as i32
            } else {
                b
            };
            out.push((p[y * w + x] as i32 - predict(a, b, c)) as u8);
        }
    }
}

pub(crate) fn restore(w: usize, h: usize, r: &[u8]) -> Vec<u8> {
    let mut p = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let a = if x > 0 {
                p[y * w + x - 1] as i32
            } else if y > 0 {
                p[(y - 1) * w] as i32
            } else {
                0
            };
            let b = if y > 0 { p[(y - 1) * w + x] as i32 } else { a };
            let c = if x > 0 && y > 0 {
                p[(y - 1) * w + x - 1] as i32
            } else {
                b
            };
            p[y * w + x] = (r[y * w + x] as i32 + predict(a, b, c)) as u8;
        }
    }
    p
}

/// One picture as bytes. `rgb` is `w * h * 3` interleaved bytes.
pub fn encode(kind: Kind, mode: Mode, w: usize, h: usize, rgb: &[u8]) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!(
            "a picture of {w} x {h} pixels does not fit the format"
        ));
    }
    if rgb.len() != w * h * 3 {
        return Err(format!(
            "{} bytes for {w} x {h} RGB pixels ({} expected)",
            rgb.len(),
            w * h * 3
        ));
    }
    let mut res = Vec::new();
    match mode {
        Mode::Sub420 => {
            let [y, cb, cr] = split(w, h, rgb);
            let (cw, ch) = chroma_dims(w, h);
            res.reserve(w * h + 2 * cw * ch);
            residuals(w, h, &y, &mut res);
            residuals(cw, ch, &cb, &mut res);
            residuals(cw, ch, &cr, &mut res);
        }
        Mode::Lossless => {
            let n = w * h;
            let mut g = vec![0u8; n];
            let mut rg = vec![0u8; n];
            let mut bg = vec![0u8; n];
            for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                g[i] = p[1];
                rg[i] = p[0].wrapping_sub(p[1]).wrapping_add(128);
                bg[i] = p[2].wrapping_sub(p[1]).wrapping_add(128);
            }
            res.reserve(3 * n);
            residuals(w, h, &g, &mut res);
            residuals(w, h, &rg, &mut res);
            residuals(w, h, &bg, &mut res);
        }
    }
    let body = compress_to_vec(&res, LEVEL);
    let mut out = Vec::with_capacity(HEAD + body.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(kind.byte());
    out.push(mode.byte());
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// The first picture of `b` and how many bytes it took.
pub fn decode_one(b: &[u8]) -> Result<(Picture, usize), String> {
    if b.len() < HEAD || &b[..4] != MAGIC {
        return Err("this is not an FSDP picture (it does not start with FSDP)".into());
    }
    if b[4] != VERSION {
        return Err(format!(
            "the picture is in format {}, this server reads format {VERSION}",
            b[4]
        ));
    }
    let kind = match b[5] {
        0 => Kind::Depth,
        1 => Kind::Seg,
        k => {
            return Err(format!(
                "unknown picture kind {k} (0 depth, 1 segmentation)"
            ))
        }
    };
    let mode = match b[6] {
        0 => Mode::Sub420,
        1 => Mode::Lossless,
        m => {
            return Err(format!(
                "unknown picture mode {m} (0 = 4:2:0, 1 = lossless)"
            ))
        }
    };
    let w = usize::from(u16::from_le_bytes([b[7], b[8]]));
    let h = usize::from(u16::from_le_bytes([b[9], b[10]]));
    let n = u32::from_le_bytes([b[11], b[12], b[13], b[14]]) as usize;
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!("a picture of {w} x {h} pixels is not accepted"));
    }
    if b.len() - HEAD < n {
        return Err(format!(
            "the picture is cut off: its header says {n} bytes of data, {} arrived",
            b.len() - HEAD
        ));
    }
    let (cw, ch) = chroma_dims(w, h);
    let want = match mode {
        Mode::Sub420 => w * h + 2 * cw * ch,
        Mode::Lossless => 3 * w * h,
    };
    let res = decompress_to_vec_with_limit(&b[HEAD..HEAD + n], want)
        .map_err(|e| format!("the picture's data is damaged: {:?}", e.status))?;
    if res.len() != want {
        return Err(format!(
            "the picture's data has {} bytes, {want} are needed for {w} x {h}",
            res.len()
        ));
    }
    let rgb = match mode {
        Mode::Sub420 => {
            let y = restore(w, h, &res[..w * h]);
            let cb = restore(cw, ch, &res[w * h..w * h + cw * ch]);
            let cr = restore(cw, ch, &res[w * h + cw * ch..]);
            join(w, h, &[y, cb, cr])
        }
        Mode::Lossless => {
            let n = w * h;
            let g = restore(w, h, &res[..n]);
            let rg = restore(w, h, &res[n..2 * n]);
            let bg = restore(w, h, &res[2 * n..]);
            let mut rgb = vec![0u8; 3 * n];
            for i in 0..n {
                rgb[i * 3] = rg[i].wrapping_sub(128).wrapping_add(g[i]);
                rgb[i * 3 + 1] = g[i];
                rgb[i * 3 + 2] = bg[i].wrapping_sub(128).wrapping_add(g[i]);
            }
            rgb
        }
    };
    Ok((Picture { kind, w, h, rgb }, HEAD + n))
}

/// Every picture of a request body, in order. An empty body, or bytes after the last picture that are not a picture, are errors.
pub fn decode_all(mut b: &[u8]) -> Result<Vec<Picture>, String> {
    let mut v = vec![];
    while !b.is_empty() {
        let (p, used) = decode_one(b).map_err(|e| format!("picture {}: {e}", v.len() + 1))?;
        v.push(p);
        b = &b[used..];
    }
    if v.is_empty() {
        return Err("the body holds no picture".into());
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                v.extend_from_slice(&f(x, y));
            }
        }
        v
    }

    #[test]
    fn grey_pictures_are_exact_at_any_size() {
        for (w, h) in [(1, 1), (2, 2), (7, 5), (64, 33), (196, 196)] {
            let rgb = picture(w, h, |x, y| {
                let v = ((x * 13 + y * 7) % 256) as u8;
                [v, v, v]
            });
            let b = encode(Kind::Depth, Mode::Sub420, w, h, &rgb).unwrap();
            let (p, used) = decode_one(&b).unwrap();
            assert_eq!(used, b.len());
            assert_eq!((p.kind, p.w, p.h), (Kind::Depth, w, h));
            assert_eq!(p.rgb, rgb, "{w}x{h}");
        }
    }

    #[test]
    fn lossless_mode_returns_every_byte() {
        // noise, hard colour edges and every value 0..=255 in every channel: not one byte may change
        let mut state = 12345u32;
        let mut rnd = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        for (w, h) in [(1, 1), (3, 5), (64, 48), (131, 77)] {
            let noise: Vec<u8> = (0..w * h * 3).map(|_| rnd()).collect();
            for src in [
                noise,
                picture(
                    w,
                    h,
                    |x, _| if x % 2 == 0 { [255, 0, 0] } else { [0, 0, 255] },
                ),
            ] {
                let (p, used) =
                    decode_one(&encode(Kind::Seg, Mode::Lossless, w, h, &src).unwrap()).unwrap();
                assert!(used > 14);
                assert_eq!(p.rgb, src, "{w}x{h}");
            }
        }
    }

    #[test]
    fn colour_is_close_where_it_is_smooth_and_far_where_it_is_not() {
        // smooth colour ramp: the 2x2 chroma average costs almost nothing
        let (w, h) = (96, 64);
        let ramp = picture(w, h, |x, y| {
            [(x * 2) as u8, (y * 3) as u8, (255 - x - y) as u8]
        });
        let (p, _) = decode_one(&encode(Kind::Seg, Mode::Sub420, w, h, &ramp).unwrap()).unwrap();
        let worst = ramp
            .iter()
            .zip(&p.rgb)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 3, "smooth ramp, worst channel error {worst}");
        // hard colour edge every pixel (red / blue stripes): the chroma is averaged away, this is the loss that has to be measured on pictures
        let stripes = picture(
            w,
            h,
            |x, _| if x % 2 == 0 { [255, 0, 0] } else { [0, 0, 255] },
        );
        let (q, _) = decode_one(&encode(Kind::Seg, Mode::Sub420, w, h, &stripes).unwrap()).unwrap();
        let err = stripes
            .iter()
            .zip(&q.rgb)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(
            err > 50,
            "one-pixel colour stripes lose their colour ({err})"
        );
    }

    #[test]
    fn a_request_can_hold_two_pictures_and_refuses_everything_else() {
        let a = picture(8, 8, |x, y| [x as u8 * 30, y as u8 * 30, 9]);
        let mut body = encode(Kind::Depth, Mode::Lossless, 8, 8, &a).unwrap();
        body.extend(encode(Kind::Seg, Mode::Sub420, 8, 4, &a[..8 * 4 * 3]).unwrap());
        let v = decode_all(&body).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(
            (v[0].kind, v[1].kind, v[1].w, v[1].h),
            (Kind::Depth, Kind::Seg, 8, 4)
        );
        assert!(decode_all(&[]).unwrap_err().contains("no picture"));
        assert!(decode_all(b"nope, not a picture at all")
            .unwrap_err()
            .contains("FSDP"));
        // cut off
        assert!(decode_all(&body[..body.len() - 3])
            .unwrap_err()
            .contains("cut off"));
        // a wrong version, kind and size
        let mut bad = body.clone();
        bad[4] = 9;
        assert!(decode_all(&bad).unwrap_err().contains("format 9"));
        let mut bad = body.clone();
        bad[5] = 7;
        assert!(decode_all(&bad).unwrap_err().contains("kind 7"));
        let mut bad = body.clone();
        bad[6] = 5;
        assert!(decode_all(&bad).unwrap_err().contains("mode 5"));
        let mut bad = body.clone();
        bad[7] = 0;
        bad[8] = 0;
        assert!(decode_all(&bad).is_err());
        // the data says one size, the header another: the decompressed length does not match
        let mut bad = body.clone();
        bad[7] = 9;
        assert!(decode_all(&bad).is_err());
        // trailing garbage
        let mut more = body.clone();
        more.extend_from_slice(b"xx");
        assert!(decode_all(&more).is_err());
    }

    #[test]
    fn a_small_stream_cannot_claim_a_huge_picture() {
        // header says 4096 x 4096 (50 MB of planes) but the stream holds one byte: refused without allocating the picture
        let mut b = Vec::new();
        b.extend_from_slice(b"FSDP");
        b.extend_from_slice(&[1, 0]);
        b.extend_from_slice(&4096u16.to_le_bytes());
        b.extend_from_slice(&4096u16.to_le_bytes());
        let body = compress_to_vec(&[0u8; 1], 1);
        b.extend_from_slice(&(body.len() as u32).to_le_bytes());
        b.extend_from_slice(&body);
        assert!(decode_all(&b).is_err());
        assert!(encode(Kind::Depth, Mode::Lossless, 5000, 10, &[0; 150000]).is_err());
        assert!(encode(Kind::Depth, Mode::Lossless, 4, 4, &[0; 10]).is_err());
    }

    #[test]
    fn a_flat_picture_is_tiny() {
        let rgb = picture(518, 518, |_, _| [90, 120, 60]);
        let b = encode(Kind::Depth, Mode::Sub420, 518, 518, &rgb).unwrap();
        assert!(b.len() < 2000, "{}", b.len());
    }
}
