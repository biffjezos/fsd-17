//! `FSDT`: one training pair of the cleaning network on its way from the page to the compute server (`crates/server`), the same code on
//! both sides.
//!
//! Layout (little endian): `FSDT`, version (2), far (0 or 1: made from the two oldest pictures only), width (u16), height (u16), length of
//! the compressed body (u32), then the body: nine planes (render R, G, B, alpha, depth, truth R, G, B, truth depth), each as MED prediction residuals
//! (the same predictor as `fsdp`), deflated together. Lossless: the server trains on exactly the bytes the page had. A request is one or
//! more pairs one after the other.
use crate::cleantrain::P;
use crate::fsdp::{residuals, restore};
use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;

const MAGIC: &[u8; 4] = b"FSDT";
pub const VERSION: u8 = 2;
const HEAD: usize = 4 + 1 + 1 + 2 + 2 + 4;
const LEVEL: u8 = 3;
/// Largest side accepted (the page's pairs are 128 px wide).
pub const MAX_SIDE: usize = 512;
const PLANES: usize = 9;

#[derive(Debug)]
pub struct Pair {
    pub far: bool,
    pub w: usize,
    pub h: usize,
    /// RGBA, alpha 0 where nothing landed
    pub render: Vec<u8>,
    pub depth: Vec<u8>,
    /// RGBD (4 bytes a pixel): the real picture and its depth
    pub truth: Vec<u8>,
}

pub fn encode(
    far: bool,
    (w, h): (usize, usize),
    render: &[u8],
    depth: &[u8],
    truth: &[u8],
) -> Result<Vec<u8>, String> {
    if w < P || h < P || w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!(
            "a pair of {w} x {h} pixels does not fit (at least {P}, at most {MAX_SIDE} on each side)"
        ));
    }
    let n = w * h;
    if render.len() != n * 4 || depth.len() != n || truth.len() != n * 4 {
        return Err(format!(
            "the pair's planes have {} / {} / {} bytes, {} / {} / {} expected for {w} x {h}",
            render.len(),
            depth.len(),
            truth.len(),
            n * 4,
            n,
            n * 4
        ));
    }
    let mut res = Vec::with_capacity(PLANES * n);
    let mut plane = vec![0u8; n];
    let mut put = |src: &dyn Fn(usize) -> u8| {
        for (i, p) in plane.iter_mut().enumerate() {
            *p = src(i);
        }
        residuals(w, h, &plane, &mut res);
    };
    for c in 0..4 {
        put(&|i| render[i * 4 + c]);
    }
    put(&|i| depth[i]);
    for c in 0..4 {
        put(&|i| truth[i * 4 + c]);
    }
    let body = compress_to_vec(&res, LEVEL);
    let mut out = Vec::with_capacity(HEAD + body.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(u8::from(far));
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// The first pair of `b` and how many bytes it took.
pub fn decode_one(b: &[u8]) -> Result<(Pair, usize), String> {
    if b.len() < HEAD || &b[..4] != MAGIC {
        return Err("this is not a training pair (it does not start with FSDT)".into());
    }
    if b[4] != VERSION {
        return Err(format!(
            "the pair is in format {}, this server reads format {VERSION}",
            b[4]
        ));
    }
    let far = match b[5] {
        0 => false,
        1 => true,
        v => return Err(format!("the far flag of the pair is {v} (0 or 1)")),
    };
    let w = usize::from(u16::from_le_bytes([b[6], b[7]]));
    let h = usize::from(u16::from_le_bytes([b[8], b[9]]));
    let n = u32::from_le_bytes([b[10], b[11], b[12], b[13]]) as usize;
    if w < P || h < P || w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!(
            "a pair of {w} x {h} pixels is not accepted (at least {P}, at most {MAX_SIDE} on each side)"
        ));
    }
    if b.len() - HEAD < n {
        return Err(format!(
            "the pair is cut off: its header says {n} bytes of data, {} arrived",
            b.len() - HEAD
        ));
    }
    let px = w * h;
    let res = decompress_to_vec_with_limit(&b[HEAD..HEAD + n], PLANES * px)
        .map_err(|e| format!("the pair's data is damaged: {:?}", e.status))?;
    if res.len() != PLANES * px {
        return Err(format!(
            "the pair's data has {} bytes, {} are needed for {w} x {h}",
            res.len(),
            PLANES * px
        ));
    }
    let planes: Vec<Vec<u8>> = (0..PLANES)
        .map(|k| restore(w, h, &res[k * px..(k + 1) * px]))
        .collect();
    let mut render = vec![0u8; px * 4];
    let mut truth = vec![0u8; px * 4];
    for i in 0..px {
        for c in 0..4 {
            render[i * 4 + c] = planes[c][i];
        }
        for c in 0..4 {
            truth[i * 4 + c] = planes[5 + c][i];
        }
    }
    Ok((
        Pair {
            far,
            w,
            h,
            render,
            depth: planes[4].clone(),
            truth,
        },
        HEAD + n,
    ))
}

/// Every pair of a request body, in order. An empty body, or bytes after the last pair that are not a pair, are errors.
pub fn decode_all(mut b: &[u8]) -> Result<Vec<Pair>, String> {
    if b.is_empty() {
        return Err("the body is empty: send one or more training pairs (FSDT)".into());
    }
    let mut out = Vec::new();
    while !b.is_empty() {
        let (p, used) = decode_one(b).map_err(|e| format!("pair {}: {e}", out.len() + 1))?;
        out.push(p);
        b = &b[used..];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(w: usize, h: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let n = w * h;
        let render: Vec<u8> = (0..n * 4).map(|i| ((i * 7 + k * 13) % 251) as u8).collect();
        let depth: Vec<u8> = (0..n).map(|i| ((i / w + k) % 256) as u8).collect();
        let truth: Vec<u8> = (0..n * 4).map(|i| ((i * 3 + k) % 253) as u8).collect();
        (render, depth, truth)
    }

    #[test]
    fn two_pairs_come_back_exactly() {
        let (a, b) = (pair(80, 70, 1), pair(64, 64, 2));
        let mut body = encode(false, (80, 70), &a.0, &a.1, &a.2).unwrap();
        body.extend(encode(true, (64, 64), &b.0, &b.1, &b.2).unwrap());
        let got = decode_all(&body).unwrap();
        assert_eq!(got.len(), 2);
        assert!(!got[0].far && got[1].far);
        assert_eq!((got[0].w, got[0].h), (80, 70));
        assert_eq!(got[0].render, a.0);
        assert_eq!(got[0].depth, a.1);
        assert_eq!(got[0].truth, a.2);
        assert_eq!(got[1].render, b.0);
        assert_eq!(got[1].truth, b.2);
    }

    #[test]
    fn a_smooth_pair_is_much_smaller_than_raw() {
        let (w, h) = (128usize, 100usize);
        let render: Vec<u8> = (0..w * h)
            .flat_map(|i| [(i % w) as u8, 90, 40, 255])
            .collect();
        let depth = vec![120u8; w * h];
        let truth: Vec<u8> = (0..w * h)
            .flat_map(|i| [(i % w) as u8 / 2, 90, 40, 120])
            .collect();
        let body = encode(false, (w, h), &render, &depth, &truth).unwrap();
        assert!(body.len() * 20 < w * h * 9, "{} bytes", body.len());
    }

    #[test]
    fn what_does_not_fit_is_refused_with_a_reason() {
        let (r, d, t) = pair(64, 64, 0);
        assert!(encode(false, (32, 64), &r, &d, &t).is_err(), "too small");
        assert!(
            encode(false, (64, 64), &r[..10], &d, &t).is_err(),
            "wrong planes"
        );
        let good = encode(false, (64, 64), &r, &d, &t).unwrap();
        assert!(decode_all(&[]).unwrap_err().contains("empty"));
        assert!(decode_all(b"FSDP....").unwrap_err().contains("FSDT"));
        let mut v2 = good.clone();
        v2[4] = 9;
        assert!(decode_all(&v2).unwrap_err().contains("format 9"));
        assert!(decode_all(&good[..good.len() - 3])
            .unwrap_err()
            .contains("cut off"));
        let mut extra = good.clone();
        extra.extend_from_slice(b"junk");
        assert!(decode_all(&extra).unwrap_err().contains("pair 2"));
        // a header that claims a huge picture
        let mut big = good.clone();
        big[6..8].copy_from_slice(&60000u16.to_le_bytes());
        assert!(decode_all(&big).unwrap_err().contains("not accepted"));
        // a stream that inflates to more than the picture can hold
        let mut lie = good.clone();
        lie[8..10].copy_from_slice(&200u16.to_le_bytes());
        assert!(decode_all(&lie).is_err());
    }
}
