//! The answer of the compute server (`crates/server`) to one picture, as bytes: the same on both sides, so the page and the server cannot drift.
//!
//! Layout (little endian): `FSDR`, version (2), flags (bit 0 depth, bit 1 segmentation), depth side (u16), segmentation width and height (u16, u16),
//! milliseconds spent decoding the picture, on depth and on segmentation (f32 each), then ONE deflate stream (the rest of the body) that holds
//! the depth map (side x side u16, metres x 256, 0 = unknown; sent as the difference to the value on the left, the low bytes of all
//! pixels first and then the high bytes, so that the smooth part compresses) and then the class map (width x height u8, the winning class of
//! each output pixel). Lossless: the page gets exactly the numbers the server computed.

/// Depth is sent as whole units of 1/256 m: 4 mm steps, 255 m at most.
pub const DEPTH_UNIT: f32 = 256.0;

use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;

const MAGIC: &[u8; 4] = b"FSDR";
const VERSION: u8 = 2;
const HEAD: usize = 4 + 1 + 1 + 2 + 2 + 2 + 12;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reply {
    /// side of the square depth map and its values in 1/256 m
    pub depth: Option<(usize, Vec<u16>)>,
    /// width, height and the class of each pixel
    pub seg: Option<(usize, usize, Vec<u8>)>,
    pub ms_decode: f32,
    pub ms_depth: f32,
    pub ms_seg: f32,
}

/// Metres to the transmitted unit (clamped to what fits; not a number and negative values become 0 = unknown).
pub fn quantise(metres: f32) -> u16 {
    if metres.is_nan() || metres <= 0.0 {
        0
    } else {
        (metres * DEPTH_UNIT).round().min(65535.0) as u16
    }
}

pub fn encode(r: &Reply) -> Result<Vec<u8>, String> {
    let (ds, dn) = r.depth.as_ref().map_or((0, 0), |d| (d.0, d.1.len()));
    if dn != ds * ds {
        return Err(format!("the depth map has {dn} values for a side of {ds}"));
    }
    let (sw, sh, sn) = r.seg.as_ref().map_or((0, 0, 0), |s| (s.0, s.1, s.2.len()));
    if sn != sw * sh {
        return Err(format!(
            "the class map has {sn} values for {sw} x {sh} pixels"
        ));
    }
    if ds > 65535 || sw > 65535 || sh > 65535 {
        return Err("a side is too long for the format".into());
    }
    let mut out = Vec::with_capacity(HEAD + dn + sn);
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(u8::from(r.depth.is_some()) | (u8::from(r.seg.is_some()) << 1));
    out.extend_from_slice(&(ds as u16).to_le_bytes());
    out.extend_from_slice(&(sw as u16).to_le_bytes());
    out.extend_from_slice(&(sh as u16).to_le_bytes());
    for ms in [r.ms_decode, r.ms_depth, r.ms_seg] {
        out.extend_from_slice(&ms.to_le_bytes());
    }
    let mut raw = Vec::with_capacity(dn * 2 + sn);
    if let Some((_, d)) = &r.depth {
        let delta: Vec<u16> = (0..d.len())
            .map(|i| {
                let left = if i % ds == 0 { 0 } else { d[i - 1] };
                d[i].wrapping_sub(left)
            })
            .collect();
        raw.extend(delta.iter().map(|v| (v & 255) as u8));
        raw.extend(delta.iter().map(|v| (v >> 8) as u8));
    }
    if let Some((_, _, s)) = &r.seg {
        raw.extend_from_slice(s);
    }
    out.extend_from_slice(&compress_to_vec(&raw, 3));
    Ok(out)
}

pub fn decode(b: &[u8]) -> Result<Reply, String> {
    if b.len() < HEAD || &b[..4] != MAGIC {
        return Err("this is not an answer of the compute server".into());
    }
    if b[4] != VERSION {
        return Err(format!(
            "the server answers in format {}, this page reads format {VERSION}",
            b[4]
        ));
    }
    let flags = b[5];
    let u = |at: usize| usize::from(u16::from_le_bytes([b[at], b[at + 1]]));
    let f = |at: usize| f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let (ds, sw, sh) = (u(6), u(8), u(10));
    let (dn, sn) = (
        if flags & 1 != 0 { ds * ds } else { 0 },
        if flags & 2 != 0 { sw * sh } else { 0 },
    );
    let raw = decompress_to_vec_with_limit(&b[HEAD..], dn * 2 + sn)
        .map_err(|e| format!("the answer's data is damaged: {:?}", e.status))?;
    if raw.len() != dn * 2 + sn {
        return Err(format!(
            "the answer holds {} bytes of data, its header says {}",
            raw.len(),
            dn * 2 + sn
        ));
    }
    let depth = (flags & 1 != 0).then(|| {
        let (lo, hi) = raw[..dn * 2].split_at(dn);
        let mut d = Vec::with_capacity(dn);
        for i in 0..dn {
            let left = if i % ds == 0 { 0 } else { d[i - 1] };
            d.push((u16::from(lo[i]) | (u16::from(hi[i]) << 8)).wrapping_add(left));
        }
        (ds, d)
    });
    let seg = (flags & 2 != 0).then(|| (sw, sh, raw[dn * 2..].to_vec()));
    Ok(Reply {
        depth,
        seg,
        ms_decode: f(12),
        ms_depth: f(16),
        ms_seg: f(20),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let r = Reply {
            depth: Some((3, (0..9).map(|i| i * 1000).collect())),
            seg: Some((4, 2, vec![0, 1, 2, 3, 4, 5, 6, 18])),
            ms_decode: 1.5,
            ms_depth: 20.0,
            ms_seg: 7.25,
        };
        assert_eq!(decode(&encode(&r).unwrap()).unwrap(), r);
        let only_seg = Reply {
            seg: r.seg.clone(),
            ..Reply::default()
        };
        assert_eq!(decode(&encode(&only_seg).unwrap()).unwrap(), only_seg);
    }

    #[test]
    fn refuses_what_does_not_fit() {
        let r = Reply {
            depth: Some((2, vec![1, 2, 3])),
            ..Reply::default()
        };
        assert!(encode(&r).is_err());
        let mut b = encode(&Reply {
            depth: Some((2, vec![1, 2, 3, 4])),
            ..Reply::default()
        })
        .unwrap();
        assert!(decode(&b[..b.len() - 1]).is_err());
        b[4] = 9;
        assert!(decode(&b).unwrap_err().contains("format 9"));
        assert!(decode(b"nope").is_err());
    }

    #[test]
    fn a_smooth_map_is_smaller_and_wraps_correctly() {
        // a ramp that crosses the 8-bit and the 16-bit wrap of the difference coding, and a big flat part
        let side = 64;
        let d: Vec<u16> = (0..side * side)
            .map(|i| {
                if i % side < 40 {
                    ((i % side) * 700) as u16
                } else {
                    65535 - (i % 7) as u16
                }
            })
            .collect();
        let r = Reply {
            depth: Some((side, d)),
            seg: Some((16, 16, vec![3; 256])),
            ..Reply::default()
        };
        let b = encode(&r).unwrap();
        assert!(b.len() < side * side * 2 / 2, "{}", b.len());
        assert_eq!(decode(&b).unwrap(), r);
    }

    #[test]
    fn depth_units() {
        assert_eq!(quantise(1.0), 256);
        assert_eq!(quantise(-3.0), 0);
        assert_eq!(quantise(f32::NAN), 0);
        assert_eq!(quantise(1000.0), 65535);
        // a step of 1/256 m: the error of a depth is at most half of it
        for v in [0.3_f32, 7.77, 80.0] {
            assert!((f32::from(quantise(v)) / DEPTH_UNIT - v).abs() <= 0.5 / DEPTH_UNIT + 1e-6);
        }
    }
}
