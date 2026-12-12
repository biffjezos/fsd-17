//! Area-averaging resize. A plain bilinear resize by 3x or more skips pixels and aliases; the depth network then
//! reads a different picture depending on the working resolution (measured: 5 % in median depth).

/// Weights of the source samples for each of `out` output samples along an axis of `n` source samples:
/// the output sample covers `n/out` source samples (at least one), centred where the output pixel centre falls.
fn axis(n: usize, out: usize) -> Vec<(usize, Vec<f32>)> {
    let r = n as f32 / out as f32;
    let hw = (r / 2.0).max(0.5);
    (0..out)
        .map(|i| {
            let c = (i as f32 + 0.5) * r;
            let (lo, hi) = ((c - hw).max(0.0), (c + hw).min(n as f32));
            let j0 = lo.floor() as usize;
            let j1 = (hi.ceil() as usize).min(n);
            let mut w: Vec<f32> = (j0..j1)
                .map(|j| ((j as f32 + 1.0).min(hi) - (j as f32).max(lo)).max(0.0))
                .collect();
            let s: f32 = w.iter().sum();
            for x in w.iter_mut() {
                *x /= s;
            }
            (j0, w)
        })
        .collect()
}

/// RGBA bytes `w`x`h` -> planar RGB `ow`x`oh`, values 0..1 (channel 0 plane first).
pub fn rgba_to_planar_area(w: usize, h: usize, rgba: &[u8], ow: usize, oh: usize) -> Vec<f32> {
    let (ax, ay) = (axis(w, ow), axis(h, oh));
    let mut out = vec![0f32; 3 * ow * oh];
    // horizontal pass: h rows x ow columns x 3
    let mut tmp = vec![0f32; h * ow * 3];
    for y in 0..h {
        for (x, (j0, ws)) in ax.iter().enumerate() {
            for c in 0..3 {
                let mut s = 0.0;
                for (k, wt) in ws.iter().enumerate() {
                    s += wt * rgba[(y * w + j0 + k) * 4 + c] as f32;
                }
                tmp[(y * ow + x) * 3 + c] = s;
            }
        }
    }
    for (y, (j0, ws)) in ay.iter().enumerate() {
        for x in 0..ow {
            for c in 0..3 {
                let mut s = 0.0;
                for (k, wt) in ws.iter().enumerate() {
                    s += wt * tmp[((j0 + k) * ow + x) * 3 + c];
                }
                out[c * ow * oh + y * ow + x] = s / 255.0;
            }
        }
    }
    out
}

/// ImageNet mean and standard deviation of the depth and segmentation networks' input channels.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// RGBA bytes -> the input of a network: `ow` x `oh`, area-averaged, planar RGB, ImageNet-normalised. The compute server uses this, so
/// its input equals what the page builds for its own networks.
pub fn imagenet_planar(w: usize, h: usize, rgba: &[u8], ow: usize, oh: usize) -> Vec<f32> {
    let mut out = rgba_to_planar_area(w, h, rgba, ow, oh);
    for c in 0..3 {
        for v in &mut out[c * ow * oh..(c + 1) * ow * oh] {
            *v = (*v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    out
}

/// Interleaved RGB bytes that are already the network's input size -> its input (planar, ImageNet-normalised, no resizing). The server
/// uses this for a decoded `fsdp` picture.
pub fn imagenet_from_rgb8(w: usize, h: usize, rgb: &[u8]) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0f32; 3 * n];
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * n + i] = (f32::from(p[c]) / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    out
}

/// The inverse for the page: a normalised planar input -> interleaved RGB bytes (rounded, clamped).
pub fn rgb8_from_imagenet(w: usize, h: usize, input: &[f32]) -> Vec<u8> {
    let n = w * h;
    let mut out = vec![0u8; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            let v = (input[c * n + i] * IMAGENET_STD[c] + IMAGENET_MEAN[c]) * 255.0;
            out[i * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut d = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = f(x, y);
                d[(y * w + x) * 4..(y * w + x) * 4 + 3].copy_from_slice(&[v, v, v]);
            }
        }
        d
    }

    #[test]
    fn constant_stays_constant() {
        let o = rgba_to_planar_area(37, 23, &rgba(37, 23, |_, _| 100), 10, 7);
        assert!(o.iter().all(|v| (v - 100.0 / 255.0).abs() < 1e-5));
    }

    #[test]
    fn fine_checker_averages_to_the_middle() {
        // a 1-pixel checker scaled down 4x: bilinear skipping would give 0 or 1, area averaging 0.5
        let o = rgba_to_planar_area(
            64,
            64,
            &rgba(64, 64, |x, y| if (x + y) % 2 == 0 { 255 } else { 0 }),
            16,
            16,
        );
        assert!(o.iter().all(|v| (v - 0.5).abs() < 1e-4), "{:?}", &o[..4]);
    }

    #[test]
    fn same_picture_at_two_resolutions_gives_the_same_input() {
        // one smooth picture (a ramp in x and y) rendered at 200x100 and at 400x200, both reduced to 20x10
        let ramp = |w: usize, h: usize| {
            rgba(w, h, move |x, y| {
                (x as f32 / w as f32 * 255.0 * 0.7 + y as f32 / h as f32 * 255.0 * 0.3) as u8
            })
        };
        let a = rgba_to_planar_area(200, 100, &ramp(200, 100), 20, 10);
        let b = rgba_to_planar_area(400, 200, &ramp(400, 200), 20, 10);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn bytes_to_input_and_back() {
        let rgb: Vec<u8> = (0..12 * 3).map(|i| (i * 7 % 256) as u8).collect();
        let input = imagenet_from_rgb8(4, 3, &rgb);
        assert_eq!(rgb8_from_imagenet(4, 3, &input), rgb);
        // the same numbers as the resize path gives for a picture that needs no resizing
        let rgba: Vec<u8> = rgb
            .chunks(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
        let a = imagenet_planar(4, 3, &rgba, 4, 3);
        assert!(a.iter().zip(&input).all(|(x, y)| (x - y).abs() < 1e-5));
    }

    #[test]
    fn upscaling_works() {
        let o = rgba_to_planar_area(4, 4, &rgba(4, 4, |x, _| (x * 80) as u8), 9, 9);
        assert!(o.iter().all(|v| (0.0..=1.0).contains(v)));
    }
}
