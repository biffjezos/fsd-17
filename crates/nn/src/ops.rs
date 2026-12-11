//! The operators: what each one is (`Op`, with its attributes and constant parameters resolved), the shape it gives, and its CPU
//! evaluation. The CPU evaluation is the reference the WebGPU kernels are compared with, and it is also what folds the constant parts of a
//! graph (casts of weights, the arithmetic on shapes) when a network is loaded.
use crate::gemm::{for_chunks, pack_strided, sgemm};
use crate::tensor::{broadcast, strides, Data, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Un {
    Sqrt,
    Erf,
    Relu,
    Sigmoid,
}

/// An operator with everything but its data inputs fixed.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// inputs: x, w, [bias]
    Conv {
        group: usize,
        stride: [usize; 2],
        pad: [usize; 4],
        dil: [usize; 2],
    },
    /// inputs: x, w, [bias]; kernel equals stride, no padding (what the networks use)
    ConvTranspose {
        stride: [usize; 2],
    },
    /// inputs: a, b, [c]
    Gemm {
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    },
    MatMul,
    Transpose {
        perm: Vec<usize>,
    },
    /// the same values under a new shape (Reshape, Squeeze, Unsqueeze, a float Cast)
    Reshape {
        shape: Vec<usize>,
    },
    Concat {
        axis: usize,
    },
    Binary(Bin),
    Unary(Un),
    Softmax {
        axis: usize,
    },
    /// inputs: x, scale, [bias]; over the last axis
    LayerNorm {
        eps: f32,
    },
    ReduceMean {
        axes: Vec<usize>,
        keep: bool,
    },
    /// bilinear on NCHW to this height and width
    Resize {
        h: usize,
        w: usize,
        align_corners: bool,
    },
    /// per axis: start, end (already clamped), step
    Slice {
        ranges: Vec<(usize, usize, usize, usize)>,
    },
    /// a value known at load time (the shape of a tensor)
    Const(Tensor),
    /// integer inputs: data, indices (axis 0)
    Gather,
    CastInt,
}

fn ushape(t: &Tensor) -> &[usize] {
    &t.shape
}

/// The shape an operator gives for these input shapes.
pub fn out_shape(op: &Op, s: &[&[usize]]) -> Result<Vec<usize>, String> {
    Ok(match op {
        Op::Conv {
            stride, pad, dil, ..
        } => {
            let (x, w) = (s[0], s[1]);
            let oh = (x[2] + pad[0] + pad[2] - dil[0] * (w[2] - 1) - 1) / stride[0] + 1;
            let ow = (x[3] + pad[1] + pad[3] - dil[1] * (w[3] - 1) - 1) / stride[1] + 1;
            vec![x[0], w[0], oh, ow]
        }
        Op::ConvTranspose { stride } => {
            vec![s[0][0], s[1][1], s[0][2] * stride[0], s[0][3] * stride[1]]
        }
        Op::Gemm {
            trans_a, trans_b, ..
        } => {
            let m = if *trans_a { s[0][1] } else { s[0][0] };
            let n = if *trans_b { s[1][0] } else { s[1][1] };
            vec![m, n]
        }
        Op::MatMul => {
            let (a, b) = (s[0], s[1]);
            if a.len() < 2 || b.len() < 2 {
                return Err("MatMul needs at least two dimensions".into());
            }
            let mut batch = broadcast(&a[..a.len() - 2], &b[..b.len() - 2])?;
            batch.push(a[a.len() - 2]);
            batch.push(b[b.len() - 1]);
            batch
        }
        Op::Transpose { perm } => perm.iter().map(|&p| s[0][p]).collect(),
        Op::Reshape { shape } => shape.clone(),
        Op::Concat { axis } => {
            let mut o = s[0].to_vec();
            o[*axis] = s.iter().map(|x| x[*axis]).sum();
            o
        }
        Op::Binary(_) => broadcast(s[0], s[1])?,
        Op::Unary(_) | Op::Softmax { .. } | Op::LayerNorm { .. } => s[0].to_vec(),
        Op::ReduceMean { axes, keep } => s[0]
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| match (axes.contains(&i), keep) {
                (true, true) => Some(1),
                (true, false) => None,
                _ => Some(d),
            })
            .collect(),
        Op::Resize { h, w, .. } => vec![s[0][0], s[0][1], *h, *w],
        Op::Slice { ranges } => {
            let mut o = s[0].to_vec();
            for &(a, st, en, step) in ranges {
                o[a] = (en - st).div_ceil(step);
            }
            o
        }
        Op::Const(t) => t.shape.clone(),
        Op::Gather => {
            let mut o = s[1].to_vec();
            o.extend_from_slice(&s[0][1..]);
            o
        }
        Op::CastInt => s[0].to_vec(),
    })
}

/// Rough number of multiply-adds, to keep the work of one submission to the card bounded.
pub fn cost(op: &Op, s: &[&[usize]], out: &[usize]) -> f64 {
    let n: usize = out.iter().product();
    match op {
        Op::Conv { group, .. } => {
            n as f64 * (s[1][1] * s[1][2] * s[1][3]) as f64 * (*group as f64).min(1.0)
        }
        Op::ConvTranspose { .. } => n as f64 * s[1][0] as f64,
        Op::Gemm { trans_a, .. } => n as f64 * if *trans_a { s[0][0] } else { s[0][1] } as f64,
        Op::MatMul => n as f64 * s[0][s[0].len() - 1] as f64,
        _ => n as f64,
    }
}

fn unravel(mut i: usize, shape: &[usize], idx: &mut [usize]) {
    for k in (0..shape.len()).rev() {
        idx[k] = i % shape[k];
        i /= shape[k];
    }
}

/// Strides of an operand as seen from the broadcast output shape (0 where it is repeated).
pub fn bstrides(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let st = strides(shape);
    let off = out.len() - shape.len();
    (0..out.len())
        .map(|k| {
            if k < off || shape[k - off] == 1 {
                0
            } else {
                st[k - off]
            }
        })
        .collect()
}

pub fn erf(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26 would give 1.5e-7; this is the W. J. Cody style rational form of the numerical recipes erfc, 1.2e-7 everywhere
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_2
        + t * (1.000_023_7
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_204
                                + t * (1.488_515_9 + t * (-0.822_152_2 + t * 0.170_872_77))))))));
    let r = 1.0 - t * poly.exp();
    if x >= 0.0 {
        r
    } else {
        -r
    }
}

/// Elements per parallel task of a cheap element-wise loop.
const CHUNK: usize = 16384;

/// out = f(a, b) with broadcasting: rows of the output's last axis are walked with the two operands' strides (0 or 1 there).
fn bin_loop<F: Fn(f32, f32) -> f32 + Sync + Send>(
    out: &mut [f32],
    shape: &[usize],
    (x, sa): (&[f32], &[usize]),
    (y, sb): (&[f32], &[usize]),
    f: F,
) {
    let nd = shape.len();
    let len = shape[nd - 1];
    let (ia, ib) = (sa[nd - 1], sb[nd - 1]);
    let rows_per = (CHUNK / len.max(1)).max(1);
    for_chunks(out, rows_per * len, |t, dst| {
        let mut idx = vec![0usize; nd - 1];
        unravel(t * rows_per, &shape[..nd - 1], &mut idx);
        for row in dst.chunks_mut(len) {
            let oa: usize = idx.iter().zip(sa).map(|(i, s)| i * s).sum();
            let ob: usize = idx.iter().zip(sb).map(|(i, s)| i * s).sum();
            match (ia, ib) {
                (1, 1) => {
                    for ((o, &p), &q) in row.iter_mut().zip(&x[oa..oa + len]).zip(&y[ob..ob + len])
                    {
                        *o = f(p, q);
                    }
                }
                (1, _) => {
                    let q = y[ob];
                    for (o, &p) in row.iter_mut().zip(&x[oa..oa + len]) {
                        *o = f(p, q);
                    }
                }
                (_, 1) => {
                    let p = x[oa];
                    for (o, &q) in row.iter_mut().zip(&y[ob..ob + len]) {
                        *o = f(p, q);
                    }
                }
                _ => row.fill(f(x[oa], y[ob])),
            }
            // next row: count up the leading axes
            for k in (0..idx.len()).rev() {
                idx[k] += 1;
                if idx[k] < shape[k] {
                    break;
                }
                idx[k] = 0;
            }
        }
    });
}

fn float_binary(kind: Bin, a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let (x, y) = (a.f()?, b.f()?);
    let out = broadcast(&a.shape, &b.shape)?;
    let n: usize = out.iter().product();
    let mut data = vec![0.0f32; n];
    if n > 0 {
        let (sa, sb) = (bstrides(&a.shape, &out), bstrides(&b.shape, &out));
        let (xa, yb) = ((x, sa.as_slice()), (y, sb.as_slice()));
        // a rank-0 result has no axis to walk: treat it as one element
        let shape: Vec<usize> = if out.is_empty() { vec![1] } else { out.clone() };
        let (xa, yb) = if out.is_empty() {
            ((x, &[0usize][..]), (y, &[0usize][..]))
        } else {
            (xa, yb)
        };
        match kind {
            Bin::Add => bin_loop(&mut data, &shape, xa, yb, |p, q| p + q),
            Bin::Sub => bin_loop(&mut data, &shape, xa, yb, |p, q| p - q),
            Bin::Mul => bin_loop(&mut data, &shape, xa, yb, |p, q| p * q),
            Bin::Div => bin_loop(&mut data, &shape, xa, yb, |p, q| p / q),
            Bin::Pow => bin_loop(&mut data, &shape, xa, yb, |p, q| p.powf(q)),
        }
    }
    Ok(Tensor::float(out, data))
}

fn int_binary(kind: Bin, a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let (x, y) = (a.i()?, b.i()?);
    let out = broadcast(&a.shape, &b.shape)?;
    let (sa, sb) = (bstrides(&a.shape, &out), bstrides(&b.shape, &out));
    let n: usize = out.iter().product();
    let mut idx = vec![0; out.len()];
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        unravel(i, &out, &mut idx);
        let (ia, ib) = idx
            .iter()
            .enumerate()
            .fold((0, 0), |(p, q), (k, &v)| (p + v * sa[k], q + v * sb[k]));
        let (p, q) = (x[ia], y[ib]);
        data.push(match kind {
            Bin::Add => p + q,
            Bin::Sub => p - q,
            Bin::Mul => p * q,
            Bin::Div => p.checked_div(q).ok_or("integer division by zero")?,
            Bin::Pow => p.pow(q as u32),
        });
    }
    Ok(Tensor::int(out, data))
}

fn conv(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    group: usize,
    stride: [usize; 2],
    pad: [usize; 4],
    dil: [usize; 2],
) -> Result<Tensor, String> {
    let out_shape = out_shape(
        &Op::Conv {
            group,
            stride,
            pad,
            dil,
        },
        &[&x.shape, &w.shape],
    )?;
    let (xs, ws) = (&x.shape, &w.shape);
    let (n, cin, h, wd) = (xs[0], xs[1], xs[2], xs[3]);
    let (cout, cg, kh, kw) = (ws[0], ws[1], ws[2], ws[3]);
    let (oh, ow) = (out_shape[2], out_shape[3]);
    let (xd, wdat) = (x.f()?, w.f()?);
    let bias = bias.map(|b| b.f()).transpose()?;
    if group == 1 {
        return Ok(Tensor::float(
            out_shape,
            conv_gemm(
                xd,
                wdat,
                bias,
                [n, cin, h, wd],
                [cout, kh, kw],
                [oh, ow],
                stride,
                pad,
                dil,
            ),
        ));
    }
    // grouped (depthwise) convolution: one task per output plane
    let per_group_out = cout / group;
    let mut out = vec![0.0f32; n * cout * oh * ow];
    for_chunks(&mut out, oh * ow, |plane, dst| {
        let (b, oc) = (plane / cout, plane % cout);
        let g = oc / per_group_out;
        for oy in 0..oh {
            let row = &mut dst[oy * ow..(oy + 1) * ow];
            if let Some(bv) = bias {
                row.fill(bv[oc]);
            }
            for icg in 0..cg {
                let ic = g * cg + icg;
                for ky in 0..kh {
                    let iy = (oy * stride[0] + ky * dil[0]) as isize - pad[0] as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let src = &xd[((b * cin + ic) * h + iy as usize) * wd..][..wd];
                    for kx in 0..kw {
                        let wv = wdat[((oc * cg + icg) * kh + ky) * kw + kx];
                        let off = (kx * dil[1]) as isize - pad[1] as isize;
                        // the output columns whose input column is inside the picture
                        let lo = if off >= 0 {
                            0
                        } else {
                            ((-off) as usize).div_ceil(stride[1])
                        };
                        let hi = ow.min(
                            ((wd as isize - off + stride[1] as isize - 1) / stride[1] as isize)
                                .max(0) as usize,
                        );
                        if stride[1] == 1 && hi > lo {
                            let s0 = (lo as isize + off) as usize;
                            for (o, &sv) in row[lo..hi].iter_mut().zip(&src[s0..s0 + (hi - lo)]) {
                                *o += wv * sv;
                            }
                        } else {
                            for ox in lo..hi {
                                row[ox] += wv * src[((ox * stride[1]) as isize + off) as usize];
                            }
                        }
                    }
                }
            }
        }
    });
    Ok(Tensor::float(out_shape, out))
}

/// Ordinary convolution as a matrix product: the patches under every output pixel are one row (im2col, a band of image rows at a time so the
/// copy stays small), the weights are the right matrix.
#[allow(clippy::too_many_arguments)]
fn conv_gemm(
    xd: &[f32],
    wdat: &[f32],
    bias: Option<&[f32]>,
    [n, cin, h, wd]: [usize; 4],
    [cout, kh, kw]: [usize; 3],
    [oh, ow]: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 4],
    dil: [usize; 2],
) -> Vec<f32> {
    let k = cin * kh * kw;
    let packed = pack_strided(k, cout, wdat, 1, k);
    let band = (2_000_000 / (k * ow).max(1)).clamp(1, oh);
    let mut out = vec![0.0f32; n * cout * oh * ow];
    let mut col = vec![0.0f32; band * ow * k];
    let mut c = vec![0.0f32; band * ow * cout];
    for b in 0..n {
        for oy0 in (0..oh).step_by(band) {
            let px = band.min(oh - oy0) * ow;
            for_chunks(&mut col[..px * k], k, |pi, dst| {
                let (oy, ox) = (oy0 + pi / ow, pi % ow);
                let mut at = 0;
                for ic in 0..cin {
                    let plane = &xd[(b * cin + ic) * h * wd..][..h * wd];
                    for ky in 0..kh {
                        let iy = (oy * stride[0] + ky * dil[0]) as isize - pad[0] as isize;
                        for kx in 0..kw {
                            let ix = (ox * stride[1] + kx * dil[1]) as isize - pad[1] as isize;
                            dst[at] = if iy < 0 || iy >= h as isize || ix < 0 || ix >= wd as isize {
                                0.0
                            } else {
                                plane[iy as usize * wd + ix as usize]
                            };
                            at += 1;
                        }
                    }
                }
            });
            sgemm(px, cout, k, &col[..px * k], k, &packed, &mut c[..px * cout]);
            for oc in 0..cout {
                let dst = &mut out[(b * cout + oc) * oh * ow + oy0 * ow..][..px];
                let bv = bias.map_or(0.0, |v| v[oc]);
                for (pi, o) in dst.iter_mut().enumerate() {
                    *o = c[pi * cout + oc] + bv;
                }
            }
        }
    }
    out
}

fn conv_transpose(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    st: [usize; 2],
) -> Result<Tensor, String> {
    let shape = out_shape(&Op::ConvTranspose { stride: st }, &[&x.shape, &w.shape])?;
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (cout, kh, kw) = (w.shape[1], w.shape[2], w.shape[3]);
    if kh != st[0] || kw != st[1] {
        return Err("ConvTranspose is supported with kernel equal to stride".into());
    }
    let (oh, ow) = (h * st[0], wd * st[1]);
    let (xd, wdat) = (x.f()?, w.f()?);
    let bias = bias.map(|b| b.f()).transpose()?;
    let mut out = vec![0.0f32; n * cout * oh * ow];
    for b in 0..n {
        for oc in 0..cout {
            for y in 0..h {
                for xx in 0..wd {
                    let mut acc = vec![bias.map_or(0.0, |bv| bv[oc]); kh * kw];
                    for ic in 0..cin {
                        let v = xd[((b * cin + ic) * h + y) * wd + xx];
                        let wk = &wdat[((ic * cout + oc) * kh) * kw..][..kh * kw];
                        for (a, &wv) in acc.iter_mut().zip(wk) {
                            *a += v * wv;
                        }
                    }
                    for ky in 0..kh {
                        for kx in 0..kw {
                            out[((b * cout + oc) * oh + y * kh + ky) * ow + xx * kw + kx] =
                                acc[ky * kw + kx];
                        }
                    }
                }
            }
        }
    }
    Ok(Tensor::float(shape, out))
}

fn transpose(x: &Tensor, perm: &[usize]) -> Result<Tensor, String> {
    let shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let st = strides(&x.shape);
    let pst: Vec<usize> = perm.iter().map(|&p| st[p]).collect();
    Ok(match &x.data {
        Data::F(v) => Tensor::float(shape.clone(), permute(v, &shape, &pst)),
        Data::I(v) => Tensor::int(shape.clone(), permute(v, &shape, &pst)),
    })
}

/// out[i0, i1, ...] = src[sum(ik * pst[k])]. Rows along the last output axis are copied when they are contiguous in the source; when
/// the last two axes are swapped the plane is moved in small tiles so both sides stay in cache.
fn permute<T: Copy + Default + Send + Sync>(src: &[T], shape: &[usize], pst: &[usize]) -> Vec<T> {
    let n: usize = shape.iter().product();
    let mut out = vec![T::default(); n];
    let nd = shape.len();
    if n == 0 || nd == 0 {
        if n == 1 {
            out[0] = src[0];
        }
        return out;
    }
    let cols = shape[nd - 1];
    if nd >= 2 && pst[nd - 1] != 1 && pst[nd - 2] == 1 {
        const TILE: usize = 16;
        let (rows, sc) = (shape[nd - 2], pst[nd - 1]);
        for_chunks(&mut out, rows * cols, |plane, dst| {
            let mut idx = vec![0usize; nd - 2];
            unravel(plane, &shape[..nd - 2], &mut idx);
            let base: usize = idx.iter().zip(pst).map(|(i, s)| i * s).sum();
            for r0 in (0..rows).step_by(TILE) {
                for c0 in (0..cols).step_by(TILE) {
                    for c in c0..(c0 + TILE).min(cols) {
                        for r in r0..(r0 + TILE).min(rows) {
                            dst[r * cols + c] = src[base + r + c * sc];
                        }
                    }
                }
            }
        });
        return out;
    }
    let rows_per = (CHUNK / cols.max(1)).max(1);
    let sc = pst[nd - 1];
    for_chunks(&mut out, rows_per * cols, |t, dst| {
        let mut idx = vec![0usize; nd - 1];
        unravel(t * rows_per, &shape[..nd - 1], &mut idx);
        for row in dst.chunks_mut(cols) {
            let base: usize = idx.iter().zip(pst).map(|(i, s)| i * s).sum();
            if sc == 1 {
                row.copy_from_slice(&src[base..base + cols]);
            } else {
                for (c, o) in row.iter_mut().enumerate() {
                    *o = src[base + c * sc];
                }
            }
            for k in (0..idx.len()).rev() {
                idx[k] += 1;
                if idx[k] < shape[k] {
                    break;
                }
                idx[k] = 0;
            }
        }
    });
    out
}

fn concat(ins: &[&Tensor], axis: usize) -> Result<Tensor, String> {
    let shape = out_shape(
        &Op::Concat { axis },
        &ins.iter().map(|t| ushape(t)).collect::<Vec<_>>(),
    )?;
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    macro_rules! go {
        ($get:ident, $mk:ident) => {{
            let mut out = Vec::with_capacity(shape.iter().product());
            for o in 0..outer {
                for t in ins {
                    let block = t.shape[axis] * inner;
                    out.extend_from_slice(&t.$get()?[o * block..(o + 1) * block]);
                }
            }
            Tensor::$mk(shape, out)
        }};
    }
    Ok(if ins[0].is_float() {
        go!(f, float)
    } else {
        go!(i, int)
    })
}

fn slice(x: &Tensor, ranges: &[(usize, usize, usize, usize)]) -> Result<Tensor, String> {
    let shape = out_shape(
        &Op::Slice {
            ranges: ranges.to_vec(),
        },
        &[&x.shape],
    )?;
    let st = strides(&x.shape);
    let n: usize = shape.iter().product();
    let mut idx = vec![0; shape.len()];
    let mut origin = vec![(0usize, 1usize); shape.len()];
    for &(a, s, _, step) in ranges {
        origin[a] = (s, step);
    }
    let at = |i: usize, idx: &mut [usize]| {
        unravel(i, &shape, idx);
        idx.iter()
            .enumerate()
            .map(|(k, &v)| (origin[k].0 + v * origin[k].1) * st[k])
            .sum::<usize>()
    };
    Ok(match &x.data {
        Data::F(v) => Tensor::float(shape.clone(), (0..n).map(|i| v[at(i, &mut idx)]).collect()),
        Data::I(v) => Tensor::int(shape.clone(), (0..n).map(|i| v[at(i, &mut idx)]).collect()),
    })
}

fn resize(x: &Tensor, h: usize, w: usize, align: bool) -> Result<Tensor, String> {
    let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let xd = x.f()?;
    let src = |o: usize, osz: usize, isz: usize| -> f32 {
        if align {
            if osz == 1 {
                0.0
            } else {
                o as f32 * (isz - 1) as f32 / (osz - 1) as f32
            }
        } else {
            ((o as f32 + 0.5) * isz as f32 / osz as f32 - 0.5).max(0.0)
        }
    };
    // per output column and row: the two source indices and the weight of the second
    let axis = |osz: usize, isz: usize| -> Vec<(usize, usize, f32)> {
        (0..osz)
            .map(|o| {
                let s = src(o, osz, isz);
                let i0 = (s.floor() as usize).min(isz - 1);
                (i0, (i0 + 1).min(isz - 1), s - s.floor())
            })
            .collect()
    };
    let (cols, rows) = (axis(w, iw), axis(h, ih));
    let mut out = vec![0.0f32; n * c * h * w];
    for_chunks(&mut out, h * w, |p, dst| {
        let plane = &xd[p * ih * iw..(p + 1) * ih * iw];
        for (oy, &(y0, y1, fy)) in rows.iter().enumerate() {
            let (r0, r1) = (
                &plane[y0 * iw..(y0 + 1) * iw],
                &plane[y1 * iw..(y1 + 1) * iw],
            );
            for (o, &(x0, x1, fx)) in dst[oy * w..(oy + 1) * w].iter_mut().zip(&cols) {
                let top = r0[x0] * (1.0 - fx) + r0[x1] * fx;
                let bot = r1[x0] * (1.0 - fx) + r1[x1] * fx;
                *o = top * (1.0 - fy) + bot * fy;
            }
        }
    });
    Ok(Tensor::float(vec![n, c, h, w], out))
}

/// Evaluates an operator on the CPU.
pub fn eval(op: &Op, ins: &[&Tensor]) -> Result<Tensor, String> {
    Ok(match op {
        Op::Conv {
            group,
            stride,
            pad,
            dil,
        } => conv(
            ins[0],
            ins[1],
            ins.get(2).copied(),
            *group,
            *stride,
            *pad,
            *dil,
        )?,
        Op::ConvTranspose { stride } => {
            conv_transpose(ins[0], ins[1], ins.get(2).copied(), *stride)?
        }
        Op::Gemm {
            trans_a,
            trans_b,
            alpha,
            beta,
        } => {
            let shape = out_shape(op, &[&ins[0].shape, &ins[1].shape])?;
            let (m, n) = (shape[0], shape[1]);
            let k = if *trans_a {
                ins[0].shape[0]
            } else {
                ins[0].shape[1]
            };
            let a = if *trans_a {
                transpose(ins[0], &[1, 0])?
            } else {
                ins[0].clone()
            };
            let bd = ins[1].f()?;
            let packed = if *trans_b {
                pack_strided(k, n, bd, 1, k)
            } else {
                pack_strided(k, n, bd, n, 1)
            };
            let mut c = vec![0.0f32; m * n];
            sgemm(m, n, k, a.f()?, k, &packed, &mut c);
            for v in c.iter_mut() {
                *v *= alpha;
            }
            if let Some(bias) = ins.get(2) {
                let bd = bias.f()?;
                for i in 0..m {
                    for j in 0..n {
                        let add = if bias.len() == 1 {
                            bd[0]
                        } else if bias.len() == n {
                            bd[j]
                        } else {
                            bd[i * n + j]
                        };
                        c[i * n + j] += beta * add;
                    }
                }
            }
            Tensor::float(shape, c)
        }
        Op::MatMul => {
            let (a, b) = (ins[0], ins[1]);
            let shape = out_shape(op, &[&a.shape, &b.shape])?;
            let (m, k, n) = (
                a.shape[a.shape.len() - 2],
                a.shape[a.shape.len() - 1],
                b.shape[b.shape.len() - 1],
            );
            let batch = &shape[..shape.len() - 2];
            let nb: usize = batch.iter().product();
            let (ab, bb) = (&a.shape[..a.shape.len() - 2], &b.shape[..b.shape.len() - 2]);
            let (sa, sb) = (bstrides(ab, batch), bstrides(bb, batch));
            let (mut out, mut idx) = (vec![0.0f32; nb * m * n], vec![0; batch.len()]);
            for i in 0..nb {
                unravel(i, batch, &mut idx);
                let (ia, ib) = idx
                    .iter()
                    .enumerate()
                    .fold((0, 0), |(p, q), (d, &v)| (p + v * sa[d], q + v * sb[d]));
                let packed = pack_strided(k, n, &b.f()?[ib * k * n..(ib + 1) * k * n], n, 1);
                sgemm(
                    m,
                    n,
                    k,
                    &a.f()?[ia * m * k..(ia + 1) * m * k],
                    k,
                    &packed,
                    &mut out[i * m * n..(i + 1) * m * n],
                );
            }
            Tensor::float(shape, out)
        }
        Op::Transpose { perm } => transpose(ins[0], perm)?,
        Op::Reshape { shape } => ins[0].reshaped(shape.clone()),
        Op::Concat { axis } => concat(ins, *axis)?,
        Op::Binary(kind) => {
            if ins[0].is_float() && ins[1].is_float() {
                float_binary(*kind, ins[0], ins[1])?
            } else if !ins[0].is_float() && !ins[1].is_float() {
                int_binary(*kind, ins[0], ins[1])?
            } else {
                return Err("an operator got a float and an integer".into());
            }
        }
        Op::Unary(kind) => {
            let f: fn(f32) -> f32 = match kind {
                Un::Sqrt => f32::sqrt,
                Un::Erf => erf,
                Un::Relu => |v| v.max(0.0),
                Un::Sigmoid => |v| 1.0 / (1.0 + (-v).exp()),
            };
            let x = ins[0].f()?;
            let mut out = vec![0.0f32; x.len()];
            for_chunks(&mut out, CHUNK, |t, dst| {
                for (o, &v) in dst.iter_mut().zip(&x[t * CHUNK..]) {
                    *o = f(v);
                }
            });
            Tensor::float(ins[0].shape.clone(), out)
        }
        Op::Softmax { axis } => {
            let x = ins[0];
            let len = x.shape[*axis];
            let inner: usize = x.shape[axis + 1..].iter().product();
            let mut out = x.f()?.to_vec();
            if inner == 1 {
                for_chunks(&mut out, len * (CHUNK / len.max(1)).max(1), |_, block| {
                    for row in block.chunks_mut(len) {
                        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let mut s = 0.0;
                        for v in row.iter_mut() {
                            *v = (*v - m).exp();
                            s += *v;
                        }
                        for v in row.iter_mut() {
                            *v /= s;
                        }
                    }
                });
            } else {
                let outer: usize = x.shape[..*axis].iter().product();
                for o in 0..outer {
                    for i in 0..inner {
                        let at = |j: usize| (o * len + j) * inner + i;
                        let m = (0..len)
                            .map(|j| out[at(j)])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let mut s = 0.0;
                        for j in 0..len {
                            let e = (out[at(j)] - m).exp();
                            out[at(j)] = e;
                            s += e;
                        }
                        for j in 0..len {
                            out[at(j)] /= s;
                        }
                    }
                }
            }
            Tensor::float(x.shape.clone(), out)
        }
        Op::LayerNorm { eps } => {
            let x = ins[0];
            let d = *x.shape.last().ok_or("LayerNorm of a scalar")?;
            let (scale, bias) = (ins[1].f()?, ins.get(2).map(|b| b.f()).transpose()?);
            let mut out = x.f()?.to_vec();
            for_chunks(&mut out, d * (CHUNK / d.max(1)).max(1), |_, block| {
                for row in block.chunks_mut(d) {
                    let mean = row.iter().sum::<f32>() / d as f32;
                    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                    let inv = 1.0 / (var + eps).sqrt();
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = (*v - mean) * inv * scale[j] + bias.map_or(0.0, |b| b[j]);
                    }
                }
            });
            Tensor::float(x.shape.clone(), out)
        }
        Op::ReduceMean { axes, keep } => {
            let x = ins[0];
            let shape = out_shape(op, &[&x.shape])?;
            let _ = keep;
            let xd = x.f()?;
            if axes.as_slice() == [x.shape.len() - 1] {
                // the common case, the last axis: one contiguous row per output value
                let d = x.shape[x.shape.len() - 1];
                let mut out = vec![0.0f32; xd.len() / d.max(1)];
                for_chunks(&mut out, CHUNK, |t, dst| {
                    for (k, o) in dst.iter_mut().enumerate() {
                        let row = &xd[(t * CHUNK + k) * d..(t * CHUNK + k + 1) * d];
                        *o = row.iter().sum::<f32>() / d as f32;
                    }
                });
                return Ok(Tensor::float(shape, out));
            }
            let kept: Vec<usize> = x
                .shape
                .iter()
                .enumerate()
                .map(|(i, &d)| if axes.contains(&i) { 1 } else { d })
                .collect();
            let count: usize = axes.iter().map(|&a| x.shape[a]).product();
            let so = bstrides(&kept, &x.shape);
            let mut out = vec![0.0f32; kept.iter().product()];
            let mut idx = vec![0; x.shape.len()];
            for (i, &v) in xd.iter().enumerate() {
                unravel(i, &x.shape, &mut idx);
                out[idx.iter().zip(&so).map(|(a, b)| a * b).sum::<usize>()] += v;
            }
            for v in out.iter_mut() {
                *v /= count as f32;
            }
            Tensor::float(shape, out)
        }
        Op::Resize {
            h,
            w,
            align_corners,
        } => resize(ins[0], *h, *w, *align_corners)?,
        Op::Slice { ranges } => slice(ins[0], ranges)?,
        Op::Const(t) => t.clone(),
        Op::Gather => {
            let (data, idx) = (ins[0].i()?, ins[1].i()?);
            let inner: usize = ins[0].shape[1..].iter().product();
            let rows = ins[0].shape[0] as i64;
            let mut out = Vec::new();
            for &i in idx {
                let r = if i < 0 { i + rows } else { i } as usize;
                out.extend_from_slice(&data[r * inner..(r + 1) * inner]);
            }
            Tensor::int(out_shape(op, &[&ins[0].shape, &ins[1].shape])?, out)
        }
        Op::CastInt => match &ins[0].data {
            Data::F(v) => Tensor::int(ins[0].shape.clone(), v.iter().map(|&x| x as i64).collect()),
            Data::I(_) => ins[0].clone(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(shape: &[usize], v: &[f32]) -> Tensor {
        Tensor::float(shape.to_vec(), v.to_vec())
    }

    #[test]
    fn erf_is_accurate() {
        for (x, want) in [
            (0.0f32, 0.0f32),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (2.0, 0.995_322_3),
            (-1.0, -0.842_700_8),
        ] {
            assert!(
                (erf(x) - want).abs() < 2e-7,
                "erf({x}) = {} want {want}",
                erf(x)
            );
        }
    }

    #[test]
    fn conv_matches_a_hand_computation() {
        let x = f(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]);
        let w = f(&[1, 1, 3, 3], &[0., 0., 0., 0., 1., 0., 0., 0., 0.]);
        let op = Op::Conv {
            group: 1,
            stride: [1, 1],
            pad: [1, 1, 1, 1],
            dil: [1, 1],
        };
        assert_eq!(eval(&op, &[&x, &w]).unwrap().f().unwrap(), x.f().unwrap());
        // stride 2, sum kernel: every output window sees 4 of the 9 pixels
        let w = f(&[1, 1, 3, 3], &[1.; 9]);
        let op = Op::Conv {
            group: 1,
            stride: [2, 2],
            pad: [1, 1, 1, 1],
            dil: [1, 1],
        };
        let y = eval(&op, &[&x, &w]).unwrap();
        assert_eq!(y.shape, vec![1, 1, 2, 2]);
        assert_eq!(y.f().unwrap(), &[12., 16., 24., 28.]);
    }

    #[test]
    fn depthwise_conv_keeps_channels_apart() {
        let x = f(&[1, 2, 1, 1], &[2., 3.]);
        let w = f(&[2, 1, 1, 1], &[10., 100.]);
        let op = Op::Conv {
            group: 2,
            stride: [1, 1],
            pad: [0; 4],
            dil: [1, 1],
        };
        assert_eq!(eval(&op, &[&x, &w]).unwrap().f().unwrap(), &[20., 300.]);
    }

    #[test]
    fn matmul_broadcasts_the_batch() {
        let a = f(&[2, 1, 2], &[1., 2., 3., 4.]);
        let b = f(&[2, 1], &[10., 100.]);
        let y = eval(&Op::MatMul, &[&a, &b]).unwrap();
        assert_eq!(y.shape, vec![2, 1, 1]);
        assert_eq!(y.f().unwrap(), &[210., 430.]);
    }

    #[test]
    fn transpose_slice_concat() {
        let x = f(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        assert_eq!(
            eval(&Op::Transpose { perm: vec![1, 0] }, &[&x])
                .unwrap()
                .f()
                .unwrap(),
            &[1., 4., 2., 5., 3., 6.]
        );
        let s = eval(
            &Op::Slice {
                ranges: vec![(1, 1, 3, 1)],
            },
            &[&x],
        )
        .unwrap();
        assert_eq!(
            (s.shape.clone(), s.f().unwrap().to_vec()),
            (vec![2, 2], vec![2., 3., 5., 6.])
        );
        let c = eval(&Op::Concat { axis: 1 }, &[&x, &x]).unwrap();
        assert_eq!(
            c.f().unwrap(),
            &[1., 2., 3., 1., 2., 3., 4., 5., 6., 4., 5., 6.]
        );
    }

    #[test]
    fn softmax_layernorm_reduce() {
        let x = f(&[1, 3], &[1., 2., 3.]);
        let s = eval(&Op::Softmax { axis: 1 }, &[&x]).unwrap();
        assert!((s.f().unwrap().iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let ln = eval(
            &Op::LayerNorm { eps: 1e-6 },
            &[&x, &f(&[3], &[1.; 3]), &f(&[3], &[0.; 3])],
        )
        .unwrap();
        assert!(ln.f().unwrap().iter().sum::<f32>().abs() < 1e-5);
        let r = eval(
            &Op::ReduceMean {
                axes: vec![1],
                keep: true,
            },
            &[&x],
        )
        .unwrap();
        assert_eq!(
            (r.shape.clone(), r.f().unwrap().to_vec()),
            (vec![1, 1], vec![2.0])
        );
    }

    #[test]
    fn resize_align_corners_keeps_the_corners() {
        let x = f(&[1, 1, 2, 2], &[0., 1., 2., 3.]);
        let y = eval(
            &Op::Resize {
                h: 3,
                w: 3,
                align_corners: true,
            },
            &[&x],
        )
        .unwrap();
        assert_eq!(y.f().unwrap(), &[0., 0.5, 1., 1., 1.5, 2., 2., 2.5, 3.]);
    }

    #[test]
    fn conv_transpose_spreads_each_pixel() {
        let x = f(&[1, 1, 1, 2], &[1., 2.]);
        let w = f(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let y = eval(&Op::ConvTranspose { stride: [2, 2] }, &[&x, &w]).unwrap();
        assert_eq!(y.shape, vec![1, 1, 2, 4]);
        assert_eq!(y.f().unwrap(), &[1., 2., 2., 4., 3., 4., 6., 8.]);
    }
}
