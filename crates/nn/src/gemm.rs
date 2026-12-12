//! The matrix product every heavy operator ends in (linear layers, attention, 1x1 and im2col convolutions), written so the compiler
//! vectorises it (4 rows x 8 columns of accumulators, the right matrix packed into panels), and cut into row blocks that run on the
//! thread pool when the `rayon` feature is on.

/// Rows and columns of the accumulator block.
const MR: usize = 6;
const NR: usize = 8;
/// Rows of C one task works on (the packed panels are reused over all of them).
const ROWS_PER_TASK: usize = 32;

/// Runs `f(chunk_index, chunk)` over `chunk`-sized pieces of `data`, in parallel with the `rayon` feature.
pub fn for_chunks<T: Send>(
    data: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, c)| f(i, c));
    }
    #[cfg(not(feature = "rayon"))]
    {
        for (i, c) in data.chunks_mut(chunk).enumerate() {
            f(i, c);
        }
    }
}

/// The right matrix as panels of NR columns: panel j holds `k` rows of NR values (the last panel is padded with zeros).
/// `b(p, j)` is the element of row p, column j.
pub fn pack_b(k: usize, n: usize, b: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let panels = n.div_ceil(NR);
    let mut out = vec![0.0f32; panels * k * NR];
    for jp in 0..panels {
        let dst = &mut out[jp * k * NR..(jp + 1) * k * NR];
        for p in 0..k {
            for l in 0..NR.min(n - jp * NR) {
                dst[p * NR + l] = b(p, jp * NR + l);
            }
        }
    }
    out
}

/// Packs from a row-major matrix with the given element strides.
pub fn pack_strided(k: usize, n: usize, b: &[f32], sk: usize, sn: usize) -> Vec<f32> {
    if sn == 1 {
        // contiguous columns: copy whole runs
        let panels = n.div_ceil(NR);
        let mut out = vec![0.0f32; panels * k * NR];
        for jp in 0..panels {
            let w = NR.min(n - jp * NR);
            let dst = &mut out[jp * k * NR..(jp + 1) * k * NR];
            for p in 0..k {
                dst[p * NR..p * NR + w].copy_from_slice(&b[p * sk + jp * NR..p * sk + jp * NR + w]);
            }
        }
        out
    } else {
        pack_b(k, n, |p, j| b[p * sk + j * sn])
    }
}

/// M rows of A times one packed panel: the M x NR block of the product.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn kernel<const M: usize>(a: [&[f32]; M], panel: &[f32], k: usize) -> [[f32; NR]; M] {
    use core::arch::wasm32::*;
    assert!(panel.len() >= k * NR && a.iter().all(|r| r.len() >= k));
    let mut lo = [f32x4_splat(0.0); M];
    let mut hi = [f32x4_splat(0.0); M];
    for p in 0..k {
        // SAFETY: panel holds k rows of NR = 8 floats and every row of `a` k floats (asserted above), p < k
        let (b0, b1) = unsafe {
            (
                v128_load(panel.as_ptr().add(p * NR) as *const v128),
                v128_load(panel.as_ptr().add(p * NR + 4) as *const v128),
            )
        };
        for r in 0..M {
            // SAFETY: as above
            let av = f32x4_splat(unsafe { *a[r].get_unchecked(p) });
            // with relaxed SIMD one fused multiply-add replaces the multiply and the add (a hardware FMA where the CPU has one)
            #[cfg(target_feature = "relaxed-simd")]
            {
                lo[r] = f32x4_relaxed_madd(av, b0, lo[r]);
                hi[r] = f32x4_relaxed_madd(av, b1, hi[r]);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                lo[r] = f32x4_add(lo[r], f32x4_mul(av, b0));
                hi[r] = f32x4_add(hi[r], f32x4_mul(av, b1));
            }
        }
    }
    let mut out = [[0.0f32; NR]; M];
    for r in 0..M {
        // SAFETY: out[r] is 8 floats
        unsafe {
            v128_store(out[r].as_mut_ptr() as *mut v128, lo[r]);
            v128_store(out[r].as_mut_ptr().add(4) as *mut v128, hi[r]);
        }
    }
    out
}

/// The same in portable Rust (the compiler vectorises it).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn kernel<const M: usize>(a: [&[f32]; M], panel: &[f32], k: usize) -> [[f32; NR]; M] {
    let mut acc = [[0.0f32; NR]; M];
    for p in 0..k {
        let bp = &panel[p * NR..p * NR + NR];
        for r in 0..M {
            let av = a[r][p];
            for l in 0..NR {
                acc[r][l] += av * bp[l];
            }
        }
    }
    acc
}

/// c[m, n] = a[m, k] * B (+ nothing: C is overwritten), `a` row-major with row stride `lda`, B packed by `pack_b`, `c` row stride `n`.
pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], lda: usize, packed: &[f32], c: &mut [f32]) {
    if m == 0 || n == 0 {
        return;
    }
    for_chunks(c, ROWS_PER_TASK * n, |t, c_rows| {
        let r0 = t * ROWS_PER_TASK;
        let rows = c_rows.len() / n;
        let panels = n.div_ceil(NR);
        for jp in 0..panels {
            let panel = &packed[jp * k * NR..(jp + 1) * k * NR];
            let w = NR.min(n - jp * NR);
            let mut i = 0;
            while i + MR <= rows {
                let arows: [&[f32]; MR] =
                    std::array::from_fn(|r| &a[(r0 + i + r) * lda..(r0 + i + r) * lda + k]);
                let acc = kernel::<MR>(arows, panel, k);
                for r in 0..MR {
                    c_rows[(i + r) * n + jp * NR..(i + r) * n + jp * NR + w]
                        .copy_from_slice(&acc[r][..w]);
                }
                i += MR;
            }
            while i < rows {
                let arow = [&a[(r0 + i) * lda..(r0 + i) * lda + k]];
                let acc = kernel::<1>(arow, panel, k);
                c_rows[i * n + jp * NR..i * n + jp * NR + w].copy_from_slice(&acc[0][..w]);
                i += 1;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_naive_product_for_awkward_sizes() {
        for &(m, n, k) in &[(1, 1, 1), (3, 5, 7), (4, 8, 16), (37, 21, 13), (70, 9, 33)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
                .collect();
            let packed = pack_strided(k, n, &b, n, 1);
            let mut c = vec![0.0; m * n];
            sgemm(m, n, k, &a, k, &packed, &mut c);
            for i in 0..m {
                for j in 0..n {
                    let want: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                    assert!(
                        (c[i * n + j] - want).abs() < 1e-4,
                        "{m}x{n}x{k} at {i},{j}: {} vs {want}",
                        c[i * n + j]
                    );
                }
            }
        }
    }

    #[test]
    fn packing_with_strides_reads_the_transpose() {
        // B given as [n, k] (stride k per column) is the same product as the packed transpose
        let (k, n) = (3, 2);
        let bt = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // columns 0 = (1,2,3), 1 = (4,5,6)
        let a = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut c = vec![0.0; 4];
        sgemm(2, n, k, &a, k, &pack_strided(k, n, &bt, 1, k), &mut c);
        assert_eq!(c, vec![1.0, 4.0, 2.0, 5.0]);
    }
}
