//! The room's dominant axes (walls meet at 90°) from a set of plane normals, used by `flatten`.

type V = [f64; 3];

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V) -> V {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Three orthogonal axes that explain the most plane points, or None with fewer than two usable planes.
pub(crate) fn manhattan_axes(planes: &[(V, usize)]) -> Option<[V; 3]> {
    let mut best: Option<(f64, [V; 3])> = None;
    for (i, (ni, _)) in planes.iter().enumerate() {
        for (nj, _) in planes.iter().skip(i + 1) {
            if dot(*ni, *nj).abs() > 0.3 {
                continue;
            }
            let a = *ni;
            let b = unit([
                nj[0] - dot(*nj, a) * a[0],
                nj[1] - dot(*nj, a) * a[1],
                nj[2] - dot(*nj, a) * a[2],
            ]);
            let c = cross(a, b);
            let score: f64 = planes
                .iter()
                .map(|(n, k)| {
                    let m = dot(*n, a).abs().max(dot(*n, b).abs()).max(dot(*n, c).abs());
                    if m > 0.9 {
                        *k as f64 * m
                    } else {
                        0.0
                    }
                })
                .sum();
            if best.as_ref().is_none_or(|x| score > x.0) {
                best = Some((score, [a, b, c]));
            }
        }
    }
    best.map(|b| b.1)
}
