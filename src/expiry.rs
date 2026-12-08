//! Forgetting: which keyframes of a growing (live) session are dropped, so memory and solve time stay bounded while the
//! walk goes on. A frame goes when it is too old, too far from where the camera is now, or when more than `max_frames`
//! are held (oldest first). The newest frame always stays. Obstructed points are handled elsewhere (`flatten::cull_hidden`).

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Seconds before the newest frame after which a frame is forgotten.
    pub max_age: f64,
    /// Metres from the newest placed camera beyond which a placed frame is forgotten.
    pub max_radius: f64,
    /// Most frames held at once.
    pub max_frames: usize,
}

/// `pos[i]`: solved camera position of frame `i` (`None` = not placed), `t[i]`: its capture time in seconds.
/// Frames are in capture order. Returns the keep mask.
pub fn keep_mask(pos: &[Option<[f64; 3]>], t: &[f64], lim: &Limits) -> Vec<bool> {
    let n = pos.len().min(t.len());
    let mut keep = vec![true; n];
    if n == 0 {
        return keep;
    }
    let now = t[n - 1];
    let anchor = pos[..n].iter().rev().find_map(|p| *p);
    for i in 0..n {
        let old = now - t[i] > lim.max_age;
        let far = match (pos[i], anchor) {
            (Some(p), Some(a)) => {
                let d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() > lim.max_radius
            }
            _ => false,
        };
        keep[i] = !(old || far);
    }
    keep[n - 1] = true;
    let mut over = keep
        .iter()
        .filter(|k| **k)
        .count()
        .saturating_sub(lim.max_frames.max(1));
    for k in keep.iter_mut().take(n - 1) {
        if over == 0 {
            break;
        }
        if *k {
            *k = false;
            over -= 1;
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(n: usize) -> (Vec<Option<[f64; 3]>>, Vec<f64>) {
        // one frame per second, one metre per frame along x
        (
            (0..n).map(|i| Some([i as f64, 0.0, 0.0])).collect(),
            (0..n).map(|i| i as f64).collect(),
        )
    }

    #[test]
    fn nothing_expires_inside_the_limits() {
        let (p, t) = walk(10);
        let k = keep_mask(
            &p,
            &t,
            &Limits {
                max_age: 100.0,
                max_radius: 100.0,
                max_frames: 100,
            },
        );
        assert!(k.iter().all(|k| *k));
    }

    #[test]
    fn old_frames_go() {
        let (p, t) = walk(10);
        let k = keep_mask(
            &p,
            &t,
            &Limits {
                max_age: 3.0,
                max_radius: 1e9,
                max_frames: 100,
            },
        );
        assert_eq!(k.iter().filter(|k| **k).count(), 4); // ages 0..=3
        assert!(!k[5] && k[6] && k[9]);
    }

    #[test]
    fn far_frames_go_but_unplaced_ones_only_by_age() {
        let (mut p, t) = walk(10);
        p[2] = None;
        let k = keep_mask(
            &p,
            &t,
            &Limits {
                max_age: 1e9,
                max_radius: 4.5,
                max_frames: 100,
            },
        );
        assert!(!k[0] && !k[1] && !k[3] && !k[4]); // more than 4.5 m from frame 9 (x = 9)
        assert!(k[2], "an unplaced frame has no distance");
        assert!(k[5] && k[9]);
    }

    #[test]
    fn the_cap_drops_the_oldest_and_keeps_the_newest() {
        let (p, t) = walk(10);
        let k = keep_mask(
            &p,
            &t,
            &Limits {
                max_age: 1e9,
                max_radius: 1e9,
                max_frames: 3,
            },
        );
        assert_eq!(
            k,
            [false, false, false, false, false, false, false, true, true, true]
        );
    }

    #[test]
    fn the_newest_frame_always_stays() {
        let (p, t) = walk(3);
        let k = keep_mask(
            &p,
            &t,
            &Limits {
                max_age: -1.0,
                max_radius: -1.0,
                max_frames: 0,
            },
        );
        assert_eq!(k, [false, false, true]);
    }
}
