//! The phone's compass-based orientation as a camera bearing over time, and how well it agrees with the rotation
//! measured from the video (`vo`). Without a gyro these are the only two rotation sources; each is checked against
//! the other.

use crate::log::Record;

/// Where the back camera points at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bearing {
    /// Time on the recorder's clock (ms).
    pub t: f64,
    /// Compass bearing of the camera, unwrapped across 0/360 so it is continuous (degrees, increasing = turned right).
    pub az: f64,
    /// Elevation of the camera axis (degrees, positive = up).
    pub el: f64,
}

/// Camera bearing and elevation for every absolute orientation record (one stream: the duplicate plain
/// `deviceorientation` events of a phone without gyro are skipped).
pub fn bearing_series(recs: &[Record]) -> Vec<Bearing> {
    let mut out: Vec<Bearing> = vec![];
    let mut prev_raw: Option<f64> = None;
    for r in recs {
        let Record::Ori {
            t,
            absolute,
            src,
            a: Some(a),
            b: Some(b),
            g: Some(g),
            ..
        } = r
        else {
            continue;
        };
        let plain = src.as_deref() == Some("deviceorientation");
        if plain && *absolute {
            continue;
        }
        let m = crate::report::rot(*a, *b, *g);
        let f = [-m[0][2], -m[1][2], -m[2][2]];
        let raw = f[0].atan2(f[1]).to_degrees();
        let el = f[2].clamp(-1.0, 1.0).asin().to_degrees();
        let az = match (out.last(), prev_raw) {
            (Some(last), Some(p)) => {
                let mut d = raw - p;
                while d > 180.0 {
                    d -= 360.0;
                }
                while d < -180.0 {
                    d += 360.0;
                }
                last.az + d
            }
            _ => raw,
        };
        prev_raw = Some(raw);
        out.push(Bearing { t: *t, az, el });
    }
    out
}

/// Bearing at time `t` by linear interpolation (None outside the series).
pub fn az_at(series: &[Bearing], t: f64) -> Option<f64> {
    let i = series.partition_point(|b| b.t <= t);
    if i == 0 || i >= series.len() {
        return None;
    }
    let (a, b) = (series[i - 1], series[i]);
    let w = if b.t > a.t {
        (t - a.t) / (b.t - a.t)
    } else {
        0.0
    };
    Some(a.az + (b.az - a.az) * w)
}

/// How the video's yaw steps and the compass's agree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Agreement {
    /// How much later (ms) the compass clock runs compared with the video clock, at the best match.
    pub lag_ms: f64,
    /// Pearson correlation of the yaw steps at that lag, and with no lag.
    pub r: f64,
    pub r_at_zero: f64,
    /// Compass degrees per video degree at that lag (1 = same angles; the field of view assumed for the video
    /// scales the video angles).
    pub slope: f64,
    pub steps: usize,
}

/// `video`: (video time ms, step length ms, yaw change in degrees) per analysed step. `t0`: recorder-clock time of
/// video time 0. Compass steps beyond `clip` degrees are clipped (the compass jumps).
pub fn agreement(
    video: &[(f64, f64, f64)],
    compass: &[Bearing],
    t0: f64,
    max_lag_ms: f64,
    clip: f64,
) -> Option<Agreement> {
    let eval = |lag: f64| -> Option<(f64, f64, usize)> {
        let (mut sv, mut sc, mut svv, mut scc, mut svc, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        for &(tv, dt, v) in video {
            let (Some(a), Some(b)) = (
                az_at(compass, t0 + tv + lag),
                az_at(compass, t0 + tv + dt + lag),
            ) else {
                continue;
            };
            let c = (b - a).clamp(-clip, clip);
            sv += v;
            sc += c;
            svv += v * v;
            scc += c * c;
            svc += v * c;
            n += 1;
        }
        if n < 8 {
            return None;
        }
        let nf = n as f64;
        let cov = svc - sv * sc / nf;
        let (vv, cc) = (svv - sv * sv / nf, scc - sc * sc / nf);
        if vv < 1e-9 || cc < 1e-9 {
            return None;
        }
        Some((cov / (vv * cc).sqrt(), svc / svv, n))
    };
    let mut best: Option<(f64, f64, f64, usize)> = None;
    let mut lag = -max_lag_ms;
    while lag <= max_lag_ms {
        if let Some((r, slope, n)) = eval(lag) {
            if best.is_none_or(|b| r > b.1) {
                best = Some((lag, r, slope, n));
            }
        }
        lag += 20.0;
    }
    let (lag_ms, r, slope, steps) = best?;
    Some(Agreement {
        lag_ms,
        r,
        r_at_zero: eval(0.0).map_or(f64::NAN, |x| x.0),
        slope,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_known_lag_and_scale() {
        // a made-up yaw motion: the compass sees it 300 ms later and 1.2 times as large
        let rate = |t: f64| 40.0 * (t / 1500.0).sin() + 25.0 * (t / 410.0).sin();
        let step = 100.0;
        let mut video = vec![];
        let mut t = 0.0;
        while t < 20_000.0 {
            video.push((t, step, rate(t + step / 2.0) * step / 1000.0));
            t += step;
        }
        let mut compass = vec![];
        let mut az = 0.0;
        let mut t = 0.0;
        while t < 22_000.0 {
            compass.push(Bearing {
                t: 5_000.0 + t,
                az,
                el: 0.0,
            });
            az += 1.2 * rate(t - 300.0) * 0.010;
            t += 10.0;
        }
        let a = agreement(&video, &compass, 5_000.0, 1000.0, 60.0).expect("agreement");
        assert!((a.lag_ms - 300.0).abs() <= 40.0, "{a:?}");
        assert!((a.slope - 1.2).abs() < 0.1, "{a:?}");
        assert!(a.r > 0.95 && a.r_at_zero < a.r, "{a:?}");
    }

    #[test]
    fn uncorrelated_series_do_not_agree() {
        let mut s = 7u32;
        let mut rnd = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f64 / 16_777_216.0 - 0.5
        };
        let video: Vec<_> = (0..150)
            .map(|i| (i as f64 * 100.0, 100.0, rnd() * 10.0))
            .collect();
        let mut az = 0.0;
        let compass: Vec<_> = (0..1600)
            .map(|i| {
                az += rnd() * 2.0;
                Bearing {
                    t: i as f64 * 10.0,
                    az,
                    el: 0.0,
                }
            })
            .collect();
        let a = agreement(&video, &compass, 0.0, 500.0, 60.0).expect("agreement");
        assert!(a.r < 0.45, "{a:?}");
    }

    #[test]
    fn bearing_unwraps_across_north() {
        // phone upright (beta 90), turning right through north: alpha (counter-clockwise) falls 10 -> 350
        let mk = |t: f64, a: f64| Record::Ori {
            t,
            tr: t,
            absolute: true,
            src: None,
            a: Some(a),
            b: Some(90.0),
            g: Some(0.0),
        };
        let recs = vec![
            mk(0.0, 10.0),
            mk(10.0, 5.0),
            mk(20.0, 0.0),
            mk(30.0, 355.0),
            mk(40.0, 350.0),
        ];
        let s = bearing_series(&recs);
        assert_eq!(s.len(), 5);
        assert!((s[4].az - s[0].az - 20.0).abs() < 0.5, "{s:?}");
    }
}
