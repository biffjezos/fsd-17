//! Sanity report for a recorded ride log: stream rates, gaps, latencies, GPS speed availability.
//! Used by the `logcheck` CLI and by the recorder page (so the report can be read on the phone).
use crate::log::{parse, Record};
use std::fmt::Write;

fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v[v.len() / 2])
}
fn pct(v: &mut [f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v[((v.len() - 1) as f64 * p) as usize])
}
fn fmt(v: Option<f64>, unit: &str) -> String {
    v.map_or("-".into(), |x| format!("{x:.2}{unit}"))
}
/// Gaps between consecutive times (ms) and how many times went backwards.
fn gaps(ts: &[f64]) -> (Vec<f64>, usize) {
    let mut back = 0;
    let mut g = Vec::new();
    for w in ts.windows(2) {
        if w[1] < w[0] {
            back += 1;
        } else {
            g.push(w[1] - w[0]);
        }
    }
    (g, back)
}
fn stream(out: &mut String, name: &str, ts: &[f64], span_s: f64) {
    let (g, back) = gaps(ts);
    let rate = if span_s > 0.0 {
        ts.len() as f64 / span_s
    } else {
        0.0
    };
    let _ = writeln!(
        out,
        "{name:<12} {:>6}  {:>6.1}/s  gap median {}  p95 {}  max {}  backwards {back}",
        ts.len(),
        rate,
        fmt(median(&mut g.clone()), " ms"),
        fmt(pct(&mut g.clone(), 0.95), " ms"),
        fmt(
            g.iter()
                .cloned()
                .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))),
            " ms"
        ),
    );
}

/// Gaps longer than `min_ms`, as "t=12.3s lasted 2717 ms" (time relative to the start of the recording).
fn big_gaps(name: &str, ts: &[f64], start: f64, min_ms: f64, out: &mut String) {
    let list: Vec<String> = ts
        .windows(2)
        .filter(|w| w[1] - w[0] > min_ms)
        .take(8)
        .map(|w| {
            format!(
                "t={:.1}s for {:.0} ms",
                (w[0] - start) / 1000.0,
                w[1] - w[0]
            )
        })
        .collect();
    if !list.is_empty() {
        let _ = writeln!(
            out,
            "  {name} stalls over {min_ms:.0} ms: {}",
            list.join(", ")
        );
    }
}

/// Smallest angle between two compass-style angles (degrees).
fn ang_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    if d > 180.0 {
        360.0 - d
    } else {
        d
    }
}

/// The W3C device orientation (alpha about z, beta about x, gamma about y, degrees) as a rotation matrix
/// device -> world (x east, y north, z up).
pub(crate) fn rot(a: f64, b: f64, g: f64) -> [[f64; 3]; 3] {
    let (a, b, g) = (a.to_radians(), b.to_radians(), g.to_radians());
    let (ca, sa, cb, sb, cg, sg) = (a.cos(), a.sin(), b.cos(), b.sin(), g.cos(), g.sin());
    [
        [ca * cg - sa * sb * sg, -sa * cb, ca * sg + sa * sb * cg],
        [sa * cg + ca * sb * sg, ca * cb, sa * sg - ca * sb * cg],
        [-cb * sg, sb, cb * cg],
    ]
}

/// Angle of the rotation taking `p` to `q` (degrees).
fn geodesic(p: &[[f64; 3]; 3], q: &[[f64; 3]; 3]) -> f64 {
    let mut tr = 0.0;
    for i in 0..3 {
        for k in 0..3 {
            tr += p[k][i] * q[k][i];
        }
    }
    ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
}

/// What the back camera did inside [from, to): where it points (compass bearing = pan, elevation = tilt), how the
/// picture's horizon rolled, and the fastest change over about 0.2 s. Euler angles alone mislead when the phone is
/// held upright (alpha and gamma trade places there), so everything is computed from the rotation matrix.
fn segment(o: &Turn, from: f64, to: f64) -> String {
    let pts: Vec<&(f64, [f64; 3])> = o
        .samples
        .iter()
        .filter(|(t, _)| *t >= from && *t < to)
        .collect();
    if pts.len() < 2 {
        return "no orientation samples".into();
    }
    let mats: Vec<[[f64; 3]; 3]> = pts.iter().map(|p| rot(p.1[0], p.1[1], p.1[2])).collect();
    // forward = -(third column) in world coordinates
    let fwd: Vec<[f64; 3]> = mats
        .iter()
        .map(|m| [-m[0][2], -m[1][2], -m[2][2]])
        .collect();
    let mut az = vec![fwd[0][0].atan2(fwd[0][1]).to_degrees()];
    for w in fwd.windows(2) {
        let mut d = w[1][0].atan2(w[1][1]).to_degrees() - w[0][0].atan2(w[0][1]).to_degrees();
        while d > 180.0 {
            d -= 360.0;
        }
        while d < -180.0 {
            d += 360.0;
        }
        az.push(az.last().copied().unwrap_or(0.0) + d);
    }
    let el: Vec<f64> = fwd
        .iter()
        .map(|f| f[2].clamp(-1.0, 1.0).asin().to_degrees())
        .collect();
    let roll: Vec<f64> = mats
        .iter()
        .map(|m| (-m[2][0]).clamp(-1.0, 1.0).asin().to_degrees())
        .collect();
    let span = |v: &[f64]| {
        let (lo, hi) = v
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
        hi - lo
    };
    let mut fast = [0f64; 4];
    let mut j = 0;
    for i in 0..pts.len() {
        while j + 1 < i && pts[i].0 - pts[j + 1].0 >= 200.0 {
            j += 1;
        }
        let dt = pts[i].0 - pts[j].0;
        if dt >= 200.0 {
            let d = [
                (az[i] - az[j]).abs(),
                (el[i] - el[j]).abs(),
                (roll[i] - roll[j]).abs(),
                geodesic(&mats[j], &mats[i]),
            ];
            for (f, d) in fast.iter_mut().zip(d) {
                *f = f.max(d / dt * 1000.0);
            }
        }
    }
    format!(
        "camera pan {:.0} deg ({:.0} deg/s), tilt {:.0} deg ({:.0} deg/s), horizon roll {:.0} deg ({:.0} deg/s); fastest rotation {:.0} deg/s",
        span(&az), fast[0], span(&el), fast[1], span(&roll), fast[2], fast[3]
    )
}

/// How one orientation stream moved: samples, and the total turned about each axis.
#[derive(Default)]
struct Turn {
    t: Vec<f64>,
    samples: Vec<(f64, [f64; 3])>,
    last: Option<[f64; 3]>,
    total: [f64; 3],
    range: [(f64, f64); 3],
}
impl Turn {
    fn add(&mut self, t: f64, v: [Option<f64>; 3]) {
        self.t.push(t);
        let (Some(a), Some(b), Some(g)) = (v[0], v[1], v[2]) else {
            return;
        };
        let cur = [a, b, g];
        self.samples.push((t, cur));
        if self.last.is_none() {
            self.range = [(a, a), (b, b), (g, g)];
        }
        if let Some(p) = self.last {
            for (tot, (c, q)) in self.total.iter_mut().zip(cur.iter().zip(p.iter())) {
                *tot += ang_diff(*c, *q);
            }
        }
        for (r, c) in self.range.iter_mut().zip(cur.iter()) {
            r.0 = r.0.min(*c);
            r.1 = r.1.max(*c);
        }
        self.last = Some(cur);
    }
}

/// The report for the text of a `.jsonl` ride log.
pub fn report(text: &str) -> String {
    let mut out = String::new();
    let (recs, bad) = parse(text);
    let mut meta = None;
    let (mut imu, mut ori, mut gps, mut frames, mut marks, mut notes) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut imu_lat, mut ori_lat, mut cap_lat, mut rcv_lat) = (vec![], vec![], vec![], vec![]);
    let (mut rot_missing, mut acc_missing, mut spd_null, mut presented_jumps, mut prev_n) =
        (0, 0, 0, 0u32, None::<u32>);
    // gyro: samples with real numbers, with only nulls, and with exactly zero on all three axes
    let (mut rot_real, mut rot_null, mut rot_zero) = (0, 0, 0);
    let (mut g_min, mut g_max, mut a_peak) = (f64::MAX, f64::MIN, 0f64);
    let (mut ori_abs, mut ori_rel) = (Turn::default(), Turn::default());
    let (mut ori_plain_n, mut ori_plain_abs) = (0usize, 0usize);
    let (mut speeds, mut accs) = (vec![], vec![]);
    let mut cap_t: Vec<f64> = vec![];
    // screen rotations (t, angle) and the distinct frame sizes seen: (w, h, first t, count)
    let mut rotations: Vec<(f64, f64)> = vec![];
    let mut sizes: Vec<(f64, f64, f64, usize)> = vec![];
    let mut max_rot = 0f64;
    for r in &recs {
        match r {
            Record::Meta(m) => meta = Some(m.clone()),
            Record::Imu {
                t,
                tr,
                rot,
                acc,
                acg,
                ..
            } => {
                imu.push(*t);
                imu_lat.push(tr - t);
                match rot {
                    Some(x) => {
                        let vals: Vec<f64> = x.iter().flatten().cloned().collect();
                        if vals.is_empty() {
                            rot_null += 1;
                        } else {
                            rot_real += 1;
                            if vals.iter().all(|v| *v == 0.0) {
                                rot_zero += 1;
                            }
                        }
                        for v in &vals {
                            max_rot = max_rot.max(v.abs());
                        }
                    }
                    None => rot_missing += 1,
                }
                if let Some([Some(x), Some(y), Some(z)]) = acc {
                    a_peak = a_peak.max((x * x + y * y + z * z).sqrt());
                }
                if let Some([Some(x), Some(y), Some(z)]) = acg {
                    let m = (x * x + y * y + z * z).sqrt();
                    g_min = g_min.min(m);
                    g_max = g_max.max(m);
                }
                if acc.is_none() && acg.is_none() {
                    acc_missing += 1;
                }
            }
            Record::Ori {
                t,
                tr,
                absolute,
                src,
                a,
                b,
                g,
            } => {
                ori.push(*t);
                ori_lat.push(tr - t);
                let plain = match src.as_deref() {
                    Some(s) => s == "deviceorientation",
                    None => !*absolute,
                };
                if plain {
                    ori_plain_n += 1;
                    if *absolute {
                        ori_plain_abs += 1;
                    }
                }
                if plain { &mut ori_rel } else { &mut ori_abs }.add(*t, [*a, *b, *g]);
            }
            Record::Gps(g) => {
                gps.push(g.t);
                match g.spd {
                    Some(v) => speeds.push(v),
                    None => spd_null += 1,
                }
                if let Some(a) = g.acc {
                    accs.push(a);
                }
            }
            Record::Frame(f) => {
                frames.push(f.t);
                if let (Some(w), Some(h)) = (f.w, f.h) {
                    match sizes.iter_mut().find(|x| x.0 == w && x.1 == h) {
                        Some(x) => x.3 += 1,
                        None => sizes.push((w, h, f.t, 1)),
                    }
                }
                if let Some(ct) = f.ct {
                    cap_t.push(ct);
                    cap_lat.push(f.t - ct);
                }
                if let Some(rt) = f.rt {
                    rcv_lat.push(f.t - rt);
                }
                if let Some(p) = prev_n {
                    if f.n > p + 1 {
                        presented_jumps += f.n - p - 1;
                    }
                }
                prev_n = Some(f.n);
            }
            Record::Mark { t, label } => marks.push((*t, label.clone())),
            Record::Note { t, text } => notes.push((*t, text.clone())),
            Record::Screen { t, angle } => rotations.push((*t, *angle)),
        }
    }
    let Some(m) = meta else {
        return "No meta header: this is not a ride log.".to_string();
    };
    let all: Vec<f64> = recs.iter().filter_map(|r| r.t()).collect();
    let (lo, hi) = all
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), t| (a.min(*t), b.max(*t)));
    let span = ((hi - m.start_t).max(0.0)) / 1000.0;
    let _ = writeln!(out, "log v{}  {}", m.v, m.ua);
    // plain-language verdict first: what this phone and browser give us
    let stalls = |ts: &[f64], min: f64| ts.windows(2).filter(|w| w[1] - w[0] > min).count();
    let _ = writeln!(out, "VERDICT");
    let _ = writeln!(
        out,
        "- gyroscope: {}",
        if rot_real > 0 {
            format!("yes ({rot_real} samples, peak {max_rot:.0} deg/s)")
        } else if rot_null > 0 {
            format!("NO: rotationRate is null in all {rot_null} motion samples (the browser gets no gyro from this phone; rotation must come from the orientation stream and the video)")
        } else {
            "no motion samples".to_string()
        }
    );
    let _ = writeln!(
        out,
        "- accelerometer: {}",
        if imu.len() > acc_missing {
            format!("yes, {:.0} Hz", imu.len() as f64 / span.max(0.001))
        } else {
            "NO".to_string()
        }
    );
    let _ = writeln!(
        out,
        "- orientation: {} absolute events{}{}",
        ori_abs.t.len(),
        if ori_plain_n > 0 {
            format!(", {ori_plain_n} plain events")
        } else {
            String::new()
        },
        if ori_plain_n > 0 && ori_plain_abs * 2 > ori_plain_n {
            " (plain deviceorientation says absolute=true: no gyro-fused relative orientation, so both streams carry the same compass-based data)"
        } else {
            ""
        }
    );
    let fps = frames.len() as f64 / span.max(0.001);
    let (mut cg, _) = gaps(&cap_t);
    let cap_med = median(&mut cg.clone());
    let cap_p95 = pct(&mut cg, 0.95);
    let _ = writeln!(
        out,
        "- camera: {}x{} delivered, {:.1} frames/s seen by the page{}; the camera's own capture times: median gap {} (= {} fps), p95 {}",
        m.video_w.unwrap_or(0.0),
        m.video_h.unwrap_or(0.0),
        fps,
        if fps < 27.0 {
            " (below 30: the camera, not the page, is slow if the capture times say so too)"
        } else {
            ""
        },
        fmt(cap_med, " ms"),
        cap_med.map_or("-".into(), |g| format!("{:.1}", 1000.0 / g)),
        fmt(cap_p95, " ms")
    );
    let shape = |w: f64, h: f64| if w > h { "landscape" } else { "portrait" };
    let first = sizes
        .first()
        .map(|x| format!("{} {}x{}", shape(x.0, x.1), x.0, x.1));
    let _ = writeln!(
        out,
        "- video shape: {}; screen at start {} deg{}",
        first.unwrap_or_else(|| "no frame sizes logged".into()),
        m.screen_angle,
        if rotations.is_empty() && sizes.len() <= 1 {
            "; no rotation or size change during the recording".to_string()
        } else {
            let mut parts = vec![];
            for (t, a) in &rotations {
                parts.push(format!(
                    "screen turned to {a} deg at t={:.1}s",
                    (t - m.start_t) / 1000.0
                ));
            }
            for x in sizes.iter().skip(1) {
                parts.push(format!(
                    "frame size became {}x{} ({}) at t={:.1}s",
                    x.0,
                    x.1,
                    shape(x.0, x.1),
                    (x.2 - m.start_t) / 1000.0
                ));
            }
            format!("; CHANGED during the recording: {}", parts.join(", "))
        }
    );
    let _ = writeln!(
        out,
        "- gps: {}",
        if gps.is_empty() {
            "no fix at all (indoors, or location off)".to_string()
        } else {
            format!(
                "{} fix(es), accuracy median {}{}, speed given in {} of {}",
                gps.len(),
                fmt(median(&mut accs.clone()), " m"),
                if median(&mut accs.clone()).is_some_and(|a| a > 100.0) {
                    " (over 100 m: this is a network location, not GPS; go outdoors with a clear sky)"
                } else {
                    ""
                },
                gps.len() - spd_null,
                gps.len()
            )
        }
    );
    let n_stall = stalls(&imu, 500.0) + stalls(&ori, 500.0) + stalls(&frames, 500.0);
    let _ = writeln!(
        out,
        "- stalls over 500 ms (sensors or camera): {}",
        if n_stall == 0 {
            "none".to_string()
        } else {
            n_stall.to_string()
        }
    );
    let _ = writeln!(
        out,
        "video {} {}x{} @ {} fps (requested; actual below)  camera: {}",
        m.video_mime,
        m.video_w.unwrap_or(0.0),
        m.video_h.unwrap_or(0.0),
        m.video_fps.unwrap_or(0.0),
        m.camera.clone().unwrap_or_default()
    );
    let _ = writeln!(out, "span {span:.1} s on the performance clock ({lo:.0}..{hi:.0} ms), {} records, {} unparsable lines", recs.len(), bad.len());
    for (n, e) in bad.iter().take(3) {
        let _ = writeln!(out, "  line {n}: {e}");
    }
    let _ = writeln!(out, "{:<12} {:>6}  {:>8}", "stream", "count", "rate");
    stream(&mut out, "imu", &imu, span);
    stream(&mut out, "orientation", &ori, span);
    stream(&mut out, "frames", &frames, span);
    stream(&mut out, "gps", &gps, span);
    let _ = writeln!(
        out,
        "delivery latency (handler time - event time): imu median {}  orientation median {}",
        fmt(median(&mut imu_lat), " ms"),
        fmt(median(&mut ori_lat), " ms")
    );
    let _ = writeln!(
        out,
        "frame callback minus capture time: median {} (n={})   minus receive time: median {}",
        fmt(median(&mut cap_lat.clone()), " ms"),
        cap_lat.len(),
        fmt(median(&mut rcv_lat), " ms")
    );
    let _ = writeln!(
        out,
        "frames the browser presented but we never saw: {presented_jumps}"
    );
    let _ = writeln!(out, "gyro: {rot_real} samples with numbers ({rot_zero} exactly zero on every axis), {rot_null} all-null, {rot_missing} absent; peak |rotation rate| {max_rot:.1} deg/s");
    let _ = writeln!(out, "accelerometer: {acc_missing} samples without any; gravity vector length {} (9.8 expected); peak acceleration without gravity {a_peak:.1} m/s2",
        if g_min <= g_max { format!("{g_min:.1}..{g_max:.1}") } else { "-".into() });
    for (name, o) in [
        ("deviceorientationabsolute events", &ori_abs),
        ("deviceorientation events", &ori_rel),
    ] {
        if o.t.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            "{name}: {} samples, {:.0}/s; summed change (inflated by noise) alpha {:.0} beta {:.0} gamma {:.0} deg; range alpha {:.0}..{:.0} beta {:.0}..{:.0} gamma {:.0}..{:.0}",
            o.t.len(),
            o.t.len() as f64 / span.max(0.001),
            o.total[0], o.total[1], o.total[2],
            o.range[0].0, o.range[0].1, o.range[1].0, o.range[1].1, o.range[2].0, o.range[2].1
        );
    }
    let _ = writeln!(out, "gaps:");
    big_gaps("imu", &imu, m.start_t, 500.0, &mut out);
    for (name, o) in [
        ("deviceorientationabsolute events", &ori_abs),
        ("deviceorientation events", &ori_rel),
    ] {
        big_gaps(name, &o.t, m.start_t, 500.0, &mut out);
    }
    big_gaps("frames", &frames, m.start_t, 150.0, &mut out);
    let _ = writeln!(
        out,
        "gps: {} fixes, speed null in {}, accuracy median {}, speed median {}",
        gps.len(),
        spd_null,
        fmt(median(&mut accs), " m"),
        fmt(median(&mut speeds), " m/s")
    );
    for (t, l) in &marks {
        let _ = writeln!(out, "mark  t={:.1}s  {l}", (t - m.start_t) / 1000.0);
    }
    if !ori_abs.samples.is_empty() {
        // movement between marks, from the compass-based orientation (the only rotation source without a gyro)
        let mut edges = vec![m.start_t];
        edges.extend(marks.iter().map(|(t, _)| *t));
        edges.push(f64::MAX);
        let _ = writeln!(out, "orientation movement between marks:");
        for (i, w) in edges.windows(2).enumerate() {
            let name = if i == 0 {
                "start".to_string()
            } else {
                marks[i - 1].1.clone()
            };
            let _ = writeln!(
                out,
                "  from {name} ({:.1}s): {}",
                (w[0] - m.start_t) / 1000.0,
                segment(&ori_abs, w[0], w[1])
            );
        }
    }
    for (t, x) in &notes {
        let _ = writeln!(out, "note  t={:.1}s  {x}", (t - m.start_t) / 1000.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_text_that_is_not_a_ride() {
        assert!(report("hello\n").contains("not a ride log"));
    }

    #[test]
    fn reports_a_minimal_ride() {
        let text = concat!(
            r#"{"k":"meta","v":1,"ua":"test","start_t":0,"time_origin_ms":0,"screen_w":360,"screen_h":800,"screen_angle":0,"video_mime":"video/mp4","video_w":1280,"video_h":720,"video_fps":30,"camera":"cam"}"#,
            "\n",
            r#"{"k":"imu","t":10,"tr":12,"interval":16,"rot":[1,2,3],"acc":null,"acg":null}"#,
            "\n",
            r#"{"k":"imu","t":26,"tr":28,"interval":16,"rot":[1,2,3],"acc":null,"acg":null}"#,
            "\n",
        );
        let r = report(text);
        assert!(r.contains("imu"), "{r}");
        assert!(r.contains("log v1"), "{r}");
    }

    #[test]
    fn verdict_names_a_phone_without_gyro() {
        // what Biff's phone sent on 9 Dec: rotationRate null, accelerometer fine, plain deviceorientation with absolute=true
        let meta = r#"{"k":"meta","v":1,"ua":"x","start_t":0,"time_origin_ms":0,"screen_w":360,"screen_h":800,"screen_angle":0,"video_mime":"video/mp4"}"#;
        let mut text = String::from(meta);
        text.push('\n');
        for i in 0..50 {
            let t = i as f64 * 16.7;
            text.push_str(&format!(
                r#"{{"k":"imu","t":{t},"tr":{t},"interval":16,"rot":[null,null,null],"acc":[0,0,0.1],"acg":[0,0,9.8]}}"#
            ));
            text.push('\n');
            text.push_str(&format!(
                r#"{{"k":"ori","t":{t},"tr":{t},"absolute":true,"src":"deviceorientation","a":{},"b":80,"g":0}}"#,
                i as f64
            ));
            text.push('\n');
        }
        let r = report(&text);
        assert!(r.contains("gyroscope: NO"), "{r}");
        assert!(r.contains("accelerometer: yes"), "{r}");
        assert!(r.contains("no gyro-fused relative orientation"), "{r}");
        assert!(r.contains("gps: no fix at all"), "{r}");
    }

    #[test]
    fn marks_split_pan_from_tilt_and_alpha_wraps() {
        let meta = r#"{"k":"meta","v":1,"ua":"x","start_t":0,"time_origin_ms":0,"screen_w":360,"screen_h":800,"screen_angle":0,"video_mime":"video/mp4"}"#;
        let mut text = format!("{meta}\n");
        // 0-2 s still; mark at 2 s; 2-4 s pan 90 deg across the 0/360 wrap (330 -> 60); then tilt 40 deg
        for i in 0..150 {
            let t = i as f64 * 40.0;
            let (a, b) = if t < 2000.0 {
                (330.0, 80.0)
            } else if t < 4000.0 {
                ((330.0 + 90.0 * (t - 2000.0) / 2000.0) % 360.0, 80.0)
            } else {
                (60.0, 80.0 + 40.0 * ((t - 4000.0) / 40.0).min(1.0))
            };
            if i == 50 {
                text.push_str(&format!(
                    "{{\"k\":\"mark\",\"t\":{t},\"label\":\"mark 1\"}}\n"
                ));
            }
            text.push_str(&format!(
                r#"{{"k":"ori","t":{t},"tr":{t},"absolute":true,"src":"deviceorientationabsolute","a":{a},"b":{b},"g":0}}"#
            ));
            text.push('\n');
        }
        let r = report(&text);
        let line = r.lines().find(|l| l.contains("from mark 1")).expect(&r);
        assert!(line.contains("pan 9") || line.contains("pan 8"), "{line}");
        assert!(
            line.contains("tilt 40") || line.contains("tilt 39"),
            "{line}"
        );
        let first = r.lines().find(|l| l.contains("from start")).expect(&r);
        assert!(first.contains("pan 0 deg"), "{first}");
        assert!(first.contains("tilt 0 deg"), "{first}");
    }

    #[test]
    fn flags_a_rotation_in_the_middle() {
        let meta = r#"{"k":"meta","v":1,"ua":"x","start_t":0,"time_origin_ms":0,"screen_w":360,"screen_h":800,"screen_angle":0,"video_mime":"video/mp4"}"#;
        let mut text = format!("{meta}\n");
        for i in 0..20 {
            let (w, h) = if i < 10 { (480, 640) } else { (640, 480) };
            let t = i as f64 * 33.3;
            if i == 10 {
                text.push_str(&format!("{{\"k\":\"screen\",\"t\":{t},\"angle\":90}}\n"));
            }
            text.push_str(&format!(
                r#"{{"k":"frame","t":{t},"n":{i},"mt":0,"ct":null,"rt":null,"pt":0,"w":{w},"h":{h}}}"#
            ));
            text.push('\n');
        }
        let r = report(&text);
        assert!(r.contains("portrait 480x640"), "{r}");
        assert!(
            r.contains("CHANGED during the recording: screen turned to 90 deg"),
            "{r}"
        );
        assert!(r.contains("frame size became 640x480 (landscape)"), "{r}");
        let quiet = report(
            &text
                .lines()
                .filter(|l| !l.contains("\"w\":640"))
                .filter(|l| !l.contains("screen\""))
                .collect::<Vec<_>>()
                .join("\n"),
        );
        assert!(quiet.contains("no rotation or size change"), "{quiet}");
    }
}
