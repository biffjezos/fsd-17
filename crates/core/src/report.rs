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

/// How one orientation stream moved: samples, and the total turned about each axis.
#[derive(Default)]
struct Turn {
    t: Vec<f64>,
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
    let (mut speeds, mut accs) = (vec![], vec![]);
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
                a,
                b,
                g,
            } => {
                ori.push(*t);
                ori_lat.push(tr - t);
                if *absolute {
                    &mut ori_abs
                } else {
                    &mut ori_rel
                }
                .add(*t, [*a, *b, *g]);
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
                if let Some(ct) = f.ct {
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
            Record::Screen { .. } => {}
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
        ("orientation absolute", &ori_abs),
        ("orientation relative", &ori_rel),
    ] {
        if o.t.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            "{name}: {} samples, {:.0}/s; total turned alpha {:.0} beta {:.0} gamma {:.0} deg; range alpha {:.0}..{:.0} beta {:.0}..{:.0} gamma {:.0}..{:.0}",
            o.t.len(),
            o.t.len() as f64 / span.max(0.001),
            o.total[0], o.total[1], o.total[2],
            o.range[0].0, o.range[0].1, o.range[1].0, o.range[1].1, o.range[2].0, o.range[2].1
        );
    }
    let _ = writeln!(out, "gaps:");
    big_gaps("imu", &imu, m.start_t, 500.0, &mut out);
    for (name, o) in [
        ("orientation absolute", &ori_abs),
        ("orientation relative", &ori_rel),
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
}
