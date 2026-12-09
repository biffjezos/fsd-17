//! `cargo run -p birdseye-core --bin logcheck -- ride.jsonl` : sanity report for a recorded ride log.
use birdseye_core::log::{parse, Record};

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
fn stream(name: &str, ts: &[f64], span_s: f64) {
    let (mut g, back) = gaps(ts);
    let rate = if span_s > 0.0 {
        ts.len() as f64 / span_s
    } else {
        0.0
    };
    println!(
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
    g.clear();
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: logcheck <ride.jsonl>");
        std::process::exit(2)
    });
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2)
    });
    let (recs, bad) = parse(&text);
    let mut meta = None;
    let (mut imu, mut ori, mut gps, mut frames, mut marks, mut notes) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut imu_lat, mut ori_lat, mut cap_lat, mut rcv_lat) = (vec![], vec![], vec![], vec![]);
    let (mut rot_missing, mut acc_missing, mut spd_null, mut presented_jumps, mut prev_n) =
        (0, 0, 0, 0u32, None::<u32>);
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
                        for v in x.iter().flatten() {
                            max_rot = max_rot.max(v.abs());
                        }
                    }
                    None => rot_missing += 1,
                }
                if acc.is_none() && acg.is_none() {
                    acc_missing += 1;
                }
            }
            Record::Ori { t, tr, .. } => {
                ori.push(*t);
                ori_lat.push(tr - t);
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
        eprintln!("no meta header: not a ride log");
        std::process::exit(1)
    };
    let all: Vec<f64> = recs.iter().filter_map(|r| r.t()).collect();
    let (lo, hi) = all
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), t| (a.min(*t), b.max(*t)));
    let span = ((hi - m.start_t).max(0.0)) / 1000.0;
    println!("{path}");
    println!("log v{}  {}", m.v, m.ua);
    println!(
        "video {} {}x{} @ {} fps (requested; actual below)  camera: {}",
        m.video_mime,
        m.video_w.unwrap_or(0.0),
        m.video_h.unwrap_or(0.0),
        m.video_fps.unwrap_or(0.0),
        m.camera.clone().unwrap_or_default()
    );
    println!("span {span:.1} s on the performance clock ({lo:.0}..{hi:.0} ms), {} records, {} unparsable lines", recs.len(), bad.len());
    for (n, e) in bad.iter().take(3) {
        println!("  line {n}: {e}");
    }
    println!("{:<12} {:>6}  {:>8}", "stream", "count", "rate");
    stream("imu", &imu, span);
    stream("orientation", &ori, span);
    stream("frames", &frames, span);
    stream("gps", &gps, span);
    println!(
        "delivery latency (handler time - event time): imu median {}  orientation median {}",
        fmt(median(&mut imu_lat), " ms"),
        fmt(median(&mut ori_lat), " ms")
    );
    println!(
        "frame callback minus capture time: median {} (n={})   minus receive time: median {}",
        fmt(median(&mut cap_lat.clone()), " ms"),
        cap_lat.len(),
        fmt(median(&mut rcv_lat), " ms")
    );
    println!("frames the browser presented but we never saw: {presented_jumps}");
    println!("imu with no gyro: {rot_missing}, with no accelerometer: {acc_missing}, peak |rotation rate| {max_rot:.1} deg/s");
    println!(
        "gps: {} fixes, speed null in {}, accuracy median {}, speed median {}",
        gps.len(),
        spd_null,
        fmt(median(&mut accs), " m"),
        fmt(median(&mut speeds), " m/s")
    );
    for (t, l) in &marks {
        println!("mark  t={:.1}s  {l}", (t - m.start_t) / 1000.0);
    }
    for (t, x) in &notes {
        println!("note  t={:.1}s  {x}", (t - m.start_t) / 1000.0);
    }
}
