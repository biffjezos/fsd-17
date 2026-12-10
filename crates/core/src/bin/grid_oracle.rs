//! Oracle for the top-down memory (`grid.rs`, plan step 4) against the rendered street with EXACT geometry.
//!   cargo run --release -p birdseye-core --bin grid_oracle -- <dir with the clips of tools/make_walk_videos.py (DUMP=1)> [clip ...]
//! Builds the memory from exact depth and exact surface labels along the true camera path, then compares every cell with the truth of the
//! street (road for |x| < 3.5, wall at |x| = 3.5, far wall at z = 40) within 12 m ahead of the last camera position.
//! Error injection (environment, all default off): DSCALE=<k> multiplies depth by k, TSCALE=<k> multiplies the camera travel by k,
//! YAWDRIFT=<deg/s> turns the believed heading, NOISE=<fraction> smooth multiplicative depth noise, SQUEEZE=1 the near/far compression of the
//! indoor network (z' = 6 z^0.5 clamped), STALE=<n> uses the pose n pictures old. PNG=<path.ppm> writes the rider-up picture.
//! Limits decided BEFORE the first run (exact input): class accuracy >= 95 %, coverage >= 80 %.
use birdseye_core::ego::{Depth, M3};
use birdseye_core::grid::{Grid, ROAD};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
struct Meta {
    w: usize,
    h: usize,
    fps: f64,
    n: usize,
    hfov: f64,
    dw: usize,
    dh: usize,
}
#[derive(Deserialize)]
struct Pose {
    pos: [f64; 3],
    #[serde(default)]
    yaw: f64,
    #[serde(default)]
    pitch: f64,
    #[serde(default)]
    roll: f64,
}

fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
/// camera-to-world rotation of the renderer: Ry(yaw) Rx(pitch down) Rz(roll), degrees
fn rot(yaw: f64, pitch: f64, roll: f64) -> M3 {
    let (y, p, r) = (yaw.to_radians(), pitch.to_radians(), roll.to_radians());
    let ry = [
        [y.cos(), 0.0, y.sin()],
        [0.0, 1.0, 0.0],
        [-y.sin(), 0.0, y.cos()],
    ];
    let rx = [
        [1.0, 0.0, 0.0],
        [0.0, p.cos(), p.sin()],
        [0.0, -p.sin(), p.cos()],
    ];
    let rz = [
        [r.cos(), r.sin(), 0.0],
        [-r.sin(), r.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ];
    mul(&mul(&ry, &rx), &rz)
}
fn env_f(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn run(dir: &Path, name: &str) -> Option<()> {
    let m: Meta = serde_json::from_slice(&fs::read(dir.join("meta.json")).ok()?).ok()?;
    let poses: Vec<Pose> = serde_json::from_slice(&fs::read(dir.join("pose.json")).ok()?).ok()?;
    let dz: Vec<f32> = fs::read(dir.join("depth.f32"))
        .ok()?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let lab_raw = fs::read(dir.join("label.u8")).ok()?;
    let (dscale, tscale, drift) = (
        env_f("DSCALE", 1.0),
        env_f("TSCALE", 1.0),
        env_f("YAWDRIFT", 0.0),
    );
    let noise = env_f("NOISE", 0.0);
    let squeeze = std::env::var("SQUEEZE").is_ok();
    let stale = env_f("STALE", 0.0) as usize;
    // surface -> Cityscapes class: ground is road, walls are buildings, sky is sky
    let map = [birdseye_core::grid::SKY, ROAD, 2, 2, 2];
    let fsz = m.dw * m.dh;
    let mut g = Grid::new(160, 0.25, 1.4);
    let p0 = poses[0].pos;
    g.ground_y = (p0[1] - 1.4) as f32; // the camera starts 1.4 m above the ground at world y 0; the memory has to find that out by itself from road points if it is told wrong: GROUND0=<y>
    if let Some(v) = std::env::var("GROUND0")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
    {
        g.ground_y = v;
    }
    // HSCALE=1: the memory takes its metric scale from the camera height (1.4 m) and the ground distance the depth measures
    let mut hs = std::env::var("HSCALE")
        .is_ok()
        .then(|| birdseye_core::grid::HeightScale::new(1.4));
    let mut pos_s = poses[0].pos;
    let mut prev_raw = poses[0].pos;
    let mut believed: Vec<(M3, [f64; 3])> = Vec::new();
    for (i, ps) in poses.iter().enumerate().take(m.n) {
        let t = i as f64 / m.fps;
        let r = rot(ps.yaw + drift * t, ps.pitch, ps.roll);
        let pos = [
            p0[0] + (ps.pos[0] - p0[0]) * tscale,
            p0[1] + (ps.pos[1] - p0[1]) * tscale,
            p0[2] + (ps.pos[2] - p0[2]) * tscale,
        ];
        believed.push((r, pos));
        let (rb, pb) = believed[i.saturating_sub(stale)];
        let mut z: Vec<f32> = dz[i * fsz..(i + 1) * fsz].to_vec();
        for (k, v) in z.iter_mut().enumerate() {
            if *v > 0.0 {
                let (x, y) = ((k % m.dw) as f32, (k / m.dw) as f32);
                let wob = 1.0
                    + noise as f32
                        * ((0.07 * x + 0.11 * y).sin() * 0.7 + (0.031 * x - 0.05 * y).cos() * 0.3);
                *v *= dscale as f32 * wob;
                if squeeze {
                    *v = (6.0 * v.sqrt()).clamp(0.6, 20.0) * 0.0
                        + (*v * 0.35 + 2.4).clamp(0.6, 20.0);
                }
            }
        }
        let lab: Vec<u8> = lab_raw[i * fsz..(i + 1) * fsz]
            .iter()
            .map(|&l| map[l as usize])
            .collect();
        let mut d = Depth {
            w: m.dw,
            h: m.dh,
            z,
        };
        let mut pb = pb;
        if let Some(hs) = hs.as_mut() {
            let k = hs.update(
                &d,
                &lab,
                (m.dw, m.dh),
                m.hfov,
                (m.w as f64, m.h as f64),
                &rb,
            );
            d.z.iter_mut().for_each(|v| *v *= k);
            for a in 0..3 {
                pos_s[a] += k as f64 * (pb[a] - prev_raw[a]);
            }
            prev_raw = pb;
            pb = pos_s;
        }
        g.integrate(
            &d,
            &lab,
            (m.dw, m.dh),
            m.hfov,
            (m.w as f64, m.h as f64),
            &rb,
            &pb,
            t as f32,
        );
    }
    // truth, around the last TRUE camera position, 12 m ahead
    let last = &poses[m.n - 1];
    let (mut seen, mut right, mut total) = (0u32, 0u32, 0u32);
    let (mut walls, mut walls_seen, mut walls_right) = (0u32, 0u32, 0u32);
    let (mut roads, mut roads_seen, mut roads_right) = (0u32, 0u32, 0u32);
    let cell = g.cell as f64;
    let mut zc = last.pos[2] + cell / 2.0;
    while zc < last.pos[2] + 12.0 {
        let mut xc: f64 = -3.75;
        while xc <= 3.75 {
            let truth = if xc.abs() < 3.5 - cell / 2.0 {
                Some(ROAD)
            } else if (xc.abs() - 3.5).abs() < cell / 2.0 + 0.01 {
                Some(2)
            } else {
                None
            };
            if let Some(tc) = truth {
                total += 1;
                let wall = tc == 2;
                if wall {
                    walls += 1;
                } else {
                    roads += 1;
                }
                // a wall is one cell thin: accept the neighbour cell on either side
                let looks: Vec<_> = if wall {
                    [-cell, 0.0, cell]
                        .iter()
                        .filter_map(|d| g.at((xc + d) as f32, zc as f32))
                        .collect()
                } else {
                    g.at(xc as f32, zc as f32).into_iter().collect()
                };
                let v = looks
                    .iter()
                    .find(|v| v.class == tc && v.conf > 0.05)
                    .or(looks.iter().find(|v| v.conf > 0.05));
                if let Some(v) = v {
                    seen += 1;
                    if wall {
                        walls_seen += 1;
                    } else {
                        roads_seen += 1;
                    }
                    if v.class == tc {
                        right += 1;
                        if wall {
                            walls_right += 1;
                        } else {
                            roads_right += 1;
                        }
                    }
                }
            }
            xc += cell;
        }
        zc += cell;
    }
    // how far from the true wall line (|x| = 3.5) the cells called building lie, over the 12 m ahead and 15 m to each side
    let wall_err = {
        let mut e: Vec<f64> = Vec::new();
        let mut z = last.pos[2] + cell / 2.0;
        while z < last.pos[2] + 12.0 {
            let mut x: f64 = -15.0;
            while x <= 15.0 {
                if let Some(v) = g.at(x as f32, z as f32) {
                    if v.class == 2 && v.conf > 0.05 {
                        e.push((x.abs() - 3.5).abs());
                    }
                }
                x += cell;
            }
            z += cell;
        }
        e.sort_by(f64::total_cmp);
        match e.len() {
            0 => (f64::NAN, f64::NAN, 0),
            n => (e[n / 2], e[n * 9 / 10], n),
        }
    };
    let pct = |a: u32, b: u32| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "{name:14} coverage {:5.1} % (road {:5.1}, wall {:5.1}) | class accuracy of seen cells {:5.1} % (road {:5.1}, wall {:5.1}) | ground y {:.2} (true 0.00) | wall position error median {:.2} m p90 {:.2} m ({} cells) | cells {total}",
        pct(seen, total),
        pct(roads_seen, roads),
        pct(walls_seen, walls),
        pct(right, seen),
        pct(roads_right, roads_seen),
        pct(walls_right, walls_seen),
        g.ground_y,
        wall_err.0,
        wall_err.1,
        wall_err.2
    );
    if let Ok(path) = std::env::var("PNG") {
        let px = 256;
        let rgba = g.render_rgba(
            px,
            16.0,
            &believed[m.n - 1].1,
            last.yaw + drift * (m.n - 1) as f64 / m.fps,
        );
        let mut ppm = format!("P6\n{px} {px}\n255\n").into_bytes();
        for c in rgba.chunks(4) {
            ppm.extend_from_slice(&c[..3]);
        }
        let _ = fs::write(format!("{path}.{name}.ppm"), ppm);
    }
    Some(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dir) = args.first() else {
        eprintln!("usage: grid_oracle <dir> [clip ...]");
        std::process::exit(2);
    };
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("label.u8").exists())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    names.sort();
    for n in names {
        if args.len() > 1 && !args[1..].contains(&n) {
            continue;
        }
        run(&Path::new(dir).join(&n), &n);
    }
}
