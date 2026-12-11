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

/// z of the first right-wall cell column that is tracked, and how many.
const WALL_Z0: f64 = 4.0;
const WALL_N: usize = 80;

/// The mean grey of the wall tiles between 0.5 and 3.5 m for each cell column along the right wall (x = 3.5), None when unseen.
fn wall_row(g: &Grid) -> Vec<Option<f32>> {
    let cell = g.cell as f64;
    (0..WALL_N)
        .map(|k| {
            let z = WALL_Z0 + (k as f64 + 0.5) * cell * (12.0 / (WALL_N as f64 * cell)).max(1.0);
            // the wall is one cell thin: take the neighbour cell that holds tiles
            [-1.0, 0.0, 1.0].iter().find_map(|d| {
                let t = g.wall_tiles_of(g.lattice_of((3.5 + d * cell) as f32, z as f32));
                let (a, b) = ((0.5 / cell) as usize, (3.5 / cell) as usize);
                let v: Vec<f32> = t
                    .iter()
                    .take(b)
                    .skip(a)
                    .flatten()
                    .map(|c| c[0] as f32)
                    .collect();
                (v.len() >= 3).then(|| v.iter().sum::<f32>() / v.len() as f32)
            })
        })
        .collect()
}

fn wall_stability(
    series: &[Vec<Option<f32>>],
    cam_z: &[f64],
    cell: f64,
    g: &Grid,
) -> (f64, f64, f64, usize) {
    let step = (12.0 / (WALL_N as f64 * cell)).max(1.0) * cell;
    let (mut stab, mut tv, mut n) = (0.0f64, 0.0f64, 0usize);
    for k in 0..WALL_N {
        // the first picture that shows the cell (a wall 3.5 m to the side leaves the view before the camera is within 4 m of it)
        let _ = cam_z;
        let Some(t0) = series.iter().position(|row| row[k].is_some()) else {
            continue;
        };
        let (t1, last) = (t0 + 3, series.len() - 1);
        if t1 >= last {
            continue;
        }
        let (Some(a), Some(e)) = (series[t1][k], series[last][k]) else {
            continue;
        };
        stab += (e - a).abs() as f64;
        let mut prev = a;
        for row in &series[t1 + 1..] {
            if let Some(v) = row[k] {
                tv += (v - prev).abs() as f64;
                prev = v;
            }
        }
        n += 1;
    }
    // contrast between vertically neighbouring tiles at the end, over all wall cells within the 12 m
    let mut c = (0.0f64, 0usize);
    for k in 0..WALL_N {
        let z = WALL_Z0 + (k as f64 + 0.5) * step;
        for d in [-1.0, 0.0, 1.0] {
            let t = g.wall_tiles_of(g.lattice_of((3.5 + d * cell) as f32, z as f32));
            for w in t.windows(2) {
                if let (Some(a), Some(b)) = (w[0], w[1]) {
                    c.0 += (a[0] as f64 - b[0] as f64).abs();
                    c.1 += 1;
                }
            }
        }
    }
    (
        stab / n.max(1) as f64,
        tv / n.max(1) as f64,
        c.0 / c.1.max(1) as f64,
        n,
    )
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
    let dyn_noise = std::env::var("NOISEDYN").is_ok();
    let squeeze = std::env::var("SQUEEZE").is_ok();
    let stale = env_f("STALE", 0.0) as usize;
    // surface -> Cityscapes class: ground is road, walls are buildings, sky is sky
    let map = [birdseye_core::grid::SKY, ROAD, 2, 2, 2];
    let fsz = m.dw * m.dh;
    // CELL=<m> sets the cell size (the window stays at most 400 cells)
    let cell_m = env_f("CELL", 0.25) as f32;
    let mut g = Grid::new(((40.0 / cell_m) as usize).min(400), cell_m, 1.4);
    // COLOUR=1: the picture's grey values (gray.u8, full size) at the depth grid's size are the cell colours, to look at the ground texture
    let gray: Option<Vec<u8>> = std::env::var("COLOUR")
        .ok()
        .and_then(|_| fs::read(dir.join("gray.u8")).ok());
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
    // per picture: the mean grey of every right-wall cell column (None while unseen), indexed from z = 4 m in cells
    let mut wall_series: Vec<Vec<Option<f32>>> = Vec::new();
    let mut wall_cam_z: Vec<f64> = Vec::new();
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
                // NOISEDYN=1: the noise pattern changes from picture to picture, as a network's errors do
                let ph = if dyn_noise { 1.3 * i as f32 } else { 0.0 };
                let wob = 1.0
                    + noise as f32
                        * ((0.07 * x + 0.11 * y + ph).sin() * 0.7
                            + (0.031 * x - 0.05 * y - 0.7 * ph).cos() * 0.3);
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
        // the right wall's cells: the mean grey of their tiles between 0.5 and 3.5 m, after every picture (stability of what is shown)
        let rgb: Option<Vec<u8>> = gray.as_ref().map(|gr| {
            let fr = &gr[i * m.w * m.h..(i + 1) * m.w * m.h];
            let (sx, sy) = (m.w / m.dw, m.h / m.dh);
            let mut out = vec![0u8; m.dw * m.dh * 3];
            for y in 0..m.dh {
                for x in 0..m.dw {
                    let mut sum = 0u32;
                    for yy in 0..sy {
                        for xx in 0..sx {
                            sum += fr[(y * sy + yy) * m.w + x * sx + xx] as u32;
                        }
                    }
                    let v = (sum / (sx * sy) as u32) as u8;
                    out[(y * m.dw + x) * 3..(y * m.dw + x) * 3 + 3].fill(v);
                }
            }
            out
        });
        // HIRES=1: the ground reads the full-size picture instead of the depth grid's copy
        let full: Option<Vec<u8>> = (std::env::var("HIRES").is_ok())
            .then_some(gray.as_ref())
            .flatten()
            .map(|gr| {
                gr[i * m.w * m.h..(i + 1) * m.w * m.h]
                    .iter()
                    .flat_map(|&v| [v, v, v])
                    .collect()
            });
        g.integrate_full(
            &d,
            &lab,
            (m.dw, m.dh),
            m.hfov,
            (m.w as f64, m.h as f64),
            &rb,
            &pb,
            t as f32,
            rgb.as_deref(),
            full.as_deref().map(|f| (f, m.w, m.h)),
        );
        if gray.is_some() {
            wall_series.push(wall_row(&g));
            wall_cam_z.push(pb[2]);
        }
    }
    // wall colour stability: for each cell of the right wall that came within 4 m, how much its colour still changed after that
    if gray.is_some() {
        let (stab, tv, contrast, n) = wall_stability(&wall_series, &wall_cam_z, g.cell as f64, &g);
        println!(
            "wall colours {name}: after a cell is first seen its colour still moved by {stab:.2} (end against 3 pictures after it) and {tv:.2} in total variation per cell, tile contrast at the end {contrast:.2}, {n} cells"
        );
    }
    // ground texture isotropy: the true texture is noise, so neighbouring cells differ as much along the road as across it.
    // Cells that have a near view (seen from at most 4 m) and cells that only have a far view (8 m and more) are measured apart.
    if gray.is_some() {
        let lastz = poses[m.n - 1].pos[2];
        let cell = g.cell as f64;
        // (colour, has a near view)
        let grey = |x: f64, z: f64| -> Option<(f32, bool)> {
            let s = g.sample(g.lattice_of(x as f32, z as f32))?;
            if s.class != ROAD {
                return None;
            }
            match (
                s.near.filter(|_| s.near_w >= 2.0),
                s.far.filter(|_| s.far_w >= 2.0),
            ) {
                (Some(c), _) => Some((c[0], true)),
                (None, Some(c)) => Some((c[0], false)),
                _ => None,
            }
        };
        for (label, near) in [("near", true), ("far only", false)] {
            let (mut sz, mut nz, mut sx, mut nx) = (0.0f64, 0u32, 0.0f64, 0u32);
            let mut z = poses[0].pos[2] + 4.0;
            while z < lastz + 12.0 {
                let mut x = -3.0;
                while x < 3.0 {
                    let a = grey(x, z).filter(|c| c.1 == near);
                    if let (Some(a), Some(b)) = (a, grey(x, z + cell).filter(|c| c.1 == near)) {
                        sz += (a.0 - b.0).abs() as f64;
                        nz += 1;
                    }
                    if let (Some(a), Some(b)) = (a, grey(x + cell, z).filter(|c| c.1 == near)) {
                        sx += (a.0 - b.0).abs() as f64;
                        nx += 1;
                    }
                    x += cell;
                }
                z += cell;
            }
            println!(
                "ground texture {name} ({label} cells): mean step along the road {:.2} ({nz} pairs), across {:.2} ({nx} pairs), ratio {:.2}",
                sz / nz.max(1) as f64,
                sx / nx.max(1) as f64,
                (sz / nz.max(1) as f64) / (sx / nx.max(1) as f64).max(1e-9)
            );
        }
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
