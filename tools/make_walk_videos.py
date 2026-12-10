#!/usr/bin/env python3
"""Oracle for the Replay page: a walk through a textured street (ground, two side walls, far wall) with EXACTLY known camera motion.
   python3 tools/make_walk_videos.py <outDir>        (needs numpy, PIL, ffmpeg; about 1 minute)
True horizontal field of view is 70 degrees, the page's default, so truth and measurement can be compared directly.
Clips (portrait 360x640, 24 fps, 10 s) and the TRUE net yaw / pitch (right and up positive):
  walk_straight   walk 1.4 m/s, camera level, pointing along the walk            yaw 0   pitch 0
  walk_down       same, camera pitched 20 deg down                               yaw 0   pitch 0 (relative to the start)
  walk_side       same, camera yawed 25 deg off the walking direction            yaw 0   pitch 0
  walk_pan        walk + steady pan of 60 deg to the right over the 10 s         yaw +60 pitch 0
  pan_only        no walking, same 60 deg pan                                    yaw +60 pitch 0
  walk_sway       walk + hand sway: yaw +-3, pitch +-2, roll +-4 deg at 1.8 Hz    yaw 0   pitch 0
  flat_wall       0.6 m/s towards ONE flat wall (12 m away), camera 25 deg off the walking direction    yaw 0   pitch 0
                  (the hard case: with no depth variation, rotation and forward motion look alike)
Prints truth.json next to the videos.
With DUMP=1 each clip also gets a directory <name>/ for the ego-motion oracle (crates/core/src/bin/ego_oracle.rs): gray.u8 (the frames AFTER the
H.264 round trip, 8 bit luma, n x H x W), depth.f32 (exact z-depth in metres, quarter resolution, 0 = sky, n x H/4 x W/4), label.u8 (surface seen per pixel at the same resolution: 0 sky, 1 ground, 2 left wall, 3 right wall, 4 far wall), pose.json (per frame
camera position and yaw/pitch/roll in degrees, the same convention as render()), meta.json."""
import json, math, os, subprocess, sys
import numpy as np

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
W, H, FPS, SECS, HFOV = 360, 640, 24, 10, 70.0
F = (W / 2) / math.tan(math.radians(HFOV) / 2)
rng = np.random.default_rng(7)


def texture(n=512):
    """tileable colour noise with detail at several scales"""
    img = np.zeros((n, n, 3))
    for c in range(3):
        acc = np.zeros((n, n))
        spec = np.fft.fft2(rng.normal(size=(n, n)))
        fx = np.fft.fftfreq(n)[:, None]
        fy = np.fft.fftfreq(n)[None, :]
        r = np.sqrt(fx ** 2 + fy ** 2) + 1e-6
        for k, wgt in [(0.02, 1.0), (0.06, 0.8), (0.15, 0.6), (0.35, 0.4)]:
            acc += wgt * np.real(np.fft.ifft2(spec * np.exp(-(r / k) ** 2)))
        acc = (acc - acc.mean()) / acc.std()
        img[:, :, c] = np.clip(128 + 45 * acc, 0, 255)
    return img


TEX = [texture(), texture(), texture(), texture()]  # ground, left wall, right wall, far wall
TEXN = TEX[0].shape[0]
CELL = 0.25  # metres per texel


def sample(tex, a, b):
    x, y = a / CELL, b / CELL
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    g = lambda xx, yy: tex[yy % TEXN, xx % TEXN]
    return (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy


u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
D0 = np.stack([(u - W / 2) / F, -(v - H / 2) / F, np.ones_like(u)], -1)  # camera rays, x right, y up, z forward


def rot(yaw, pitch, roll):
    """camera-to-world rotation; yaw right, pitch DOWN, roll clockwise (degrees)"""
    y, p, r = map(math.radians, (yaw, pitch, roll))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])  # positive pitch looks down
    Rz = np.array([[math.cos(r), math.sin(r), 0], [-math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def render(pos, yaw, pitch, roll, flat=False):
    d = D0 @ rot(yaw, pitch, roll).T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    big = 1e9
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[..., 1] < -1e-6, -pos[1] / d[..., 1], big)
        tl = np.where(d[..., 0] < -1e-6, (-3.5 - pos[0]) / d[..., 0], big)
        tr = np.where(d[..., 0] > 1e-6, (3.5 - pos[0]) / d[..., 0], big)
        tf = np.where(d[..., 2] > 1e-6, ((12.0 if flat else 40.0) - pos[2]) / d[..., 2], big)
        if flat:
            tg, tl, tr = (np.full_like(tf, big),) * 3
    ts = np.stack([tg, tl, tr, tf], -1)
    which = ts.argmin(-1)
    t = ts.min(-1)
    P = pos + d * t[..., None]
    img = np.zeros((H, W, 3))
    img += 0  # sky stays black-ish blue below
    ok = np.ones((H, W), bool)
    # walls are 6 m high: above that, sky
    ok &= ~((which > 0) & (P[..., 1] > 6.0))
    ok &= ~(which == 0) | (t < 1e8)
    zdepth = np.where(ok, t / np.linalg.norm(D0, axis=-1), 0.0)
    for k, (a, b) in enumerate([(P[..., 0], P[..., 2]), (P[..., 2], P[..., 1]), (P[..., 2], P[..., 1]), (P[..., 0], P[..., 1])]):
        m = (which == k) & ok
        if m.any():
            img[m] = sample(TEX[k], a[m], b[m])
    img[~ok] = (70, 90, 130)
    label = np.where(ok, which + 1, 0).astype(np.uint8)  # 0 sky, 1 ground, 2 left wall, 3 right wall, 4 far wall
    return np.clip(img, 0, 255).astype(np.uint8), zdepth, label


def clip(name, speed, yaw_f, pitch_f, roll_f=lambda t: 0.0, flat=False):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", f"{out}/{name}.mp4"], stdin=subprocess.PIPE)
    dump = os.environ.get("DUMP")
    depths, poses, labels = [], [], []
    for i in range(FPS * SECS + 1):
        t = i / FPS
        pos = np.array([0.0, 1.4, speed * t])
        img, z, lab = render(pos, yaw_f(t), pitch_f(t), roll_f(t), flat)
        p.stdin.write(img.tobytes())
        if dump:
            depths.append(z[::4, ::4].astype(np.float32))
            labels.append(lab[::4, ::4])
            poses.append({"pos": pos.tolist(), "yaw": yaw_f(t), "pitch": pitch_f(t), "roll": roll_f(t)})
    p.stdin.close()
    p.wait()
    if dump:
        d = f"{out}/{name}"
        os.makedirs(d, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{out}/{name}.mp4", "-f", "rawvideo", "-pix_fmt", "gray", f"{d}/gray.u8"], check=True)
        np.stack(depths).tofile(f"{d}/depth.f32")
        np.stack(labels).tofile(f"{d}/label.u8")
        json.dump(poses, open(f"{d}/pose.json", "w"))
        json.dump({"w": W, "h": H, "fps": FPS, "n": len(poses), "hfov": HFOV, "dw": W // 4, "dh": H // 4}, open(f"{d}/meta.json", "w"))


sway = lambda amp, ph: (lambda t: amp * math.sin(2 * math.pi * 1.8 * t + ph))
only = os.environ.get("ONLY")  # ONLY=flat_wall renders just that clip
CLIPS = {
    "walk_straight": dict(speed=1.4, yaw=lambda t: 0.0, pitch=lambda t: 0.0, truth=(0, 0)),
    "walk_down": dict(speed=1.4, yaw=lambda t: 0.0, pitch=lambda t: 20.0, truth=(0, 0)),
    "walk_side": dict(speed=1.4, yaw=lambda t: 25.0, pitch=lambda t: 0.0, truth=(0, 0)),
    "walk_pan": dict(speed=1.4, yaw=lambda t: 6.0 * t, pitch=lambda t: 0.0, truth=(60, 0)),
    "pan_only": dict(speed=0.0, yaw=lambda t: 6.0 * t, pitch=lambda t: 0.0, truth=(60, 0)),
    "walk_sway": dict(speed=1.4, yaw=sway(3, 0.0), pitch=sway(2, 1.0), roll=sway(4, 2.0), truth=(0, 0)),
    "flat_wall": dict(speed=0.6, yaw=lambda t: 25.0, pitch=lambda t: 0.0, flat=True, truth=(0, 0)),
}
truth = {}
for name, c in CLIPS.items():
    truth[name] = {"yaw": c["truth"][0], "pitch": c["truth"][1]}
    if only in (None, name):
        clip(name, c["speed"], c["yaw"], c["pitch"], c.get("roll", lambda t: 0.0), c.get("flat", False))
json.dump(truth, open(f"{out}/truth.json", "w"), indent=1)
print("wrote", sorted(truth) if only is None else only)
