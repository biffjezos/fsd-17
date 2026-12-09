#!/usr/bin/env python3
"""Compare a recording made by tools/test_recorder.mjs with what the test injected, and the log with the video.

    python3 tools/check_recording.py <outDir>

Prints PASS/FAIL per check and exits non-zero if any fails. Standard library + ffprobe only.
"""
import glob
import json
import os
import subprocess
import sys

d = sys.argv[1]
log_path = glob.glob(os.path.join(d, "ride-*.jsonl"))[0]
vid_path = [p for p in glob.glob(os.path.join(d, "ride-*")) if not p.endswith(".jsonl")][0]
truth = json.load(open(os.path.join(d, "injected.json")))
recs = [json.loads(l) for l in open(log_path) if l.strip()]
by = {}
for r in recs:
    by.setdefault(r["k"], []).append(r)

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))


meta = by["meta"][0]
check("header present, version 1", meta["v"] == 1, f"{meta['video_mime']} {meta['video_w']}x{meta['video_h']} @ {meta['video_fps']}")

# ---- IMU: every injected event is in the log, same timestamp, same values, nothing extra
inj = truth["injected"]["motion"]
imu = by.get("imu", [])
log_t = {round(r["t"], 3): r for r in imu}
missing = [m for m in inj if round(m["t"], 3) not in log_t]
check("every injected IMU event was logged", not missing, f"{len(inj)} injected, {len(imu)} logged, {len(missing)} missing")
inj_t = {round(m["t"], 3) for m in inj}
extra = [r for r in imu if round(r["t"], 3) not in inj_t]
# Chrome itself sends one all-null event when it has no sensor behind the API; that is the only extra we accept.
check("the only non-injected IMU events are the browser's own empty ones", len(extra) <= 1 and all(r["rot"] in (None, [None] * 3) and r["acc"] is None and r["acg"] is None for r in extra), f"{len(extra)} extra")
imu = [r for r in imu if round(r["t"], 3) in inj_t]
worst = 0.0
for m in inj:
    r = log_t.get(round(m["t"], 3))
    if r and r["rot"]:
        worst = max(worst, abs(r["rot"][0] - m["alpha"]), abs(r["rot"][1] - m["beta"]), abs(r["rot"][2] - m["gamma"]))
check("gyro values unchanged", worst < 1e-9, f"max abs difference {worst:.2e} deg/s")
acc_ok = all(r["acg"] and abs(r["acg"][1] - 9.9) < 1e-9 and r["acc"] and abs(r["acc"][2] - 0.3) < 1e-9 for r in imu)
check("accelerometer (with and without gravity) values unchanged", acc_ok)
ts = [r["t"] for r in imu]
check("IMU timestamps strictly increasing", all(b > a for a, b in zip(ts, ts[1:])))
lat = sorted(r["tr"] - r["t"] for r in imu)
check("handler latency is small", lat[len(lat) // 2] < 5.0, f"median {lat[len(lat) // 2]:.3f} ms, max {lat[-1]:.3f} ms")

# ---- orientation
inj_o = truth["injected"]["ori"]
ori_all = [r for r in by.get("ori", []) if r["absolute"]]
inj_ot = {round(m["t"], 3) for m in inj_o}
ori = [r for r in ori_all if round(r["t"], 3) in inj_ot]
ori_extra = [r for r in ori_all if round(r["t"], 3) not in inj_ot]
check("every injected orientation event was logged, same values", len(ori) == len(inj_o) and all(abs(r["a"] - m["a"]) < 1e-9 for r, m in zip(ori, inj_o)), f"{len(inj_o)} injected, {len(ori)} logged")
check("the only non-injected orientation events are the browser's own empty ones", len(ori_extra) <= 1 and all(r["a"] is None and r["b"] is None and r["g"] is None for r in ori_extra), f"{len(ori_extra)} extra")

# ---- GPS: fixes arrive, carry the injected coordinates, mapped onto the performance clock
gps = by.get("gps", [])
check("GPS fixes logged", len(gps) >= len(truth["gpsTruth"]) - 1, f"{len(gps)} fixes for {len(truth['gpsTruth'])} position changes")
seen = {(round(g["lat"], 6), round(g["lon"], 6)) for g in gps}
want = {(round(g["latitude"], 6), round(g["longitude"], 6)) for g in truth["gpsTruth"]}
check("GPS coordinates match what was set", len(seen & want) >= len(want) - 1, f"{len(seen & want)} of {len(want)}")
if gps:
    off = [g["t"] + meta["time_origin_ms"] - g["epoch_ms"] for g in gps]
    check("GPS epoch time maps to the performance clock", max(abs(o) for o in off) < 1e-3)
    gap = [g["tr"] - g["t"] for g in gps]
    check("GPS fix time is not in the future", min(gap) > -50, f"handler minus fix time: min {min(gap):.0f} ms, max {max(gap):.0f} ms")

# ---- marks and notes
check("mark button logged", len(by.get("mark", [])) == 1)
notes = [n["text"] for n in by.get("note", [])]
print("notes:", notes if notes else "none")
print("(known test-environment artefacts: 'gps error 2' alternates with every emulated position update, also in a page with no")
print(" recorder code at all; 'wake lock refused' because headless has no wake-lock permission.)")

# ---- video vs frame log
p = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,nb_read_frames,duration,r_frame_rate", "-of", "json", vid_path], capture_output=True, text=True)
v = json.loads(p.stdout)["streams"][0] if p.returncode == 0 else None
check("video file decodes", v is not None, p.stderr.strip()[:200])
fr = by.get("frame", [])
if v:
    nv = int(v["nb_read_frames"])
    print(f"video: {v['codec_name']} {v['width']}x{v['height']} {v['nb_read_frames']} frames, {float(v.get('duration') or 0):.2f} s")
    check("frame log and video agree on the number of frames", abs(nv - len(fr)) <= 2, f"video {nv}, log {len(fr)} (difference {nv - len(fr)})")
ft = [f["t"] for f in fr]
check("frame callback times strictly increasing", all(b > a for a, b in zip(ft, ft[1:])))
cts = [f for f in fr if f["ct"] is not None]
check("browser provided capture times", len(cts) > 0, f"{len(cts)} of {len(fr)} frames have captureTime")
if cts:
    dl = sorted(f["t"] - f["ct"] for f in cts)
    print(f"capture-to-callback latency: median {dl[len(dl)//2]:.1f} ms, min {dl[0]:.1f}, max {dl[-1]:.1f}")
span = (max(ft) - min(ft)) / 1000 if ft else 0
print(f"frame rate in the log {len(fr)/span:.1f}/s over {span:.1f} s")

sys.exit(1 if fails else 0)
