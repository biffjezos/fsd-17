#!/usr/bin/env python3
"""Test material with known camera motion for the Replay page (needs ffmpeg).
   python3 tools/make_pan_videos.py <still.png> <outDir>
Makes, from one still (a 654x352 picture area is cut from x=88 and padded with black bars like a Grok clip):
  pan_known.mp4        10 s, a steady pan: net yaw 79 deg at the page's default 70 deg field of view
  pan_sine.mp4         16 s, a back-and-forth pan (varying speed, needed for correlation)
  ride_match.jsonl     compass log that follows pan_sine.mp4 with a 300 ms clock offset (positive control: AGREE, lag +300)
  ride_unrelated.jsonl compass log of a different motion (negative control: DO NOT AGREE)
NOTE: pan_known is a flat picture shifted sideways, not a physical rotation: its "79 deg" follows the old centre-shift formula and the page now (correctly) reads about 65. The angle oracle is tools/make_walk_videos.py (a rendered 3D scene) and tools/check_walk_oracle.sh.
Then:  node tools/test_replay.mjs <outDir>/pan_known.mp4 - 65 6      and      node tools/test_replay.mjs <outDir>/pan_sine.mp4 <outDir>/ride_match.jsonl"""
import json, math, random, subprocess, sys, os

still, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
base = "crop=654:352:88:0,scale=1308:704,crop=654:352:'%s':0,pad=832:352:88:0:black,fps=24"
for name, secs, expr in [("pan_known", 10, "(t/10)*650"), ("pan_sine", 16, "325+300*sin(2*PI*t/8)")]:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", still, "-t", str(secs), "-vf", base % expr,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", f"{out}/{name}.mp4"], check=True)

random.seed(3)
f = (320 / 2) / math.tan(math.radians(70) / 2)   # working focal length at the assumed 70 degrees
k = 320 / 654                                      # output px -> working px
x = lambda t: 325 + 300 * math.sin(2 * math.pi * t / 8)
bearing = lambda tv: math.degrees((x(tv) - x(0)) * k / f)
meta = {"k": "meta", "v": 1, "ua": "synthetic", "time_origin_ms": 0, "start_t": 1000.0, "screen_w": 360, "screen_h": 800,
        "screen_angle": 0, "video_mime": "video/mp4", "video_w": 654, "video_h": 352, "video_fps": 24, "camera": "synthetic"}

def write(path, lag_ms, follows):
    with open(path, "w") as fh:
        fh.write(json.dumps(meta) + "\n")
        T = 0.0
        while T < 17000:
            tv = (T - lag_ms) / 1000.0
            az = (bearing(max(tv, 0)) if follows else 20 * math.sin(T / 370.0) + 10 * math.sin(T / 1130.0)) + random.gauss(0, 0.4)
            fh.write(json.dumps({"k": "ori", "t": 1000.0 + T, "tr": 1000.0 + T, "absolute": True, "src": "deviceorientationabsolute",
                                 "a": (-az) % 360, "b": 90.0, "g": 0.0}) + "\n")
            T += 16.7

write(f"{out}/ride_match.jsonl", 300, True)
write(f"{out}/ride_unrelated.jsonl", 0, False)
