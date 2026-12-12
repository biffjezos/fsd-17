"""Picture formats for the compute server: size against the effect on depth and segmentation.

WRITTEN BEFORE THE RUN.
Question (Biff): which format keeps the source quality at the smallest size when the phone sends the camera picture and the server
resizes it for the networks? Compared: JPEG 4:2:0 (q60/80/90), JPEG 4:4:4 (q90/95), WebP lossy (q60/80/90), WebP lossless, AVIF (q60/80), H.264
(all-intra, and normal video with P frames, crf 23 and 28) on the same pictures.
Sources (8): three DIODE frames (clean camera pictures, q100 4:4:4 JPEG as stored in frame_pics), three frames of the Munich walking video
(854x480, already H.264) and two of the portrait clip long.mp4 (360x640). NO real raw phone frame is available here: sizes of pictures that came out of a
video codec are lower than those of a raw camera frame (noise), so the sizes are a LOWER bound for a phone; sizes are reported per megapixel and scaled to
720x1280 (0.9216 MP).
Quality = what the networks see. Reference = the unencoded picture. Depth: outdoor Small 518 (engine nn_run, area-average squash to 518x518, ImageNet
normalisation); segmentation: SegFormer 384x768 (768x384 for portrait). The server's own resize is replaced here by PIL BOX, the same for reference and variant.
Limits (the earlier rounds', unchanged): on EVERY picture depth median |diff|/ref <= 0.5 %, p95 <= 4 %, class agreement >= 98.5 %. A format "passes" only if
all its pictures pass. Size is reported, not limited.
Predictions: lossless WebP gives exactly 0 difference; JPEG/WebP/AVIF at 4:2:0 fail at least the class limit on some picture (round 1 and 2 of the FSDP test said
4:2:0 chroma costs 1-7 % depth); JPEG 4:4:4 q95 passes the depth limits; H.264 at crf 23 fails; the smallest format that passes is a 4:4:4 JPEG at q90 or
above, about 3-4x smaller than the lossless picture. Where the prediction is wrong, the log says so.
"""
import io, os, subprocess, sys, json, glob, struct
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

SP = '/tmp/claude-0/s/466049834454/scratchpad'
W = f'{SP}/fmt/work'; os.makedirs(W, exist_ok=True)
NN = '/home/user/fsd-17/target/release/nn_run'
M = f'{SP}/srvmodels'
DEPTH = (f'{M}/depth_outdoor_small_518.onnx', f'{M}/depth_anything_v2_metric_outdoor_small.safetensors')
SEG = f'{M}/segformer_cityscapes_b0.onnx'
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def sh(*a):
    subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def frame_of(clip, t, n, out):
    # frame n of the 2 s window starting at t, decoded, as png
    seg = f'{W}/{os.path.basename(out)}.seg.mkv'
    sh('ffmpeg', '-y', '-ss', str(t), '-t', '2', '-i', clip, '-an', '-c:v', 'ffv1', seg)
    sh('ffmpeg', '-y', '-i', seg, '-vf', f'select=eq(n\\,{n})', '-frames:v', '1', '-vsync', '0', out)
    return seg

sources = {}  # name -> dict(rgb, clip_seg)
for i in (0, 1, 2):
    sources[f'dio{i}'] = dict(rgb=np.array(Image.open(f'{SP}/frame_pics/diode{i}.jpg').convert('RGB')), seg=None)
for name, clip, t in (('mun3', f'{SP}/munich/in.mp4', 3), ('mun9', f'{SP}/munich/in.mp4', 9), ('mun15', f'{SP}/munich/in.mp4', 15),
                      ('lng20', f'{SP}/long.mp4', 20), ('lng50', f'{SP}/long.mp4', 50)):
    png = f'{W}/{name}.png'
    seg = frame_of(clip, t, 30, png)
    sources[name] = dict(rgb=np.array(Image.open(png).convert('RGB')), seg=seg)

def enc_still(rgb, fmt):
    im = Image.fromarray(rgb); b = io.BytesIO()
    k, q = fmt
    if k == 'jpg420': im.save(b, 'JPEG', quality=q, subsampling=2)
    elif k == 'jpg444': im.save(b, 'JPEG', quality=q, subsampling=0)
    elif k == 'webp': im.save(b, 'WEBP', quality=q, method=4)
    elif k == 'webpll': im.save(b, 'WEBP', lossless=True)
    elif k == 'png': im.save(b, 'PNG', compress_level=6)
    elif k == 'avif': im.save(b, 'AVIF', quality=q, speed=6)
    data = b.getvalue()
    return len(data), np.array(Image.open(io.BytesIO(data)).convert('RGB'))

def enc_video(seg, name, crf, intra):
    out = f'{W}/{name}_{"i" if intra else "p"}{crf}.mp4'
    g = '1' if intra else '30'
    sh('ffmpeg', '-y', '-i', seg, '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-crf', str(crf), '-g', g, '-pix_fmt', 'yuv420p', out)
    png = out + '.png'
    sh('ffmpeg', '-y', '-i', out, '-vf', 'select=eq(n\\,30)', '-frames:v', '1', '-vsync', '0', png)
    total = os.path.getsize(out)
    # bytes of the frame itself: whole file / frames (60 frames in the 2 s window at the clip's rate)
    nfr = int(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', out]).decode().strip().rstrip(','))
    return total / nfr, np.array(Image.open(png).convert('RGB'))

def nn_input(rgb, h, w):
    im = Image.fromarray(rgb).resize((w, h), Image.BOX)
    a = (np.asarray(im, np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])

def run(job):
    key, kind, arr = job
    inp = f'{W}/{key}.{kind}.in'; out = f'{W}/{key}.{kind}.out'
    arr.astype('<f4').tofile(inp)
    if kind == 'd':
        sh(NN, DEPTH[0], inp, '1,3,518,518', out, DEPTH[1])
    else:
        sh(NN, SEG, inp, ','.join(map(str, arr.shape)), out)
    os.remove(inp)
    return key, kind, np.fromfile(out, '<f4')

fmts = [('jpg420', 60), ('jpg420', 80), ('jpg420', 90), ('jpg444', 90), ('jpg444', 95), ('webp', 60), ('webp', 80), ('webp', 90),
        ('avif', 60), ('avif', 80), ('webpll', 0), ('png', 0)]
vids = [('h264 all-intra', 23, True), ('h264 all-intra', 28, True), ('h264 video P', 23, False), ('h264 video P', 28, False)]

variants = {}  # (src, label) -> (bytes, rgb)
for s, d in sources.items():
    rgb = d['rgb']
    variants[(s, 'reference')] = (rgb.nbytes, rgb)
    for f in fmts:
        variants[(s, f'{f[0]} q{f[1]}' if f[1] else f[0])] = enc_still(rgb, f)
    if d['seg']:
        for lab, crf, intra in vids:
            variants[(s, f'{lab} crf{crf}')] = enc_video(d['seg'], s, crf, intra)
print('encoded', len(variants), 'variants', flush=True)

jobs = []
for (s, lab), (n, rgb) in variants.items():
    key = f'{s}__{lab}'.replace(' ', '_')
    portrait = rgb.shape[0] > rgb.shape[1]
    jobs.append((key, 'd', nn_input(rgb, 518, 518)))
    jobs.append((key, 's', nn_input(rgb, 768, 384) if portrait else nn_input(rgb, 384, 768)))
res = {}
with ThreadPoolExecutor(4) as ex:
    for i, (k, kind, o) in enumerate(ex.map(run, jobs)):
        res[(k, kind)] = o
        if i % 20 == 0: print('ran', i, '/', len(jobs), flush=True)

def key_of(s, lab): return f'{s}__{lab}'.replace(' ', '_')
rows = {}
for (s, lab), (n, rgb) in variants.items():
    if lab == 'reference': continue
    rd = res[(key_of(s, 'reference'), 'd')]; d = res[(key_of(s, lab), 'd')]
    rel = np.abs(d - rd) / rd
    rs = res[(key_of(s, 'reference'), 's')]; ss = res[(key_of(s, lab), 's')]
    c = 19
    agree = float((rs.reshape(c, -1).argmax(0) == ss.reshape(c, -1).argmax(0)).mean())
    mp = rgb.shape[0] * rgb.shape[1] / 1e6
    rows.setdefault(lab, []).append(dict(src=s, kb720=n / mp * 0.9216 / 1000, med=float(np.median(rel)) * 100, p95=float(np.percentile(rel, 95)) * 100, cls=agree * 100))

print(f'\n{"format":24} {"n":>2} {"KB@720x1280":>12} {"worst med %":>12} {"worst p95 %":>12} {"worst cls %":>12}  verdict')
for lab, r in rows.items():
    kb = np.mean([x['kb720'] for x in r]); wm = max(x['med'] for x in r); wp = max(x['p95'] for x in r); wc = min(x['cls'] for x in r)
    ok = wm <= 0.5 and wp <= 4 and wc >= 98.5
    print(f'{lab:24} {len(r):>2} {kb:12.0f} {wm:12.3f} {wp:12.3f} {wc:12.2f}  {"PASS" if ok else "FAIL"}')
json.dump(rows, open(f'{SP}/fmt/rows.json', 'w'), indent=1)
