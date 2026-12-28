"""Speed and agreement of arm-model variants on real row strips of both clips.

    python experiments/arms/bench_arm_model.py [model ...]     # default: best.pt and best_openvino_model

Per model: ms per strip, arms found; against the first model: arms matched (mask IoU >= .5) and their mean IoU.
"""
import sys, json, time
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)
import cv2, numpy as np
from ultralytics import YOLO
from make_arm_frames import crop_rows

W = rf"{ROOT}\runs\arms\v1\weights"
models = sys.argv[1:] or [rf"{W}\best.pt", rf"{W}\best_openvino_model"]
strips = []
for clip in ("20261223-135927", "20261223-135849"):
    cfg = json.load(open(rf"{ROOT}\configs\stations_config_{clip}.json", encoding="utf-8"))
    cap = cv2.VideoCapture(rf"{ROOT}\{cfg['video_source']}")
    fps, h = cap.get(5), int(cap.get(4))
    ys = crop_rows(cfg, h)
    for t in np.arange(62, 118, 4.):                            # inside the eye-checked minutes (not trained on)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        for row in ("top", "bot"):
            strips.append(f[ys[row][0]:ys[row][1]].copy())
print(len(strips), "strips")


def run(path):
    m = YOLO(path, task="segment")
    for s in strips[:3]:
        m.predict(s, imgsz=(224, 1120), conf=.25, device="cpu", verbose=False)    # warm up
    out, t0 = [], time.perf_counter()
    for s in strips:
        r = m.predict(s, imgsz=(224, 1120), conf=.25, device="cpu", verbose=False, retina_masks=True)[0]
        ms = [] if r.masks is None else [k[:s.shape[0], :s.shape[1]] for k in r.masks.data.cpu().numpy().astype(bool)]
        out.append(ms)
    return (time.perf_counter() - t0) / len(strips) * 1000, out


def agree(a, b):
    ious = []
    for ma, mb in zip(a, b):
        used = set()
        for x in ma:
            best, bj = 0, None
            for j, y in enumerate(mb):
                if j in used:
                    continue
                u = (x | y).sum()
                iou = (x & y).sum() / u if u else 0
                if iou > best:
                    best, bj = iou, j
            if best >= .5:
                used.add(bj)
                ious.append(best)
    return len(ious), float(np.mean(ious)) if ious else 0.


ref = None
for p in models:
    ms, out = run(p)
    n = sum(map(len, out))
    line = f"{_Path(p).name:28s} {ms:6.1f} ms/strip  ({1000 / ms:4.1f} strips/s)  arms {n}"
    if ref is None:
        ref = out
    else:
        k, iou = agree(ref, out)
        line += f"  matched {k}/{sum(map(len, ref))} mean IoU {iou:.3f}"
    print(line, flush=True)
