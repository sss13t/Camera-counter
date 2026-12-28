"""python experiments/arms/armepisodes.py clip row -> output/arms_exp/<clip>_<row>_armlane.npz: per frame and seat of the row, how many
pixels of that seat's own arm (outline's far end nearest its cap) are inside the outer lane (all of the lane)"""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json, time
sys.path.insert(0, ROOT)
import cv2, numpy as np
from ultralytics import YOLO
from main import load_config, CapFinder
from make_arm_frames import crop_rows
clip, row = sys.argv[1], sys.argv[2]
SP = rf"{ROOT}\output\arms_exp"
cfgp = rf"{ROOT}\configs\stations_config_{clip}.json"
cfg = json.loads(open(cfgp, encoding="utf-8").read())
cap = cv2.VideoCapture(rf"{ROOT}\{cfg['video_source']}")
fps, w, h, total = cap.get(5), int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
st, _ = load_config(cfgp, w, h)
ks = [k for k, s in enumerate(st) if (s.top if row == "top" else not s.top)]
ids = [st[k].id for k in ks]
finder = CapFinder(st)
m = YOLO(rf"{ROOT}\runs\arms\v1\weights\best.pt")
y0, y1 = crop_rows(cfg, h)[row]
ly0, ly1 = (int(v * h) - y0 for v in cfg["lanes"][row])
heads = [None] * len(ks)
inlane = np.zeros((total, len(ks)), np.int32)
prev, last, t0 = None, np.zeros(len(ks), np.int32), time.time()
for i in range(total):
    ok, f = cap.read()
    if not ok:
        break
    if i % 3 == 0:
        found = finder.find(f)
        for j, k in enumerate(ks):
            c = found[k]
            if c is not None:
                heads[j] = (c[0] + c[2] / 2 - 0, c[1] + c[3] / 2 - y0)
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if prev is not None and float(np.mean(cv2.absdiff(g, prev))) < .3:
        inlane[i] = last                                   # repeated frame
        continue
    prev = g
    s = f[y0:y1]
    r = m.predict(s, imgsz=1120, conf=.25, device="cpu", verbose=False, retina_masks=True)[0]
    cur = np.zeros(len(ks), np.int32)
    if r.masks is not None:
        for mk in r.masks.data.cpu().numpy().astype(bool):
            mk = mk[:s.shape[0], :s.shape[1]]
            n = int(mk[ly0:ly1].sum())
            if n == 0:
                continue
            ys, xs = np.nonzero(mk)
            d = (ly0 - ys) if row == "top" else (ys - ly1)
            sel = d >= .8 * d.max()
            fx, fy = xs[sel].mean(), ys[sel].mean()
            hs = [(np.hypot(hh[0] - fx, hh[1] - fy), j) for j, hh in enumerate(heads) if hh is not None]
            if hs:
                j = min(hs)[1]
                cur[j] = max(cur[j], n)
    inlane[i] = last = cur
    if i % 500 == 0:
        print(i, total, f"{i / (time.time() - t0 + 1e-9):.1f} fps", flush=True)
np.savez_compressed(rf"{SP}\{clip}_{row}_armlane.npz", inlane=inlane[:i + 1], ids=np.array(ids), fps=fps)
print("done")
