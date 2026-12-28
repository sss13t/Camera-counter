"""python armtracks.py clip row -> output/arms_exp/<clip>_<row>_tracks.npz
Arm outlines (runs/arms/v1) tracked with ByteTrack over the distinct frames of one row strip. Per (frame, track):
pixels in the outer lane, far (shoulder) end, how far the outline reaches out of the lane; plus cap centres
per seat (every 3rd frame), so owners can be decided per track later."""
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
heads = np.full((total, len(ks), 2), np.nan, np.float32)
cur = np.full((len(ks), 2), np.nan, np.float32)
recs = []    # frame, track, inlane px, far x, far y, reach-out px, lane x of the hand, tip x, tip y, centre x, y
prev, t0 = None, time.time()
for i in range(total):
    ok, f = cap.read()
    if not ok:
        break
    if i % 3 == 0:
        found = finder.find(f)
        for j, k in enumerate(ks):
            c = found[k]
            if c is not None:
                cur[j] = (c[0] + c[2] / 2, c[1] + c[3] / 2 - y0)
    heads[i] = cur
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if prev is not None and float(np.mean(cv2.absdiff(g, prev))) < .3:
        continue                                               # repeated frame: the tracker sees it once
    prev = g
    s = f[y0:y1]
    r = m.track(s, imgsz=1120, conf=.25, device="cpu", verbose=False, retina_masks=True, persist=True,
                tracker="bytetrack.yaml")[0]
    if r.masks is None or r.boxes.id is None:
        continue
    for mk, tid in zip(r.masks.data.cpu().numpy().astype(bool), r.boxes.id.cpu().numpy().astype(int)):
        mk = mk[:s.shape[0], :s.shape[1]]
        ys, xs = np.nonzero(mk)
        if not len(ys):
            continue
        d = (ly0 - ys) if row == "top" else (ys - ly1)
        sel = d >= .8 * d.max()
        lane = mk[ly0:ly1]
        n = int(lane.sum())
        lx = float(np.nonzero(lane)[1].mean()) if n else np.nan
        tip = d <= d.min() + 3                                 # the hand: the end nearest the lane
        recs.append((i, tid, n, xs[sel].mean(), ys[sel].mean(), d.max(), lx, xs[tip].mean(), ys[tip].mean(),
                     xs.mean(), ys.mean()))
    if i % 500 == 0:
        print(i, total, f"{i / (time.time() - t0 + 1e-9):.1f} fps", flush=True)
np.savez_compressed(rf"{SP}\{clip}_{row}_tracks.npz", recs=np.array(recs, np.float32), heads=heads[:i + 1],
                    ids=np.array(ids), fps=fps)
print("done", len(recs))
