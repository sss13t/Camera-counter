"""Frames per second of the lane signal (as in the live counter) with and without an arm model, and how often
the owners differ from the first model listed.

    python experiments/arms/bench_counter.py [frames] [model[@every] ...]   # default 900 frames of 135927 from 60 s
"""
import sys, json, time
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)
import cv2, numpy as np
import lane_counter as lc
from main import load_config

n = int(sys.argv[1]) if len(sys.argv) > 1 else 900
W = rf"{ROOT}\runs\arms\v1\weights"
I8 = rf"{W}\best_int8_openvino_model"
models = sys.argv[2:] or ["none", rf"{W}\best.pt", rf"{W}\best_openvino_model", I8, I8 + "@2", I8 + "@3"]
clip = "20261223-135927"
cfgp = rf"{ROOT}\configs\stations_config_{clip}.json"
cfg = json.load(open(cfgp, encoding="utf-8"))
cap = cv2.VideoCapture(rf"{ROOT}\{cfg['video_source']}")
fps, w, h = cap.get(5), int(cap.get(3)), int(cap.get(4))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(60 * fps))
frames = []
for _ in range(n):
    ok, f = cap.read()
    frames.append((f, cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)))
st, _ = load_config(cfgp, w, h)
ref = None
for spec in models:
    track = spec.endswith("+track")
    mp, every = (spec.removesuffix("+track").split("@") + ["1"])[:2]
    lane = lc.LaneSignal(cfg, st, w, h)
    if mp != "none":
        lane.arm = (lc.ArmTracker if track else lc.ArmModel)(mp, cfg, h, every=int(every))
        lane.update(frames[0][1], frames[0][0])                      # load / warm up
        lane = lc.LaneSignal(cfg, st, w, h) if False else lane
    own = []
    t0 = time.perf_counter()
    for f, g in frames:
        lane.update(g, f)
        own.append(lane.owner.copy() if lane.distinct else np.full(len(st), -1, np.int16))
    dt = time.perf_counter() - t0
    own = np.array(own)
    name = (_Path(mp).name if mp != "none" else "no model") + ("" if every == "1" else f" every {every}")
    line = f"{name + (' +ByteTrack' if track else ''):44s}" \
           f" {n / dt:6.1f} frames/s (video {fps:.0f} fps)"
    if mp != "none":
        if ref is None:
            ref = own
        else:
            m = (ref >= 0) | (own >= 0)
            line += f"  owners differ on {(ref != own)[m].mean():.1%} of {m.sum()} known"
    print(line, flush=True)
