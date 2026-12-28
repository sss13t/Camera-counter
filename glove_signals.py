"""Hands from glove colour instead of the pose model, for clips where pose misses most workers
(low resolution, workers shoulder to shoulder: 20261223-135849 / -135927).

Light-blue gloves are found by colour in each worker's box. The belt is blue too, so the chute lane
(the y band of the chutes, plus a margin) is left out. In each box the two biggest glove blobs are the
hands; the "wrist" point is the blob's end nearest the chute (where the fingers are when tossing).
Writes output/<video>_signals.npz in the same format main.py writes, so the counter runs unchanged:

    python glove_signals.py --config stations_config_20261223-135849.json
    python main.py --config stations_config_20261223-135849.json --from-signals output/20261223-135849_signals.npz --render
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from main import CapFinder, chute_motion, find_config, load_config, read_frames

ROOT = Path(__file__).resolve().parent
LO, HI = (95, 40, 150), (125, 200, 255)      # HSV of the gloves (checked on 135849 frame 459)


def hands(frame, stations, lane, min_area, tip=.15):
    """-> (n_stations, 2, 6) like pose.py: per hand wrist x, y, conf, elbow x, y, conf (elbow = nan)."""
    out = np.full((len(stations), 2, 6), np.nan, np.float32)
    m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), LO, HI)
    m[lane[0]:lane[1]] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    for k, s in enumerate(stations):
        x1, y1, x2, y2 = (int(v) for v in s.box)
        sub = lab[y1:y2, x1:x2]
        ids, cnt = np.unique(sub[sub > 0], return_counts=True)
        keep = [(c, i) for i, c in zip(ids, cnt) if c >= min_area]
        pts = []
        for _, i in sorted(keep, reverse=True)[:2]:
            ys, xs = np.nonzero(sub == i)
            d = ys if s.top else -ys                       # towards the chute
            sel = d >= np.quantile(d, 1 - tip)
            pts.append((x1 + xs[sel].mean(), y1 + ys[sel].mean()))
        for j, (x, y) in enumerate(sorted(pts)):           # left hand first, so identities stay stable
            out[k, j, :3] = x, y, 1.
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--min-area", type=int, default=40, help="px: smaller blue blobs are noise")
    p.add_argument("--lane-margin", type=float, default=.01, help="share of the height added around the chute lane")
    p.add_argument("--seconds", type=float)
    a = p.parse_args()
    a.config = find_config(a.config)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    video = ROOT / cfg["video_source"]
    cap = cv2.VideoCapture(str(video))
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    total = int(cap.get(7))
    if a.seconds:
        total = min(total, round(a.seconds * fps))
    stations, chutes = load_config(a.config, w, h)
    lane = (int(min(c[1][1] for c in chutes) - a.lane_margin * h), int(max(c[1][3] for c in chutes) + a.lane_margin * h))
    W_all, M_all, P_all, prev, t0 = [], [], [], None, time.time()
    caps = CapFinder(stations)                         # someone is at a station = their yellow cap is in its box
    frames = read_frames(cap, total)
    try:
        for i, (frame, gray) in enumerate(frames):
            W_all.append(hands(frame, stations, lane, a.min_area))
            P_all.append([c is not None for c in caps.find(frame)])
            M_all.append(chute_motion(prev, gray, chutes))
            prev = gray
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{total} frames, {(i + 1) / (time.time() - t0):.0f} fps", flush=True)
    finally:
        frames.close()
        cap.release()
    out = ROOT / "output" / f"{video.stem}_signals.npz"
    np.savez_compressed(out, wrists=np.array(W_all), motion=np.array(M_all), fps=fps, size=(w, h), has_ocr=False,
                        reads=np.zeros((0, 3), dtype=str), present=np.array(P_all, bool))
    print("cap seen:", " ".join(f"{s.id}:{v:.0%}" for s, v in zip(stations, np.mean(P_all, axis=0))))
    seen = np.isfinite(np.array(W_all)[..., 0]).any(axis=2).mean(axis=0)
    print("hand visible:", " ".join(f"{s.id}:{v:.0%}" for s, v in zip(stations, seen)))
    print(f"{len(W_all)} frames in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
