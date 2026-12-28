"""Score 'shrimp in hand' for every worker every few frames, once, so the hand gate can be used without the video
(eval_counts.py, learn_loop.py, main.py --from-signals). Needs the video and models/hand_cls.pt.

    python make_gate_scores.py                       # VDO4_full.avi + output/VDO4_full_signals.npz
    -> output/VDO4_full_gate.npz: frames (sampled frame numbers), p (frames x stations, max P(shrimp) of the hands, nan = unseen)

A worker gets the gate with "hand_gate": <threshold> in stations_config.json (e.g. 0.2: a toss whose hands held
no shrimp in the 0.6 s before - median P(shrimp) <= 0.2 - is a grab from the pile, not counted).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import main as M
from hands import HandFinder

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default=ROOT / "videos" / "VDO4_full.avi")
    p.add_argument("--signals", default=ROOT / "output" / "VDO4_full_signals.npz")
    p.add_argument("--config", default=ROOT / "configs" / "stations_config.json")
    p.add_argument("--model", default=ROOT / "models" / "hand_cls.pt")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    from ultralytics import YOLO
    z = np.load(a.signals)
    stations, chutes = M.load_config(a.config, *z["size"])
    hf, m = HandFinder(stations, chutes), YOLO(str(a.model))
    shrimp = [n for _, n in sorted(m.names.items())].index("shrimp")
    W = z["wrists"]
    n = len(W)
    frames = list(range(0, n, a.stride))
    P = np.full((len(frames), len(stations)), np.nan, np.float32)
    cap = cv2.VideoCapture(str(a.video))
    todo, t0 = [], time.time()

    def run():
        if not todo:
            return
        probs = m.predict([c for _, _, c in todo], imgsz=160, device="cpu", verbose=False)
        for (r, k, _), pr in zip(todo, probs):
            v = float(pr.probs.data[shrimp])
            P[r, k] = v if np.isnan(P[r, k]) else max(P[r, k], v)
        todo.clear()

    r = 0
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"video ended at frame {i}, signals have {n}")
        if i % a.stride:
            continue
        H, (h, w) = hf(frame, W[i]), frame.shape[:2]
        for k, j in zip(*np.nonzero(np.isfinite(H[..., 0]))):     # same crops as hands.HandGate.push
            x1, y1, x2, y2 = H[k, j, :4]
            cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * .65
            c = frame[int(max(0, cy - half)):int(min(h, cy + half)), int(max(0, cx - half)):int(min(w, cx + half))]
            if c.size:
                c = c if stations[k].top else cv2.rotate(c, cv2.ROTATE_180)
                todo.append((r, int(k), cv2.resize(c, (160, 160))))
        if len(todo) >= a.batch:
            run()
        r += 1
        if r % 100 == 0:
            print(f"  {i / n:.0%}  {time.time() - t0:.0f}s", flush=True)
    run()
    cap.release()
    out = Path(a.signals).with_name(Path(a.signals).name.replace("_signals.npz", "_gate.npz"))
    np.savez_compressed(out, frames=np.array(frames), p=P, ids=np.array([s.id for s in stations]), stride=a.stride)
    print(f"-> {out}  ({len(frames)} frames x {len(stations)} workers, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
