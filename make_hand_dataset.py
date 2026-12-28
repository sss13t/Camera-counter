"""Cut hand images out of a clip for teaching YOLO "hand holding shrimp or not".

    python make_hand_dataset.py                                  # VDO4_full, ~1500 hand images
    python make_hand_dataset.py --video X.avi --signals output/X_signals.npz --frames 80

Needs a run of main.py on the clip first (its *_signals.npz holds wrists + elbows for every frame).
Every image is pre-sorted by the colour rule from hands.py into dataset/hands/to_check/<class>/.
People only move the wrong ones to the right folder (see README in that folder), then run train_hand_cls.py.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hands import HandFinder
from main import ROOT, load_config

CLASSES = ("shrimp", "empty", "not_hand")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=ROOT / "configs" / "stations_config.json")
    p.add_argument("--video", default=ROOT / "videos" / "VDO4_full.avi")
    p.add_argument("--signals", default=ROOT / "output" / "VDO4_full_signals.npz")
    p.add_argument("--frames", type=int, default=60, help="frames to sample, spread over the clip")
    p.add_argument("--out", type=Path, default=ROOT / "dataset" / "hands")
    p.add_argument("--size", type=int, default=160)
    p.add_argument("--after-tosses", type=float, nargs=2, metavar=("FROM_S", "TO_S"),
                   help="instead of spread frames: take the tossing worker's hands this long after every counted toss "
                        "(e.g. 0.25 0.5) - the hand has just let go, so mostly empty hands; needs the *_events.csv")
    a = p.parse_args()

    z = np.load(a.signals)
    poses = z["wrists"]
    if poses.shape[-1] < 6:
        raise SystemExit("these signals have no elbows: run main.py on the clip again first")
    w, h = (int(v) for v in z["size"])
    stations, chutes = load_config(a.config, w, h)
    hf = HandFinder(stations, chutes)
    cap = cv2.VideoCapture(str(a.video))
    n = len(poses)
    fps = float(z["fps"])
    only = None                                  # frame -> stations to cut there (None = everyone)
    if a.after_tosses:
        import csv
        events = Path(str(a.signals).replace("_signals.npz", "_events.csv"))
        rng, only = np.random.default_rng(0), {}
        for r in csv.DictReader(open(events, encoding="utf-8-sig")):
            fr = round((float(r["time_s"]) + rng.uniform(*a.after_tosses)) * fps)
            if fr < n:
                only.setdefault(fr, set()).add(r["station"])
        want = set(only)
    else:
        want = set(np.linspace(5, n - 5, a.frames).astype(int).tolist())
    for c in CLASSES:
        (a.out / "to_check" / c).mkdir(parents=True, exist_ok=True)
    stem, count, meta = Path(a.video).stem, {c: 0 for c in CLASSES}, []
    for i in range(n):
        if not cap.grab():
            break
        if i not in want:
            continue
        f = cap.retrieve()[1]
        boxes = hf(f, poses[i])
        for k, s in enumerate(stations):
            if only is not None and s.id not in only[i]:
                continue
            for j in range(2):
                x1, y1, x2, y2, share, at_pile = boxes[k, j]
                if not np.isfinite(x1):
                    continue
                cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * .65     # a bit of context around the hand
                X1, Y1, X2, Y2 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
                crop = f[Y1:Y2, X1:X2]
                if crop.size == 0:
                    continue
                if not s.top:
                    crop = cv2.rotate(crop, cv2.ROTATE_180)     # every hand seen the same way up
                crop = cv2.resize(crop, (a.size, a.size), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                glove = cv2.inRange(hsv, (98, 80, 40), (126, 255, 255)).mean() / 255
                # first guess only, people correct it: at the peeling spot hands nearly always hold a shrimp;
                # reaching into the pile they are mostly empty; almost no glove colour = the box missed the hand
                guess = "not_hand" if glove < .08 else "empty" if at_pile or only is not None else "shrimp"
                name = f"{stem}_f{i:05d}_{s.id}_{'LR'[j]}.jpg"
                if any((a.out / "to_check" / c / name).exists() for c in CLASSES + ("unsure",)):
                    continue                     # already cut (and maybe already checked)
                cv2.imwrite(str(a.out / "to_check" / guess / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                count[guess] += 1
                meta.append({"file": name, "frame": i, "station": s.id, "hand": "LR"[j], "box": [X1, Y1, X2, Y2], "guess": guess})
    log = a.out / f"{stem}_crops.json"           # keep what earlier runs cut
    old = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    seen = {m["file"] for m in meta}
    log.write_text(json.dumps([m for m in old if m["file"] not in seen] + meta, indent=1), encoding="utf-8")
    print("hand images:", count, "->", a.out / "to_check")


if __name__ == "__main__":
    main()
