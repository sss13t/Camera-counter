"""Teach YOLO to tell a hand holding a shrimp from an empty hand, from the checked folders.

    python train_hand_cls.py                 # after people have checked dataset/hands/to_check
    python train_hand_cls.py --epochs 1      # quick test that everything runs

Frames are split by time (the last 20 % of each clip is kept for testing), because neighbouring frames look
almost the same: a random split would make the score look better than it really is.
The folder "unsure" is left out.
"""
import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from main import ROOT

CLASSES = ("shrimp", "empty", "not_hand")


def build_split(src, dst, val_share):
    if dst.exists():
        shutil.rmtree(dst)
    files = [(c, f) for c in CLASSES for f in sorted((src / c).glob("*.jpg"))]
    by_clip = {}
    for c, f in files:
        m = re.match(r"(.+)_f(\d+)_", f.name)
        by_clip.setdefault(m.group(1), []).append((int(m.group(2)), c, f))
    count = Counter()
    for clip, items in by_clip.items():
        frames = sorted({fr for fr, _, _ in items})
        cut = frames[int(len(frames) * (1 - val_share))] if len(frames) > 4 else 10 ** 9
        for fr, c, f in items:
            part = "val" if fr >= cut else "train"
            (dst / part / c).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / part / c / f.name)
            count[part, c] += 1
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "dataset" / "hands")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--val-share", type=float, default=.2)
    p.add_argument("--model", default="yolo11n-cls.pt")
    a = p.parse_args()
    from ultralytics import YOLO
    count = build_split(a.data / "to_check", a.data / "split", a.val_share)
    print("images:", {f"{part}/{c}": n for (part, c), n in sorted(count.items())})
    for c in CLASSES:
        if not count["train", c]:
            raise SystemExit(f"no training images for '{c}'")
    for c in CLASSES:                            # ultralytics needs every class folder in val too
        (a.data / "split" / "val" / c).mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / "models" / a.model) if (ROOT / "models" / a.model).exists() else a.model)
    model.train(data=str(a.data / "split"), epochs=a.epochs, imgsz=160, batch=64, device="cpu", workers=2,
                project=str(ROOT / "runs"), name="hand_cls", exist_ok=True, plots=False, verbose=False)
    best = ROOT / "runs" / "hand_cls" / "weights" / "best.pt"
    res = YOLO(str(best)).val(data=str(a.data / "split"), split="val", imgsz=160, device="cpu", plots=False, verbose=False)
    out = ROOT / "models" / "hand_cls.pt"
    shutil.copy2(best, out)
    summary = {"top1_accuracy": round(float(res.top1), 3), "val_images": {c: count["val", c] for c in CLASSES}, "model": str(out)}
    (ROOT / "models" / "hand_cls.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
