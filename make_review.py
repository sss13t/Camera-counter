"""Copy the hand images where the model and the folder disagree into dataset/hands/review/<model's answer>/.

    python make_review.py

Originals in to_check are not touched. People look only at review: if the model is right, move the ORIGINAL
(same file name, in to_check) to the folder the model suggests; then delete review and train again.
Or simply run: python make_review.py --apply   (after deleting from review every image where the MODEL is wrong:
the images left in review are moved in to_check to the folder they sit in).
"""
import argparse
import glob
import shutil
from pathlib import Path

from main import ROOT

CLASSES = ("shrimp", "empty", "not_hand")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "dataset" / "hands")
    p.add_argument("--model", default=ROOT / "models" / "hand_cls.pt")
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    src, rev = a.data / "to_check", a.data / "review"
    if a.apply:
        moved = 0
        for c in CLASSES:
            for f in (rev / c).glob("*.jpg"):
                old = next((src / d / f.name for d in CLASSES + ("unsure",) if (src / d / f.name).exists()), None)
                if old and old.parent.name != c:
                    shutil.move(str(old), str(src / c / f.name))
                    moved += 1
        print("moved in to_check:", moved)
        return
    from ultralytics import YOLO
    m = YOLO(str(a.model))
    if rev.exists():
        shutil.rmtree(rev)
    for c in CLASSES:
        (rev / c).mkdir(parents=True)
    count = {}
    for c in CLASSES:
        fs = sorted(glob.glob(str(src / c / "*.jpg")))
        for i in range(0, len(fs), 64):
            for f, r in zip(fs[i:i + 64], m.predict(fs[i:i + 64], imgsz=160, device="cpu", verbose=False)):
                say = m.names[int(r.probs.top1)]
                if say != c:
                    shutil.copy2(f, rev / say / Path(f).name)
                    count[c, say] = count.get((c, say), 0) + 1
    print({f"{a_} -> {b}": n for (a_, b), n in sorted(count.items())}, "total", sum(count.values()))


if __name__ == "__main__":
    main()
