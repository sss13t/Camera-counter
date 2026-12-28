"""Train a small YOLO segmentation model on datasets/arms (outlines from X-AnyLabeling / autolabel_arms.py).

    python train_arms.py convert          # JSON -> datasets/arms/yolo/{images,labels}/{train,val} + arms.yaml
    python train_arms.py train [--epochs 80]   # -> runs/arms/<name>/weights/best.pt (CPU)

Images are wide strips (1126 x ~200): trained at their own size (rect batches, imgsz 1120) instead of squares,
so the arms keep their pixels. Validation = every 6th image (fixed, by name), so runs compare.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DS = ROOT / "datasets" / "arms"
Y = DS / "yolo"


def convert():
    if Y.exists():
        shutil.rmtree(Y)
    files = sorted((DS / "images").glob("*.jpg"))
    n = {"train": 0, "val": 0, "arms": 0, "skipped": 0}
    for i, f in enumerate(files):
        js = f.with_suffix(".json")
        if not js.exists():
            n["skipped"] += 1                      # not looked at yet: neither an arm nor "no arm"
            continue
        d = json.loads(js.read_text(encoding="utf-8"))
        w, h = d["imageWidth"], d["imageHeight"]
        split = "val" if i % 6 == 5 else "train"
        (Y / "images" / split).mkdir(parents=True, exist_ok=True)
        (Y / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(f, Y / "images" / split / f.name)
        lines = []
        for s in d["shapes"]:
            if s.get("label") != "arm" or s.get("shape_type") != "polygon" or len(s["points"]) < 3:
                continue
            xy = " ".join(f"{min(max(x / w, 0), 1):.5f} {min(max(y / h, 0), 1):.5f}" for x, y in s["points"])
            lines.append(f"0 {xy}")
        (Y / "labels" / split / (f.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""),
                                                             encoding="utf-8")
        n[split] += 1
        n["arms"] += len(lines)
    (Y / "arms.yaml").write_text(f"path: {Y.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: arm\n",
                                 encoding="utf-8")
    print(n)


def train(epochs, name, model):
    from ultralytics import YOLO
    m = YOLO(model)
    m.train(data=str(Y / "arms.yaml"), epochs=epochs, imgsz=1120, rect=True, batch=8, device="cpu", workers=2,
            project=str(ROOT / "runs" / "arms"), name=name, exist_ok=True, patience=25, plots=True, verbose=False,
            fliplr=.5, hsv_h=.01, hsv_s=.4, hsv_v=.3, degrees=0, translate=.05, scale=.2)
    print("best:", ROOT / "runs" / "arms" / name / "weights" / "best.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "train"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--model", default="yolo11n-seg.pt")
    a = ap.parse_args()
    convert() if a.cmd == "convert" else train(a.epochs, a.name, a.model)
