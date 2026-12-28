"""Make the fast INT8 pose model, calibrated on frames of our own video (run once per camera/model).

    pip install nncf
    python quantize.py

Compare counts with the normal model before relying on it: wrists move by a few pixels.
Only the box/keypoint decoding arithmetic stays in full precision (a full-precision head counted worse).
"""
import argparse
import json
from pathlib import Path

import cv2

from main import ROOT, load_config
from pose import PosePool


def main():
    import nncf
    import openvino as ov
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=ROOT / "configs" / "stations_config.json")
    p.add_argument("--video")
    p.add_argument("--model", type=Path, default=ROOT / "models" / "yolo11s-pose_openvino_model")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "yolo11s-pose_int8_openvino_model")
    p.add_argument("--frames", type=int, default=120)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    video = a.video or ROOT / cfg["video_source"]
    cap = cv2.VideoCapture(str(video))
    w, h, n = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
    pool = PosePool(a.model, load_config(a.config, w, h)[0], w, h, splits=cfg.get("pose_splits", ()))
    step, data = max(1, n // a.frames), []
    for i in range(n):
        if not cap.grab():
            break
        if i % step == step // 2:
            data.append(pool.prepare(cap.retrieve()[1])[0])
    model = ov.Core().read_model(next(a.model.glob("*.xml")))
    q = nncf.quantize(model, nncf.Dataset(data), preset=nncf.QuantizationPreset.MIXED, subset_size=len(data),
                      ignored_scope=nncf.IgnoredScope(patterns=[f".*model.23/.*/{op}" for op in ("Add", "Sub*", "Mul*", "Div*")],
                                                        types=["Sigmoid"], validate=False))
    a.out.mkdir(parents=True, exist_ok=True)
    ov.save_model(q, a.out / "yolo11s-pose.xml")
    print("saved", a.out)


if __name__ == "__main__":
    main()
