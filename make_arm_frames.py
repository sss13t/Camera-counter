"""Frames for a small "whose arm is it" trial: images to outline arms on in X-AnyLabeling, then train a small
YOLO segmentation model.

    python make_arm_frames.py                 # -> datasets/arms/images/<clip>_<row>_<sec>.jpg + frames.csv

Picks moments from the cached lane signals (output/<clip>_lane_signals.npz): mostly a hand at the border between
two seats (the case the counter gets wrong), some ordinary reaches mid-stretch, a few quiet ones. Each image is one
row (top or bottom) of the line: the outer lane, the ledge and the workers of that row, so an arm can be followed
back to its owner. The eye-checked minutes in configs/lane_truth_full.json are left out, to test on later.
"""
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "datasets" / "arms"
CLIPS = ["20261223-135927", "20261223-135849"]
PER_ROW = {"border": 33, "mid": 12, "quiet": 3}   # per clip and row: 2 clips x 2 rows x 48 = 192 images
SPACING = 1.0                                     # s between two picked frames of the same row
EDGE, HOT = .15, .07                              # hand within 15% of a border; signal at least this


def crop_rows(cfg, h):
    """per row: (y0, y1) px covering the row's workers and their outer lane (+3% of the height)"""
    lanes, wk = cfg["lanes"], cfg["workers"].values()
    top_y0 = min(w["box"][1] for w in wk if w["row"] == "top")
    bot_y1 = max(w["box"][3] for w in wk if w["row"] == "bot")
    return {"top": (int(top_y0 * h), int(min(1, lanes["top"][1] + .03) * h)),
            "bot": (int(max(0, lanes["bot"][0] - .03) * h), int(bot_y1 * h))}


def main(seed=7):
    rnd = random.Random(seed)
    truth = json.loads((ROOT / "configs" / "lane_truth_full.json").read_text(encoding="utf-8"))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    rows_out = []
    for clip in CLIPS:
        cfg = json.loads((ROOT / "configs" / f"stations_config_{clip}.json").read_text(encoding="utf-8"))
        d = dict(np.load(ROOT / "output" / f"{clip}_lane_signals.npz"))
        ids, fps, sig, pos = list(d["ids"]), float(d["fps"]), d["sig"], d["pos"]
        held = [(w["from"], w["to"]) for w in truth.get(clip, {}).get("windows", [])]
        held = (min(a for a, _ in held), max(b for _, b in held)) if held else (-1, -1)
        cap = cv2.VideoCapture(str(ROOT / cfg["video_source"]))
        h = int(cap.get(4))
        ys = crop_rows(cfg, h)
        picks = []
        for row in ("top", "bot"):
            ks = [k for k, i in enumerate(ids) if cfg["workers"][i]["row"] == row]
            s, p = sig[:, ks], pos[:, ks]
            hot = s >= HOT
            border = (hot & ((p < EDGE) | (p > 1 - EDGE))).any(axis=1)
            mid = (hot & (p >= .3) & (p <= .7)).any(axis=1) & ~border
            quiet = s.max(axis=1) < .02
            free = np.ones(len(s), bool)
            free[int(held[0] * fps):int(held[1] * fps) + 1] = False
            for kind, mask in (("border", border), ("mid", mid), ("quiet", quiet)):
                cand = list(np.nonzero(mask & free)[0])
                rnd.shuffle(cand)
                n = 0
                for i in cand:
                    if n == PER_ROW[kind]:
                        break
                    if any(r == row and abs(i - j) < SPACING * fps for j, r, _ in picks):
                        continue
                    picks.append((i, row, kind))
                    n += 1
        for i, row, kind in sorted(picks):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok:
                continue
            y0, y1 = ys[row]
            name = f"{clip}_{row}_{i / fps:07.2f}.jpg"
            cv2.imwrite(str(OUT / "images" / name), f[y0:y1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows_out.append(dict(file=name, clip=clip, row=row, sec=round(i / fps, 2), frame=int(i), kind=kind,
                                 crop_y0=y0, crop_y1=y1))
        cap.release()
    with open(OUT / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        wr.writeheader()
        wr.writerows(rows_out)
    (OUT / "classes.txt").write_text("arm\n", encoding="utf-8")
    kinds = {k: sum(r["kind"] == k for r in rows_out) for k in PER_ROW}
    print(f"{len(rows_out)} images -> {OUT / 'images'}  {kinds}")


if __name__ == "__main__":
    main()
