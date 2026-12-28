"""Pictures of chosen moments, one row each (-1.0 .. +1.4 s, every 0.3 s; x.x = second), for checking by eye.
    python experiments/reachnet/strips.py out.jpg 135849 T3 35.2 43.3 ..."""
import sys

import cv2
import numpy as np

import extract
from common import CLIPS, ROOT, cfg_of
from lane_counter import zones
from main import load_config

out, c, seat, *ts = sys.argv[1:]
clip = next(x for x in CLIPS if x.endswith(c))
extract.CW, extract.CH = 200, 120
cfg = cfg_of(clip)
cap = cv2.VideoCapture(str(ROOT / cfg["video_source"]))
w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
st, _ = load_config(ROOT / "configs" / f"stations_config_{clip}.json", w, h)
z = zones(cfg, st, w, h)[1][[s.id for s in st].index(seat)]
rows = []
for t in map(float, ts):
    row = []
    for d in np.arange(-1., 1.5, .3):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((t + d) * fps)))
        im = extract.seat_crop(cap.read()[1], z, h).copy()
        x = int(200 * .35 / 1.7)
        cv2.line(im, (x, 0), (x, 120), (0, 255, 255), 1)
        cv2.line(im, (200 - x, 0), (200 - x, 120), (0, 255, 255), 1)
        cv2.putText(im, f"{t + d:.1f}", (3, 12), 0, .42, (255, 255, 255), 1)
        row.append(im)
    rows.append(np.hstack(row))
cv2.imwrite(out, np.vstack(rows))
