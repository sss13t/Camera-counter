"""Step 1: per seat, small colour crops (outer lane + ledge + forearm) at 10 per second for the whole clip ->
output/reachnet/<clip>.npz. Bottom-row seats are turned 180 degrees, so every worker reaches the same way (down).
Also samples the current counter's own signals (lane change, whose arm, hand position, cap seen) at the same times."""
import sys
import time

import cv2
import numpy as np

from common import CLIPS, OUT, ROOT, cfg_of, signals
from lane_counter import zones
from main import load_config

HZ, CW, CH = 10., 80, 48              # crops per second, crop size
MARGIN, UP, DOWN = .35, .125, .012    # beyond the seat's stretch (x its width); above / below the lane (x height)


def seat_crop(frame, z, h):
    key, y0, y1, x0, x1 = z
    m = MARGIN * (x1 - x0)
    if key == "top":
        a, b = y0 - UP * h, y1 + DOWN * h
    else:
        a, b = y0 - DOWN * h, y1 + UP * h
    X0, X1, Y0, Y1 = x0 - m, x1 + m, a, b
    M = np.float32([[CW / (X1 - X0), 0, -X0 * CW / (X1 - X0)], [0, CH / (Y1 - Y0), -Y0 * CH / (Y1 - Y0)]])
    c = cv2.warpAffine(frame, M, (CW, CH), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    return c if key == "top" else c[::-1, ::-1]


def main(clip):
    cfg = cfg_of(clip)
    cap = cv2.VideoCapture(str(ROOT / cfg["video_source"]))
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    st, _ = load_config(ROOT / "configs" / f"stations_config_{clip}.json", w, h)
    _, zs = zones(cfg, st, w, h)
    s = signals(clip)
    n = len(s["sig"])
    want = np.unique(np.round(np.arange(0, n / fps, 1 / HZ) * fps).astype(int))
    want = want[want < n]
    X = np.zeros((len(st), len(want), CH, CW, 3), np.uint8)
    k, t0 = 0, time.time()
    for i in range(n):
        ok = cap.grab()
        if not ok:
            break
        if k < len(want) and i == want[k]:
            f = cv2.blur(cap.retrieve()[1], (3, 3))
            for j, z in enumerate(zs):
                X[j, k] = seat_crop(f, z, h)
            k += 1
    X, want = X[:, :k], want[:k]
    # signals between two samples: highest change; the owner votes; position at the highest change
    J = len(st)
    F = np.zeros((J, k, 6), np.float32)
    for q in range(k):
        a, b = (want[q - 1] + 1 if q else 0), want[q] + 1
        g, o, p, c = s["sig"][a:b], s["owner"][a:b], s["pos"][a:b], s["present"][a:b]
        m = g.argmax(0)
        F[:, q, 0] = g.max(0)
        F[:, q, 1] = (o == np.arange(J)).any(0)
        F[:, q, 2] = ((o >= 0) & (o != np.arange(J))).any(0)
        F[:, q, 3] = p[m, np.arange(J)]
        F[:, q, 4] = c.mean(0)
    for j, z in enumerate(zs):
        if z[0] == "bot":
            F[j, :, 3] = 1 - F[j, :, 3]
    F = F[:, :, :5]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{clip}.npz", X=X, F=F, t=want / fps, ids=np.array([x.id for x in st]))
    print(clip, w, h, fps, X.shape, f"{time.time() - t0:.0f} s", flush=True)
    q = int(np.argmin(abs(want / fps - 62.5)))
    sheet = np.vstack([np.hstack([X[j, q + d] for d in range(-6, 10, 2)]) for j in range(J)])
    cv2.imwrite(str(OUT / f"{clip}_sheet.jpg"), cv2.resize(sheet, None, fx=2, fy=2))


if __name__ == "__main__":
    for c in sys.argv[1:] or CLIPS:
        main(c)
