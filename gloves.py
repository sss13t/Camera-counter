"""Hands from glove colour (light-blue gloves), for cameras where the pose model misses most workers
(low resolution, workers shoulder to shoulder). Gives the same per-station array as pose.py, so the counter
does not care which one found the hands. Used by main.py --hands glove (live or on a file) and glove_signals.py."""
import cv2
import numpy as np

LO, HI = (95, 40, 150), (125, 200, 255)      # HSV of the gloves (checked on 20261223-135849 frame 459)
KERNEL = np.ones((3, 3), np.uint8)


def lane_of(chutes, h, margin=.01):
    """y range of the chute lane (+ margin): the belt there is blue too, so gloves are not searched in it."""
    return (int(min(c[1][1] for c in chutes) - margin * h), int(max(c[1][3] for c in chutes) + margin * h))


def hands(frame, stations, lane, min_area=40, tip=.15):
    """-> (n_stations, 2, 6) like pose.py: per hand wrist x, y, conf, elbow x, y, conf (elbow = nan).
    In each worker's box the two biggest glove blobs are the hands; the point is the blob's end nearest the chute."""
    out = np.full((len(stations), 2, 6), np.nan, np.float32)
    m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), LO, HI)
    m[lane[0]:lane[1]] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    big = [i for i in range(1, n) if stats[i, 4] >= min_area]   # blobs too small overall can't be a hand in any box
    for k, s in enumerate(stations):
        x1, y1, x2, y2 = (int(v) for v in s.box)
        cand = []
        for i in big:                                   # pixels of the blob inside this box, looking only where they can be
            bx, by, bw, bh = stats[i, :4]
            ax, ay, bx2, by2 = max(bx, x1), max(by, y1), min(bx + bw, x2), min(by + bh, y2)
            if ax >= bx2 or ay >= by2:
                continue
            part = lab[ay:by2, ax:bx2] == i
            c = int(np.count_nonzero(part))
            if c >= min_area:
                cand.append((c, i, ax, ay, part))
        pts = []
        for c, i, ax, ay, part in sorted(cand, key=lambda x: (-x[0], -x[1]))[:2]:
            ys, xs = np.nonzero(part)
            d = ys if s.top else -ys                       # towards the chute
            sel = d >= np.quantile(d, 1 - tip)
            pts.append((ax + xs[sel].mean(), ay + ys[sel].mean()))
        for j, (x, y) in enumerate(sorted(pts)):           # left hand first, so identities stay stable
            out[k, j, :3] = x, y, 1.
    return out
