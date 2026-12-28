"""Hands and the shrimp in them, built on the wrist and elbow points YOLO-Pose already gives (no extra model).

The palm lies beyond the wrist, along the forearm (elbow -> wrist), so the hand box follows the arm.
Shrimp in hand = orange/pink pixels inside the hand box. Over the pile that is always true, so a hand only
reports "shrimp" while it is back at the peeling spot, away from the pile at the chute edge.
"""
import cv2
import numpy as np

SHRIMP = [((0, 60, 70), (18, 255, 255)), ((160, 60, 70), (179, 255, 255))]   # HSV


class HandFinder:
    def __init__(self, stations, chutes, reach=.45, size=.8, min_box=55, pile=100, min_shrimp=.06):
        """pile: px from the chute edge that are covered by the shrimp pile; min_shrimp: share of the box"""
        self.reach, self.size, self.min_box, self.pile, self.min_shrimp = reach, size, min_box, pile, min_shrimp
        self.edge = [np.mean([chutes[c][1][1 if s.top else 3] for c in s.chutes]) if s.chutes else np.nan for s in stations]
        self.sign = [1 if s.top else -1 for s in stations]

    def __call__(self, frame, poses):
        """poses: (stations, 2, 6) wrist x, y, conf, elbow x, y, conf
        -> (stations, 2, 6) box x1, y1, x2, y2, shrimp share (nan = not judged), at_pile (1/0); nan when unknown"""
        out = np.full(poses.shape[:2] + (6,), np.nan, np.float32)
        if poses.shape[-1] < 6:
            return out
        h, w = frame.shape[:2]
        for k, j in zip(*np.nonzero(np.isfinite(poses[..., 0]))):
            wx, wy, _, ex, ey, _ = poses[k, j]
            if np.isfinite(ex):
                dx, dy = wx - ex, wy - ey
                arm = max(float(np.hypot(dx, dy)), 1.)
            else:                                # no elbow: point the hand at the chute
                dx, dy, arm = 0., self.sign[k] * 120., 120.
            cx, cy = wx + dx * self.reach * 120 / max(arm, 60), wy + dy * self.reach * 120 / max(arm, 60)
            half = max(self.min_box, self.size * min(arm, 160)) / 2
            x1, y1, x2, y2 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            at_pile = float(self.sign[k] * (self.edge[k] - wy) < self.pile)
            share = np.nan
            if not at_pile:
                hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
                m = np.zeros(hsv.shape[:2], np.uint8)
                for lo, hi in SHRIMP:
                    m |= cv2.inRange(hsv, lo, hi)
                share = float(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).mean() / 255)
            out[k, j] = (x1, y1, x2, y2, share, at_pile)
        return out


class HandGate:
    """Asks the trained hand classifier (models/hand_cls.pt) whether the worker held a shrimp just before a toss.

    Every `stride` frames the hand crops of all stations are kept for the last ~1.3 s (cheap: no model run).
    Only when a toss is about to be counted are that worker's crops classified:
    score = median over the frames t-0.6 s .. t of P(shrimp) of the more shrimp-like hand. Low score = veto."""

    def __init__(self, stations, chutes, model, fps, threshold=.2, look=.6, stride=3):
        from ultralytics import YOLO
        self.st, self.hf = stations, HandFinder(stations, chutes)
        self.m = YOLO(str(model))
        self.shrimp = [n for _, n in sorted(self.m.names.items())].index("shrimp")
        self.th, self.look, self.stride = threshold, round(look * fps), stride
        self.buf = {}                            # frame -> {station: [crops]}
        self.cache = {}                          # (frame, station) -> max P(shrimp) of its hands

    def push(self, i, frame, poses):
        if i % self.stride:
            return
        for q in [q for q in self.buf if q < i - 2 * self.look - 6]:
            del self.buf[q]
        self.cache = {key: v for key, v in self.cache.items() if key[0] >= i - 2 * self.look - 6}
        H, h, w = self.hf(frame, poses), *frame.shape[:2]
        crops = {}
        for k, j in zip(*np.nonzero(np.isfinite(H[..., 0]))):
            x1, y1, x2, y2 = H[k, j, :4]
            cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * .65
            c = frame[int(max(0, cy - half)):int(min(h, cy + half)), int(max(0, cx - half)):int(min(w, cx + half))]
            if c.size:
                c = c if self.st[k].top else cv2.rotate(c, cv2.ROTATE_180)   # same orientation as the training crops
                crops.setdefault(int(k), []).append(cv2.resize(c, (160, 160)))
        self.buf[i] = crops

    def score(self, k, i):
        """median P(shrimp) for station k over frames i-look..i; nan if its hands were not seen"""
        todo = [(q, k) for q in self.buf if i - self.look <= q <= i and k in self.buf[q] and (q, k) not in self.cache]
        if todo:
            crops = [c for q, _ in todo for c in self.buf[q][k]]
            p = [float(r.probs.data[self.shrimp]) for r in self.m.predict(crops, imgsz=160, device="cpu", verbose=False)]
            for q, _ in todo:
                n = len(self.buf[q][k])
                self.cache[q, k], p = max(p[:n]), p[n:]
        v = [self.cache[q, k] for q in self.buf if i - self.look <= q <= i and (q, k) in self.cache]
        return float(np.median(v)) if v else np.nan

    def __call__(self, k, i):
        """-> (keep the toss?, score). A worker's own "hand_gate" threshold wins; None for both = no gate."""
        th = getattr(self.st[k], "hand_gate", None) or self.th
        if th is None:
            return True, np.nan
        s = self.score(k, i)
        return not (s <= th), s


class CachedGate:
    """HandGate from saved scores (make_gate_scores.py): no video or model needed. Same rule: median over the
    sampled frames i-look..i of the worker's P(shrimp); vetoed when <= the worker's "hand_gate" (or `threshold`)."""

    def __init__(self, path, stations, fps, threshold=None, look=.6):
        z = np.load(path)
        if list(z["ids"]) != [s.id for s in stations]:
            raise SystemExit(f"{path} was made for other workers: run make_gate_scores.py again")
        self.frames, self.p, self.st = z["frames"], z["p"], stations
        self.th, self.look = threshold, round(look * fps)

    def __call__(self, k, i):
        th = getattr(self.st[k], "hand_gate", None) or self.th
        if th is None:
            return True, np.nan
        lo, hi = np.searchsorted(self.frames, [i - self.look, i + 1])
        v = self.p[lo:hi, k]
        v = v[np.isfinite(v)]
        s = float(np.median(v)) if len(v) else np.nan
        return not (s <= th), s

    def push(self, *_):
        pass


def draw_hands(f, hands, min_shrimp=.06):
    for k in range(hands.shape[0]):
        for j in range(2):
            x1, y1, x2, y2, share, at_pile = hands[k, j]
            if not np.isfinite(x1):
                continue
            holding = np.isfinite(share) and share >= min_shrimp
            col = (0, 140, 255) if holding else (255, 200, 0) if at_pile else (255, 255, 255)
            cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 5)
            cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            if holding:
                cv2.putText(f, "shrimp", (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4)
                cv2.putText(f, "shrimp", (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, .6, col, 2)
