"""Shrimp-peeling productivity counter.

One YOLO11-Pose inference per frame + PaddleOCR cap IDs + chute motion -> count per worker.

    python main.py --seconds 15            # quick test on the first 15 s
    python main.py                         # whole video
    python main.py --fast                  # INT8 model: quicker, a few tosses may differ
    python main.py --from-signals output/VDO4_signals.npz   # re-tune counting, no models
"""
import argparse
import csv
import json
import queue
import re
import subprocess
import threading
import time
import warnings
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from hands import HandFinder, draw_hands
from pose import PosePool
from roster import Ledger, Roster

ROOT = Path(__file__).resolve().parent
WORKDAY_S = 8 * 3600


# --------------------------------------------------------------------------- config
class Station:
    def __init__(self, sid, d, w, h):
        self.id = sid
        self.top = d["row"] == "top"
        self.sign = 1 if self.top else -1        # +dy is towards the chute for the top row
        self.rot180 = d["rotate_ocr_180"]
        self.cfg_cap = d.get("cap_id", "")
        self.counted = d.get("count", True)      # false: this worker does not throw into a chute, so never count
        self.note = d.get("note", "")
        self.cooldown = d.get("cooldown")       # seconds; overrides --cooldown for a worker whose extra reaches get counted
        self.min_reach = d.get("min_reach")     # px the wrist must come closer to the chute than usual (overrides --min-travel)
        self.min_depth = d.get("min_depth")     # px: per-worker --min-depth
        self.fresh_reach = d.get("fresh_reach")  # s: the reach must start at least this long after the last toss
        self.max_area = d.get("max_area")       # px: chute motion bigger than this is an arm, not a shrimp
        self.return_s = d.get("return_s")       # s: the hand must come back from the chute within this (a toss is a flick)
        self.rearm = d.get("rearm")             # px: both hands must come back this close to home before the next toss
        self.yield_to = d.get("yield_to")       # station id: when that neighbour counts within yield_s of this worker,
        self.yield_s = d.get("yield_s", .4)     # the toss is theirs (their arm reaching into this worker's zone)
        self.weak_to = d.get("weak_to")        # station id: a toss seen with only a small reach of this worker's own
        self.weak_reach = d.get("weak_reach", 0)  # (px, below this) belongs to that neighbour, whose hands the camera misses
        self.hand_gate = d.get("hand_gate")     # P: drop a toss when this worker's hands held no shrimp before it (median
                                                # P(shrimp) <= P): a grab from the pile. Uses output/<video>_gate.npz if there
        self.gate_to = d.get("gate_to")         # station id: a toss vetoed by hand_gate goes to this neighbour on the same
                                                # chute if they reached within --window (the shrimp landing was theirs)
        self.presence = d.get("presence")      # "always": count as there even when the cap is unseen (cap cut by the frame edge)
        self.active_s = d.get("active_s")       # [[from, to], ...] s: count only then (someone who leaves or comes back to do other work)
        x1, y1, x2, y2 = d["box"]
        self.box = np.array([x1 * w, y1 * h, x2 * w, y2 * h])
        self.cx, self.cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        self.chutes = []                         # indices of the chutes this worker can throw into


def load_config(path, w, h):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    stations = [Station(k, v, w, h) for k, v in cfg["workers"].items()]
    by_id = {s.id: s for s in stations}
    chutes = []
    for i, c in enumerate(cfg["chutes"]):
        x1, y1, x2, y2 = c["box"]
        chutes.append((c["id"], tuple(int(round(v)) for v in (x1 * w, y1 * h, x2 * w, y2 * h))))
        for sid in c["top_workers"] + c["bot_workers"]:
            by_id[sid].chutes.append(i)
    return stations, chutes


# --------------------------------------------------------------------------- caps
class CapFinder:
    """Finds the yellow caps of a whole row at once and gives each station its own cap.
    (Searching inside each station box would cut caps that sit across a box border.)"""
    STEP = 4                                     # works on every 4th pixel

    def __init__(self, stations):
        self.st = stations
        self.smooth = [None] * len(stations)     # cap centre and radius for drawing

    def find(self, frame):
        """-> per station (x, y, w, h) in pixels, or None"""
        out, q = [None] * len(self.st), self.STEP
        for top in (True, False):
            row = [k for k, s in enumerate(self.st) if s.top == top]
            if not row:
                continue
            y0 = int(min(self.st[k].box[1] for k in row))
            y1 = int(max(self.st[k].box[3] for k in row))
            small = np.ascontiguousarray(frame[y0:y1:q, ::q])
            m = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (22, 110, 90), (36, 255, 255))
            k = 7 if frame.shape[1] > 1800 else 3        # a big close merges neighbouring caps on small videos
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            _, _, stats, _ = cv2.connectedComponentsWithStats(m)
            u = (frame.shape[1] / 2560) ** 2           # 4000 px was set on VDO4 (2560 px wide)
            caps = [(x * q, y0 + y * q, w * q, h * q) for x, y, w, h, a in stats[1:]
                    if 4000 * u <= a * q * q <= 20000 * u      # bigger = two caps side by side
                    and .5 <= w / h <= 2]                    # a cap is round; long strips = floor / rails
            pairs = []
            for c, (x, y, w, h) in enumerate(caps):
                for k in row:
                    b = self.st[k].box
                    if b[0] <= x + w / 2 <= b[2] and b[1] <= y + h / 2 <= b[3]:
                        pairs.append((abs(x + w / 2 - self.st[k].cx), c, k))
            used = set()
            for _, c, k in sorted(pairs):
                if c not in used and out[k] is None:
                    used.add(c)
                    out[k] = caps[c]
        return out

    def track(self, frame, found=None):
        """Updates the smoothed cap circles used by the HUD; a cap unseen twice in a row loses its circle at once."""
        if not hasattr(self, "miss"):
            self.miss = [0] * len(self.st)
        for k, r in enumerate(self.find(frame) if found is None else found):
            if r is None:
                self.miss[k] += 1
                if self.miss[k] >= 2:
                    self.smooth[k] = None
                continue
            self.miss[k] = 0
            new = np.array([r[0] + r[2] / 2, r[1] + r[3] / 2, max(r[2], r[3]) / 2 + 8])
            old = self.smooth[k]
            jump = old is None or np.abs(new[:2] - old[:2]).max() > 150
            self.smooth[k] = new if jump else old + .5 * (new - old)


# --------------------------------------------------------------------------- OCR
class CapReader:
    def __init__(self):
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(text_detection_model_name="PP-OCRv5_mobile_det",
                             text_recognition_model_name="en_PP-OCRv5_mobile_rec",
                             use_doc_orientation_classify=False, use_doc_unwarping=False,
                             use_textline_orientation=False, enable_mkldnn=False)

    @staticmethod
    def crop(frame, cap, rot180):
        x, y, w, h = cap
        p = 12
        c = frame[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
        if rot180:
            c = cv2.rotate(c, cv2.ROTATE_180)
        return cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    def read(self, frame, cap, rot180):
        if cap is None:
            return None
        return self.read_crop(self.crop(frame, cap, rot180))

    def read_crop(self, crop):
        r = self.ocr.predict(crop)[0]
        hits = [(s, t) for t, s in zip(r["rec_texts"], r["rec_scores"]) if re.fullmatch(r"\d{3}", t) and s >= .8]
        return max(hits)[1] if hits else None


class AsyncCapReader:
    """Reads caps on a background thread so the frame loop never waits for OCR (live video).
    submit() hands over a crop; done() returns the finished (frame, station, cap number) readings."""

    def __init__(self, reader, max_waiting=6):
        self.r, self.max = reader, max_waiting
        self.todo, self.out, self.busy = queue.Queue(), queue.Queue(), 0
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, i, k, frame, cap, rot180):
        if cap is None or self.busy >= self.max:
            return                                    # behind: skip; the roster asks again later
        self.busy += 1
        self.todo.put((i, k, CapReader.crop(frame, cap, rot180)))

    def _work(self):
        while True:
            i, k, crop = self.todo.get()
            try:
                cid = self.r.read_crop(crop)
            except Exception:
                cid = None
            self.out.put((i, k, cid))

    def done(self):
        got = []
        while not self.out.empty():
            got.append(self.out.get())
            self.busy -= 1
        return got

    def wait(self, timeout=5.):
        """end of a file: let the last readings finish"""
        t = time.time() + timeout
        while self.busy and time.time() < t:
            time.sleep(.05)


# --------------------------------------------------------------------------- motion
N_BLOBS = 4


def chute_motion(prev, cur, chutes, thr=28):
    """Frame differencing in each chute half -> (n_chutes, 2 halves, N_BLOBS largest, [area px, centre x])."""
    out = np.zeros((len(chutes), 2, N_BLOBS, 2), np.float32)
    if prev is None:
        return out
    for i, (_, (x1, y1, x2, y2)) in enumerate(chutes):
        d = cv2.absdiff(prev[y1:y2, x1:x2], cur[y1:y2, x1:x2])
        m = cv2.dilate((d > thr).astype(np.uint8), np.ones((3, 3), np.uint8))
        mid = (y2 - y1) // 2
        for h, part in enumerate((m[:mid], m[mid:])):
            _, _, stats, cen = cv2.connectedComponentsWithStats(part)
            order = 1 + np.argsort(-stats[1:, 4])[:N_BLOBS]
            out[i, h, :len(order), 0] = stats[order, 4]
            out[i, h, :len(order), 1] = x1 + cen[order, 0]
    return out


# --------------------------------------------------------------------------- counting
def a_min(a):
    return a.min_travel


class TossCounter:
    """Fuses chute motion with wrist direction. Pure logic: feed it signals frame by frame.

    A toss = a wrist starts moving towards the chute, and motion appears in the worker's own chute
    half close (in x) to that wrist, within a short time. Each reach can count at most once.
    The reach must start at the worker's usual peeling distance and really travel towards the chute;
    otherwise sorting shrimp right at the chute edge, or keypoint jitter, would be counted."""

    def __init__(self, stations, chutes, fps, a):
        self.st, self.fps, self.a = stations, fps, a
        n = len(stations)
        self.lag = max(1, round(.12 * fps))
        self.wrists = []
        self.moving = np.zeros((n, 2), bool)
        self.reach_t = np.full((n, 2), -1e9)     # start time of the latest reach, per wrist
        self.reach_v = np.zeros((n, 2))
        self.last_xy = np.full((n, 2, 2), np.nan)
        self.edge = np.array([np.mean([chutes[c][1][1 if s.top else 3] for c in s.chutes]) for s in stations])
        self.sign = np.array([s.sign for s in stations])
        self.dist = deque(maxlen=round(30 * fps))        # wrist -> chute edge distance, last 30 s
        self.home = np.full((n, 2), np.nan)              # usual peeling distance, per wrist
        self.pending = [None] * n                        # candidate waiting for the reach to be confirmed
        self.back = np.full(n, np.inf)                   # since the last toss: farthest both hands have come back
        self.last_toss = np.full(n, -1e9)
        self.recent = []                         # (time, chute, half, area, x) of recent motion
        self.events = []                         # (time, station index, chute index, motion px, wrist px/s)
        self.present = None                      # optional: station -> someone is there (set by Tracker)
        self.gate = None                         # optional HandGate: (station, frame) -> (keep?, P(shrimp))
        self.vetoed = []                         # (time, station index, chute index, P(shrimp)) dropped by the gate
        self.stayed = []                         # (time, station index): reach dropped because the hands stayed out (return_s)
        self.held = []                           # tosses of yield_to stations waiting for the neighbour: (time, k, c, area, speed)
        self.yielded = []                        # (time, station index): tosses given up to the neighbour

    def update(self, i, wrists, motion):
        t, a = i / self.fps, self.a
        self._release(t)
        self._update_reach(t, wrists)
        self.recent = [m for m in self.recent if t - m[0] <= a.motion_hold]
        for c, h, b in zip(*np.nonzero(motion[..., 0] >= a.min_area)):
            self.recent.append((t, c, h, *motion[c, h, b]))
        new = []
        for k, s in enumerate(self.st):
            if not s.counted or t - self.last_toss[k] < self._cooldown(k):
                continue
            rearm = s.rearm if s.rearm is not None else getattr(a, "rearm", None)
            if rearm is not None and np.isfinite(self.back[k]) and self.back[k] < np.nanmean(self.home[k]) - rearm:
                continue                         # hands never went back to peel: still the same reach
            if self.pending[k]:
                if self._confirm(k, t):
                    new.append(k)
                continue
            best = None
            for j in range(2):
                if self.reach_t[k, j] <= self.last_toss[k] + (s.fresh_reach or 0) or t - self.reach_t[k, j] > a.window:
                    continue
                for mt, c, h, area, x in self.recent:
                    dx = abs(x - self.last_xy[k, j, 0])
                    big = (s.max_area or getattr(a, "max_area", None) or np.inf) < area   # a whole arm in the chute, not a shrimp
                    if c in s.chutes and s.top == (h == 0) and mt > self.last_toss[k] and dx <= a.max_dx and not big:
                        if best is None or dx < best[0]:
                            best = dx, c, area, self.reach_v[k, j]
            if best:
                start = self._median(k, len(self.dist) - 1 - round(.56 * self.fps), len(self.dist) - 1 - round(.16 * self.fps))
                gap = self.home[k] - start
                if np.isfinite(gap).any() and np.nanmin(gap) > a.home_tol:
                    continue                     # both hands were already out at the chute edge
                if getattr(a, "peel_s", None) and not self._peeled(k):
                    continue                     # hands were not at the peeling spot before: grabbing / tidying, not a toss
                if a.share_margin is not None and self._neighbour_reaches_more(k, best[1], t):
                    continue                     # a neighbour on the same chute is the one reaching: the shrimp is theirs
                self.pending[k] = t, best[1:], start
        return new

    def _cooldown(self, k):
        """Fixed cooldown, or - with cool_frac - this share of the worker's own usual time per piece
        (median of their last 8 gaps), so a reach that comes too soon to have peeled a shrimp is not counted."""
        base = self.st[k].cooldown or self.a.cooldown
        frac = getattr(self.a, "cool_frac", None)
        if not frac:
            return base
        ts = [e[0] for e in self.events if e[1] == k][-9:]
        gaps = [g for g in np.diff(ts) if g <= 6]
        return max(base, frac * float(np.median(gaps))) if len(gaps) >= 3 else base

    def _peeled(self, k):
        """True if, before this reach, the worker's hands stayed at the usual peeling distance most of the time
        (share >= peel_frac of the frames in a peel_s window that ends peel_end s ago). Unseen hands: True."""
        a = self.a
        end = len(self.dist) - round(a.peel_end * self.fps)
        rows = np.array([self.dist[q][k] for q in range(max(0, end - round(a.peel_s * self.fps)), max(0, end))])
        if not len(rows):
            return True
        seen = np.isfinite(rows)
        with np.errstate(invalid="ignore"):
            home = rows >= self.home[k] - a.peel_tol
        any_seen = seen.any(axis=1)
        if any_seen.sum() < 3:
            return True
        at_home = (home | ~seen).all(axis=1) & any_seen
        return at_home.sum() / any_seen.sum() >= a.peel_frac

    def _reach_now(self, k, t):
        """px the worker's hands have come towards the chute in the last ~0.6 s (larger of the two hands); nan if unseen"""
        a = self.a
        if t - self.last_toss[k] < (self.st[k].cooldown or a.cooldown):
            return np.nan
        start = self._median(k, len(self.dist) - 1 - round(.56 * self.fps), len(self.dist) - 1 - round(.16 * self.fps))
        now = self._median(k, len(self.dist) - 3, len(self.dist))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(start - now)

    def _neighbour_reaches_more(self, k, c, t):
        mine = self._reach_now(k, t)
        mine = 0. if not np.isfinite(mine) else mine
        for q, s in enumerate(self.st):
            if q != k and s.counted and s.top == self.st[k].top and c in s.chutes:
                theirs = self._reach_now(q, t)
                if np.isfinite(theirs) and theirs >= a_min(self.a) and theirs > mine + self.a.share_margin:
                    return True
        return False

    def _median(self, k, lo, hi):
        """Median distance per wrist over history rows lo..hi (robust to keypoint jitter)."""
        rows = [self.dist[q][k] for q in range(max(0, lo), max(1, hi))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(rows, axis=0)

    def _confirm(self, k, t):
        """Count the candidate once either wrist has travelled far enough; drop it if that never happens."""
        t0, (c, area, speed), start = self.pending[k][:3]
        ret = self.st[k].return_s or getattr(self.a, "return_s", None)
        if len(self.pending[k]) > 3:             # reach confirmed; a toss is a flick: the hand must come back soon
            peak = self.pending[k][3]
            travel = start - self._median(k, len(self.dist) - 3, len(self.dist))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                peak = np.fmax(peak, travel)
                came_back = ((peak >= (self.st[k].min_reach or self.a.min_travel)) & (peak - travel >= .5 * peak)).any()
            if came_back:
                self.pending[k] = None
                return self._finish(k, t0, c, area, peak, speed)
            if t - t0 > ret:                     # hands stayed out at the chute edge: sorting the pile, not a toss
                self.pending[k] = None
                self.stayed.append((round(t0, 2), k))
                return False
            self.pending[k] = (t0, (c, area, speed), start, peak)
            return False
        if t - t0 >= 2.5 / self.fps:
            now = self._median(k, len(self.dist) - 3, len(self.dist))
            travel = start - now
            depth = self.st[k].min_depth or getattr(self.a, "min_depth", None)
            with np.errstate(invalid="ignore"):
                deep = depth is None or not np.isfinite(self.home[k] - now).any() or (self.home[k] - now >= depth).any()
            if deep and (travel >= (self.st[k].min_reach or self.a.min_travel)).any():
                if ret:
                    self.pending[k] = (t0, (c, area, speed), start, travel)
                    return False
                self.pending[k] = None
                return self._finish(k, t0, c, area, travel, speed)
        if t - t0 > .4:
            self.pending[k] = None
        return False

    def _finish(self, k, t0, c, area, travel, speed):
        s = self.st[k]
        if s.weak_to and np.nanmax(travel) < s.weak_reach:
            q = [x.id for x in self.st].index(s.weak_to)
            if t0 - self.last_toss[q] >= (self.st[q].cooldown or self.a.cooldown):
                self._toss(q, c, t0, area, speed)
            return False
        if self.gate:
            keep, p = self.gate(k, round(t0 * self.fps))
            if not keep:                         # hand classifier: no shrimp in the hand before the toss
                self.vetoed.append((round(t0, 2), k, c, round(p, 3)))
                if s.gate_to:
                    q = [x.id for x in self.st].index(s.gate_to)
                    fresh = self.reach_t[q].max()
                    if t0 - fresh <= self.a.window and fresh > self.last_toss[q] and \
                            t0 - self.last_toss[q] >= (self.st[q].cooldown or self.a.cooldown):
                        self._toss(q, c, t0, area, speed)
                return False
        self._toss(k, c, t0, area, speed)
        return True

    def _update_reach(self, t, wrists):
        self.wrists.append(wrists)
        if len(self.wrists) > self.lag + 1:
            self.wrists.pop(0)
        seen = np.isfinite(wrists[..., 0])
        self.last_xy[seen] = wrists[..., :2][seen]
        self.dist.append(self.sign[:, None] * (self.edge[:, None] - wrists[..., 1]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            both = np.nanmin(self.dist[-1], axis=1)                   # the hand nearer the chute
        seen = np.isfinite(both)
        self.back[seen] = np.where(np.isfinite(self.back[seen]), np.maximum(self.back[seen], both[seen]), both[seen])
        if len(self.dist) % 5 == 1 or len(self.dist) == self.dist.maxlen:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # wrist never seen yet
                self.home = np.nanpercentile(np.array(self.dist)[::5], 80, axis=0)
        if len(self.wrists) < 2:
            return
        dt = (len(self.wrists) - 1) / self.fps
        step = wrists[..., :2] - self.wrists[0][..., :2]
        for k, s in enumerate(self.st):
            for j in range(2):
                v = s.sign * step[k, j, 1] / dt
                go = bool(np.isfinite(v) and np.abs(step[k, j]).max() < 250 and v >= self.a.min_speed)  # no keypoint jumps
                if go:
                    if not self.moving[k, j]:
                        self.reach_t[k, j], self.reach_v[k, j] = t, v
                    self.reach_v[k, j] = max(v, self.reach_v[k, j])
                self.moving[k, j] = go

    def _toss(self, k, c, t, area, speed):
        act = self.st[k].active_s
        if act and not any(a <= t < b for a, b in act):
            return                               # outside the times this worker peels here (e.g. later moving trays)
        if self.present and not self.present(k):
            return
        self.last_toss[k] = t
        self.back[k] = -np.inf
        if self.st[k].yield_to:                  # wait: the neighbour may count the same toss a moment later
            self.held.append((t, k, c, area, speed))
            return
        self.events.append((round(t, 2), k, c, int(area), int(speed)))

    def _release(self, t, final=False):
        ids = [s.id for s in self.st]
        for h in [h for h in self.held if final or t - h[0] > self.st[h[1]].yield_s + .1]:
            self.held.remove(h)
            t0, k, c, area, speed = h
            q = ids.index(self.st[k].yield_to)
            if any(e[1] == q and abs(e[0] - t0) <= self.st[k].yield_s for e in self.events):
                self.yielded.append((round(t0, 2), k))
                continue
            self.events.append((round(t0, 2), k, c, int(area), int(speed)))

    def flush(self):
        """call once after the last frame: decide the tosses still waiting for a neighbour"""
        self._release(np.inf, final=True)


class Tracker:
    """Everything that happens per frame after the models: who is where, tosses, totals per person."""

    def __init__(self, stations, chutes, fps, a, has_ocr):
        self.st, self.chutes, self.fps = stations, chutes, fps
        self.counter = TossCounter(stations, chutes, fps, a)
        self.roster = Roster([s.id for s in stations], [s.cfg_cap for s in stations], fps, a.ocr_every, has_ocr)
        if a.absent_s is not None:                # also: no count while no one is at the station
            self.roster.ABSENT_S = a.absent_s
            self.counter.present = lambda k: self.roster.present[k]
        self.ledger = Ledger(self.roster, a.min_cycle, a.max_cycle, WORKDAY_S)
        self.cap_fix = {}                        # config "cap_fix": {"146": "346"}: cap numbers OCR keeps misreading

    def update(self, i, wrists, motion, read_cap, present=None):
        """read_cap(k) -> cap number or None; called only for stations whose cap should be read now.
        present: per station, someone is there (cap seen); default: a hand is seen."""
        t = i / self.fps
        if present is not None:
            present = [p or s.presence == "always" for p, s in zip(present, self.st)]
        self.roster.see(t, np.isfinite(wrists[..., 0]).any(axis=1) if present is None else present)
        for k in range(len(self.st)):
            if self.roster.ocr_due(k, t):
                cid = read_cap(k)
                if cid:
                    self.roster.read(t, k, self.cap_fix.get(cid, cid))
        self.counter.update(i, wrists, motion)
        self._sync()

    def _sync(self):
        for e in self.counter.events[len(self.ledger.tosses):]:
            self.ledger.add(e[0], e[1])

    def finish(self):
        """after the last frame: tosses still waiting for a neighbour's decision"""
        self.counter.flush()
        self._sync()


# --------------------------------------------------------------------------- output
def read_frames(cap, total, blur=(5, 5)):
    """Decode + grayscale in a background thread; yields (frame, blurred gray)."""
    q, stop = queue.Queue(maxsize=8), threading.Event()

    def put(x):
        while not stop.is_set():
            try:
                return q.put(x, timeout=.2)
            except queue.Full:
                pass

    def work():
        try:
            for _ in range(total):
                ok, f = cap.read()
                if not ok or stop.is_set():
                    break
                put((f, cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), blur, 0)))
            put(None)
        except Exception as e:                   # surface decoder errors in the main thread
            put(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while (x := q.get()) is not None:
            if isinstance(x, Exception):
                raise x
            yield x
    finally:
        stop.set()
        th.join()


class H264Writer:
    def __init__(self, path, w, h, fps, out_w):
        import imageio_ffmpeg
        out_w = min(out_w, w)                    # never upscale: costs encoder time and shows nothing new
        self.size = (out_w // 2 * 2, round(h * out_w / w / 2) * 2)
        self.same = self.size == (w, h)
        self.p = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{self.size[0]}x{self.size[1]}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-tag:v", "avc1",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

        self.q, self.err = queue.Queue(maxsize=8), None
        self.th = threading.Thread(target=self._work, daemon=True)
        self.th.start()

    def _work(self):
        while (f := self.q.get()) is not None:
            if self.err is None:
                try:
                    g = f if self.same else cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)
                    self.p.stdin.write(g.tobytes())
                except Exception as e:           # keep draining so write() never blocks
                    self.err = e

    def write(self, f):
        """Hands the frame over to the encoder thread; do not modify it afterwards."""
        if self.err:
            raise RuntimeError("ffmpeg stopped while encoding the output video") from self.err
        self.q.put(f)

    def close(self):
        self.q.put(None)
        self.th.join()
        try:
            self.p.stdin.close()
        except OSError:
            pass                                 # ffmpeg already gone; reported just below
        if self.p.wait() or self.err:
            raise RuntimeError("ffmpeg failed to encode the output video")


_TEXT = {}


def text(f, s, x, y, scale, color, th=2):
    """Outlined text with its baseline at (x, y). Each distinct label is drawn once and cached: the cards repeat
    the same strings frame after frame, and putText was the most expensive part of a frame on live video."""
    key = (s, round(scale, 3), color, th)
    t = _TEXT.get(key)
    if t is None:
        if len(_TEXT) > 4000:
            _TEXT.clear()
        (tw, tht), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th + 3)
        pad = th + 3
        img = np.zeros((tht + base + 2 * pad, tw + 2 * pad, 3), np.uint8)
        org = (pad, pad + tht)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
        a = np.zeros(img.shape[:2], np.uint8)       # coverage: where either stroke was drawn
        cv2.putText(a, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, 255, th + 3, cv2.LINE_AA)
        t = _TEXT[key] = (img, a > 100, org)        # a hard mask: pasting is a plain copy
    img, alpha, org = t
    x0, y0 = int(x) - org[0], int(y) - org[1]
    h, w = img.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(f.shape[1], x0 + w), min(f.shape[0], y0 + h)
    if fx0 >= fx1 or fy0 >= fy1:
        return
    sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
    np.copyto(f[fy0:fy1, fx0:fx1], img[sl], where=alpha[sl][..., None])


def shade(f, x1, y1, x2, y2, k=.3):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    f[y1:int(y2), x1:int(x2)] = (f[y1:int(y2), x1:int(x2)] * k).astype(np.uint8)


def draw(f, t, trk, wrists, caps):
    h, w = f.shape[:2]
    stations, chutes, counter = trk.st, trk.chutes, trk.counter
    # card size: 282 px wide on VDO4 (2560 px, wide seats); smaller when seats are narrower so cards don't overlap
    u = min(1., min(s.box[2] - s.box[0] for s in stations) / 290)
    cw, ch = 282 * u, 112 * u
    for cid, (x1, y1, x2, y2) in chutes:
        cv2.rectangle(f, (x1, y1), (x2, y2), (0, 200, 255), 2 if u > .6 else 1)
        cv2.line(f, (x1, (y1 + y2) // 2), (x2, (y1 + y2) // 2), (0, 200, 255), 1)
        text(f, cid, x1 + 6 * u, y1 + 30 * u, .8 * u, (0, 200, 255), max(1, round(2 * u)))
    for k, s in enumerate(stations):
        hot = t - counter.last_toss[k] < .7
        col = (0, 255, 0) if hot else (255, 255, 255)
        for x, y, c in wrists[k, :, :3]:
            if np.isfinite(x):
                cv2.circle(f, (int(x), int(y)), max(4, round(11 * u)), (0, 255, 0) if hot else (0, 0, 255), -1)
        if not trk.roster.present[k]:
            continue                             # nobody there: no box (the person's total is kept)
        who = trk.roster.person(k)
        n, spc, pps, day = trk.ledger.stats(who)
        x = min(s.box[0], w - cw - 8) + 4 * u
        y = s.box[1] - 100 * u if s.top else s.box[3] + 6 * u
        th = max(1, round(2 * u))
        if caps.smooth[k] is not None:           # pointer: card -> this worker's cap
            cx, cy, r = caps.smooth[k]
            ax, ay = float(np.clip(cx, x + 20 * u, x + cw - 20 * u)), y + ch if s.top else y
            d = max(1., float(np.hypot(cx - ax, cy - ay)))
            end = (int(cx - (cx - ax) * r / d), int(cy - (cy - ay) * r / d))
            for c, lw in (((0, 0, 0), max(2, round(6 * u))), (col, max(1, round(3 * u)))):
                cv2.circle(f, (int(cx), int(cy)), int(r), c, lw)
                if d > r:
                    cv2.line(f, (int(ax), int(ay)), end, c, lw)
        shade(f, x, y, x + cw, y + ch)
        if hot:
            cv2.rectangle(f, (int(x), int(y)), (int(x + cw), int(y + ch)), (0, 255, 0), max(2, round(4 * u)))
        veto = [v for v in counter.vetoed if v[1] == k and 0 <= t - v[0] < 1.2]
        if veto:                                 # the hand model stopped a toss here just now
            cv2.rectangle(f, (int(x), int(y)), (int(x + cw), int(y + ch)), (0, 0, 255), max(2, round(4 * u)))
            vy = y + 140 * u if s.top else y - 22 * u
            text(f, f"skip: no shrimp {veto[-1][3]:.2f}", x + 4 * u, vy, .7 * u, (0, 0, 255), th)
        name = s.id if who == s.id else f"{s.id} #{who}"
        if not s.counted:
            text(f, f"{name}: not counted", x + 8 * u, y + 32 * u, .95 * u, (160, 160, 160), th)
            text(f, s.note or "no toss into a chute", x + 8 * u, y + 66 * u, .6 * u, (160, 160, 160), 1)
            continue
        text(f, f"{name}: {n} pcs", x + 8 * u, y + 32 * u, .95 * u, col, th)
        text(f, f"{pps:.2f} pcs/s  {spc:.1f} s/pc" if spc else "-- pcs/s  -- s/pc", x + 8 * u, y + 66 * u, .7 * u, (0, 255, 255), max(1, round(2 * u)) if u < 1 else 2)
        text(f, f"8h: {day:,.0f} pcs" if day else "8h: --", x + 8 * u, y + 99 * u, .75 * u, (120, 255, 120), max(1, round(2 * u)) if u < 1 else 2)
    v = max(u, w / 2560, .5)                     # the total line: readable on small videos too
    shade(f, 0, 110 * v, 860 * v, 165 * v)
    text(f, f"t={t:5.1f}s   TOTAL {len(counter.events)} pcs   {sum(trk.roster.present)} people", 14 * v, 150 * v, 1.15 * v, (255, 255, 255), max(1, round(3 * v)))


def write_csv(out, stem, trk, secs):
    r, led = trk.roster, trk.ledger
    cfg = {s.cfg_cap: s.id for s in trk.st if s.cfg_cap}
    with open(out / f"{stem}_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["worker_id", "stations", "config_station", "id_source", "ocr_reads", "pcs", "analysed_s", "valid_cycles",
                     "avg_sec_per_pc", "avg_pcs_per_sec", "est_pcs_per_8h"])
        for who, names in led.people():
            n, spc, pps, day = led.stats(who)
            wr.writerow([who, ">".join(names), cfg.get(who, ""), r.source(who), r.reads[who], n, round(secs, 2), led.cyc_n[who],
                         *((round(spc, 2), round(pps, 3), round(day)) if spc else ("", "", ""))])
    with open(out / f"{stem}_events.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["time_s", "station", "worker_id", "chute", "cycle_s", "cycle_valid", "motion_px", "wrist_px_s"])
        led.refresh()
        for (t, k, c, area, speed), (who, cyc, ok) in zip(trk.counter.events, led.rows):
            wr.writerow([t, trk.st[k].id, who, trk.chutes[c][0], "" if cyc is None else round(cyc, 2), int(ok), area, speed])


def write_json(out, stem, trk, video, secs):
    """Same numbers as the two CSVs in one file: a summary per worker, with every toss inside."""
    led, tosses = trk.ledger, {}
    led.refresh()
    for (t, k, c, _, _), (who, cyc, ok) in zip(trk.counter.events, led.rows):
        tosses.setdefault(who, []).append({
            "time_s": float(t), "station": trk.st[k].id, "chute": trk.chutes[c][0],
            "cycle_s": None if cyc is None else round(float(cyc), 2), "cycle_valid": bool(ok)})
    workers = []
    for who, names in led.people():
        n, spc, pps, day = led.stats(who)
        workers.append({
            "worker_id": who, "stations": names, "counted": all(trk.st[[x.id for x in trk.st].index(q)].counted for q in names), "id_source": trk.roster.source(who), "pcs": int(n),
            "valid_cycles": int(led.cyc_n[who]),
            "avg_sec_per_pc": round(float(spc), 2) if spc else None,
            "avg_pcs_per_sec": round(float(pps), 3) if spc else None,
            "est_pcs_per_8h": round(float(day)) if spc else None,
            "tosses": tosses.get(who, [])})
    data = {"video": Path(video).name, "fps": float(trk.fps), "analysed_s": round(float(secs), 2),
            "total_pcs": len(trk.counter.events), "workers": workers}
    if trk.counter.gate:
        data["hand_gate"] = {"threshold": trk.counter.gate.th, "vetoed": [
            {"time_s": float(t), "station": trk.st[k].id, "chute": trk.chutes[c][0], "p_shrimp": p} for t, k, c, p in trk.counter.vetoed]}
    (out / f"{stem}_result.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- main
def find_config(path):
    """A bare name like stations_config_pink.json is looked up in configs/ too."""
    p = Path(path)
    if not p.exists() and (ROOT / "configs" / p.name).exists():
        return ROOT / "configs" / p.name
    return p


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=ROOT / "configs" / "stations_config.json")
    p.add_argument("--video", help="default: video_source in the config")
    p.add_argument("--seconds", type=float, help="only analyse the first N seconds")
    p.add_argument("--model", default=ROOT / "models" / "yolo11s-pose_openvino_model")
    p.add_argument("--fast", action="store_true", help="use the INT8 model (create it with quantize.py)")
    p.add_argument("--imgsz", type=int, nargs=2, default=[576, 1280], help="height width used when exporting the model")
    p.add_argument("--conf", type=float, default=.12)
    p.add_argument("--ocr-every", type=float, default=10, help="seconds between cap readings (every 1 s while the identity is uncertain)")
    p.add_argument("--no-ocr", action="store_true")
    p.add_argument("--sync-ocr", action="store_true", help="read caps in the frame loop (old way; slow on live video)")
    p.add_argument("--out", type=Path, default=ROOT / "output")
    p.add_argument("--out-width", type=int, default=1920)
    p.add_argument("--from-signals", help="recount from a saved .npz (no models)")
    p.add_argument("--no-hands", action="store_true", help="do not draw hand boxes / shrimp in hand")
    p.add_argument("--render", action="store_true", help="with --from-signals: also redraw the video and update the main CSVs")
    p.add_argument("--hand-gate", type=float, nargs="?", const=.2, default=None, metavar="P",
                   help="drop a toss when the hand model sees no shrimp in the hand before it (median P(shrimp) <= P, default .2); "
                        "outputs get the suffix _handgate")
    p.add_argument("--hand-model", default=ROOT / "models" / "hand_cls.pt")
    p.add_argument("--hands", choices=("pose", "glove"), default="pose",
                   help="glove: find hands by glove colour (cameras where the pose model misses people); "
                        "presence then = the worker's cap is seen (the card goes when they leave)")
    p.add_argument("--glove-min-area", type=int, default=40, help="px: smaller blue blobs are not a glove")
    g = p.add_argument_group("counting")
    g.add_argument("--min-area", type=float, default=80, help="motion blob px inside a chute half")
    g.add_argument("--min-speed", type=float, default=110, help="wrist px/s towards the chute")
    g.add_argument("--window", type=float, default=.4, help="max s between wrist reach and chute motion")
    g.add_argument("--motion-hold", type=float, default=.3, help="s that motion is remembered while waiting for the wrist")
    g.add_argument("--max-dx", type=float, default=130, help="max px in x between the reaching wrist and the motion")
    g.add_argument("--home-tol", type=float, default=22, help="px a reach may start closer to the chute than usual")
    g.add_argument("--min-travel", type=float, default=25, help="px the wrist must travel towards the chute")
    g.add_argument("--max-area", type=float, default=8000,
                   help="px: chute motion bigger than this is the whole chute changing (belt jump), not a shrimp")
    g.add_argument("--min-depth", type=float, default=25,
                   help="px the wrist must get out from the worker's usual peeling spot (filters small shuffles at the pile)")
    g.add_argument("--share-margin", type=float, default=None,
                   help="px: on a shared chute, give the toss to the neighbour whose hand reaches this much further")
    p.add_argument("--absent-s", type=float, help="s unseen before a station counts as empty (default 5; lower = the card goes sooner)")
    g.add_argument("--cooldown", type=float, default=1.4,
                   help="s before the same worker can count again (1.2 re-counted hands still busy at the pile)")
    g.add_argument("--min-cycle", type=float, default=1.0)
    g.add_argument("--max-cycle", type=float, default=15.0)
    # a camera's own settings live in its config ("defaults": {"hands": "glove", "min_area": 15, ...}), so the same
    # command works on a file or a live stream; options given on the command line still win
    pre, _ = p.parse_known_args()
    pre.config = find_config(pre.config)
    cfg = json.loads(Path(pre.config).read_text(encoding="utf-8"))
    p.set_defaults(**cfg.get("defaults", {}))
    a = p.parse_args()
    a.config = find_config(a.config)
    return a


def ensure_model(path, imgsz):
    path = Path(path)
    if path.exists():
        return path
    if not path.name.endswith("_openvino_model") or "int8" in path.name:
        raise SystemExit(f"model not found: {path}" + (" (run quantize.py first)" if "int8" in path.name else ""))
    from ultralytics import YOLO
    path.parent.mkdir(parents=True, exist_ok=True)
    YOLO(str(path.parent / (path.name[:-len("_openvino_model")] + ".pt"))).export(format="openvino", imgsz=tuple(imgsz))
    return path


def main():
    a = parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    src = str(a.video or cfg["video_source"])
    live = src.isdigit() or "://" in src         # a camera: rtsp://..., http://..., or a local camera number
    if live:
        if a.from_signals:
            raise SystemExit("--from-signals needs a video file, not a live camera")
        video = Path("live_" + Path(a.config).stem.replace("stations_config_", "") + ".live")
    else:
        video = Path(a.video) if a.video else ROOT / cfg["video_source"]
    a.out.mkdir(parents=True, exist_ok=True)
    stem = video.stem + ("_handgate" if a.hand_gate is not None else "")
    if a.hand_gate is not None and a.from_signals:
        a.render = True                          # the hand model needs the video frames

    if a.from_signals:
        z = np.load(a.from_signals)
        fps = float(z["fps"])
        stations, chutes = load_config(a.config, *z["size"])
        if "reads" not in z:
            raise SystemExit("this .npz is from an older version without cap readings: run main.py on the video once")
        reads = {}                               # recorded cap readings: (frame, station index) -> cap number
        for i, k, cid in z["reads"]:
            reads[int(i), int(k)] = str(cid)
        trk = Tracker(stations, chutes, fps, a, bool(z["has_ocr"]))
        trk.cap_fix = cfg.get("cap_fix", {})
        add_gate(a, trk, stations, chutes, fps, video.stem)

        def step(i):
            trk.update(i, W_all[i], M_all[i], lambda k: reads.get((i, k)), None if P_all is None else P_all[i])
        W_all, M_all = z["wrists"], z["motion"]
        P_all = z["present"] if "present" in z else None
        n = len(W_all)
        if a.render:
            cap = cv2.VideoCapture(str(video))
            writer = H264Writer(a.out / f"{stem}_result.mp4", *(int(v) for v in z["size"]), fps, a.out_width)
            frames, caps = read_frames(cap, n), CapFinder(stations)
            hf = None if a.no_hands else HandFinder(stations, chutes)
            done = 0
            try:
                for i, (frame, _) in enumerate(frames):
                    if trk.counter.gate:
                        trk.counter.gate.push(i, frame, W_all[i])
                    step(i)
                    if P_all is not None:
                        caps.track(frame)            # glove clips: every frame, so circles go with the person
                    elif i % 3 == 0:
                        caps.track(frame)
                    if hf:
                        draw_hands(frame, hf(frame, W_all[i]))
                    draw(frame, i / fps, trk, W_all[i], caps)
                    writer.write(frame)
                    done = i + 1
            finally:
                frames.close()
                cap.release()
                writer.close()
            if done != n:
                raise SystemExit(f"video has {done} frames but the signals have {n}")
        else:
            for i in range(n):
                step(i)
        trk.finish()
        report(trk)
        name = stem if a.render else stem + "_recount"
        write_csv(a.out, name, trk, n / fps)
        write_json(a.out, name, trk, video, n / fps)
        return

    cap = cv2.VideoCapture(int(src) if src.isdigit() else src) if live else cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src if live else video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 < fps <= 120:                       # streams often report 0 or 90000
        fps = cfg.get("fps", 30.)
    total = 10 ** 12 if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if live:
        print(f"live: {src}  {w}x{h} @ {fps:g} fps  (Ctrl+C stops and saves; results saved every minute)", flush=True)
    if a.seconds:
        total = min(total, round(a.seconds * fps))
    stations, chutes = load_config(a.config, w, h)
    glove = a.hands == "glove"
    if glove:
        import gloves
        lane = gloves.lane_of(chutes, h)
        pose = None
        print("hands from glove colour; presence from caps", flush=True)
    else:
        model = ROOT / "models" / "yolo11s-pose_int8_openvino_model" if a.fast else a.model
        pose = PosePool(ensure_model(model, a.imgsz), stations, w, h, a.conf, splits=cfg.get("pose_splits", ()))
        print("pose on", ", ".join(pose.names), flush=True)
    reader = None if a.no_ocr else CapReader()
    areader = AsyncCapReader(reader) if reader and not a.sync_ocr else None
    trk = Tracker(stations, chutes, fps, a, reader is not None)
    trk.cap_fix = cfg.get("cap_fix", {})
    add_gate(a, trk, stations, chutes, fps, video.stem)
    mp4 = a.out / f"{stem}_result.mp4"
    writer = H264Writer(mp4, w, h, fps, a.out_width)

    W_all, M_all, P_all, prev, i, t0 = [], [], [], None, 0, time.time()
    caps = CapFinder(stations)
    hf = None if a.no_hands else HandFinder(stations, chutes)
    reads = []                                   # (frame, station index, cap number), saved for --from-signals
    frames = read_frames(cap, total)

    def with_pose(ahead=12):
        """Runs pose on several frames at once but yields them strictly in order."""
        if glove:
            for frame, gray in frames:
                yield frame, gray, gloves.hands(frame, stations, lane, a.glove_min_area)
            return
        wait = deque()
        for frame, gray in frames:
            wait.append((frame, gray, pose.submit(frame)))
            if len(wait) > ahead:
                f, g, r = wait.popleft()
                yield f, g, r.result()
        while wait:
            f, g, r = wait.popleft()
            yield f, g, r.result()

    try:
        for frame, gray, wrists in with_pose():
            found = list(caps.find(frame)) if glove else []
            present = [c is not None for c in found] if glove else None

            def read_cap(k):
                if not reader:
                    return None
                if not found:
                    found.extend(caps.find(frame))
                if areader:                      # live: the answer arrives a few frames later (done() below)
                    areader.submit(i, k, frame, found[k], stations[k].rot180)
                    return None
                cid = reader.read(frame, found[k], stations[k].rot180)
                if cid:
                    reads.append((i, k, cid))
                return cid

            if areader:
                for i0, k0, cid in areader.done():
                    if cid:
                        reads.append((i0, k0, cid))
                        trk.roster.read(i0 / fps, k0, trk.cap_fix.get(cid, cid))

            motion = chute_motion(prev, gray, chutes)
            prev = gray
            if trk.counter.gate:
                trk.counter.gate.push(i, frame, wrists)
            trk.update(i, wrists, motion, read_cap, present)
            if not live:                         # live runs for hours: no per-frame signals kept in memory
                W_all.append(wrists)
                M_all.append(motion)
                if glove:
                    P_all.append(present)
            if glove:
                caps.track(frame, found)         # every frame: the circle goes the moment the cap does
            elif i % 3 == 0:
                caps.track(frame)
            if hf:
                draw_hands(frame, hf(frame, wrists))
            draw(frame, i / fps, trk, wrists, caps)
            writer.write(frame)
            i += 1
            if live and i % round(60 * fps) == 0:     # a minute of video: save what we have so far
                write_csv(a.out, stem, trk, i / fps)
                write_json(a.out, stem, trk, video, i / fps)
            if i % 100 == 0:
                lag = f", {i / fps - (time.time() - t0):+.1f} s ahead of real time" if live else ""
                print(f"{i}/{'live' if live else total} frames, {i / (time.time() - t0):.1f} fps{lag}", flush=True)
    except KeyboardInterrupt:
        print("stopped (Ctrl+C): saving", flush=True)
    finally:
        if pose:
            pose.close()
        frames.close()
        cap.release()
        writer.close()
    if not i:
        raise SystemExit("no frames decoded")
    if areader:
        areader.wait()                            # readings still on their way
        for i0, k0, cid in areader.done():
            if cid:
                reads.append((i0, k0, cid))
                trk.roster.read(i0 / fps, k0, trk.cap_fix.get(cid, cid))
    trk.finish()
    if not live:
        np.savez_compressed(a.out / f"{stem}_signals.npz", wrists=np.array(W_all), motion=np.array(M_all), fps=fps,
                            size=(w, h), has_ocr=reader is not None, reads=np.array(reads, dtype=str).reshape(-1, 3),
                            **({"present": np.array(P_all, bool)} if glove else {}))
    write_csv(a.out, stem, trk, i / fps)
    write_json(a.out, stem, trk, video, i / fps)
    report(trk)
    if W_all:
        seen = np.isfinite(np.array(W_all)[..., 0]).any(axis=2).mean(axis=0)
        print("wrist visible:", " ".join(f"{s.id}:{v:.0%}" for s, v in zip(stations, seen)))
    print(f"{i} frames in {time.time() - t0:.0f}s -> {mp4}")


def add_gate(a, trk, stations, chutes, fps, stem=None):
    if a.hand_gate is not None:
        from hands import HandGate
        trk.counter.gate = HandGate(stations, chutes, a.hand_model, fps, a.hand_gate)
        print(f"hand gate on: drop a toss when P(shrimp in hand) <= {a.hand_gate}", flush=True)
        return
    who = [s.id for s in stations if s.hand_gate]
    if not who:
        return
    cache = a.out / f"{stem}_gate.npz" if stem else None
    if cache and cache.exists():
        from hands import CachedGate
        trk.counter.gate = CachedGate(cache, stations, fps)
        print(f"hand gate for {', '.join(who)} (saved scores {cache.name})", flush=True)
    elif a.from_signals and not a.render:
        print(f"WARNING: {', '.join(who)} have hand_gate but {cache} is missing (run make_gate_scores.py): gate off", flush=True)
    else:
        from hands import HandGate
        trk.counter.gate = HandGate(stations, chutes, a.hand_model, fps, None)
        print(f"hand gate for {', '.join(who)} (hand model)", flush=True)


def report(trk):
    print(f"{'id':5} {'station':9} {'src':7} {'pcs':>4} {'s/pc':>6} {'pcs/s':>6} {'per 8h':>8}")
    for who, names in trk.ledger.people():
        n, spc, pps, day = trk.ledger.stats(who)
        print(f"{who:5} {'>'.join(names):9} {trk.roster.source(who):7} {n:4} " + (f"{spc:6.2f} {pps:6.2f} {day:8,.0f}" if spc else "    --     --       --"))
    print("total", len(trk.counter.events))
    if trk.counter.gate:
        v = trk.counter.vetoed
        print(f"hand gate dropped {len(v)}:", " ".join(f"{trk.st[k].id}@{t:.1f}s(p={p:.2f})" for t, k, _, p in v))
    empty = [s.id for s, e in zip(trk.st, trk.roster.ever) if not e]
    if empty:
        print("nobody seen at:", " ".join(empty))


if __name__ == "__main__":
    main()
