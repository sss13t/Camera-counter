"""Counts pieces on the yellow-cap line (20261223-135849 / -135927) by watching the belt lane in front
of each worker, instead of wrist motion + chute motion. Works on a file and on a live camera.

Why: on this line a worker peels a shrimp over the black box on the ledge, then reaches down into the
outer belt lane right in front of them (puts the peeled one down, takes the next) - one reach per piece,
about every 4 s. The old chute boxes lie on the middle lane (trays), and wrist motion while peeling made
the old counter count about twice too often (T4 36-66 s: 15 counted, 8 real reaches checked by eye).

Signal: per worker, the most-changed hand-wide patch of their stretch of the outer lane. The belt runs
part of the time, so each frame is compared with the previous *distinct* frame (these cameras repeat
frames) shifted by the belt's own motion (phase correlation over the lane strip): shrimp riding the belt
cancel out, a hand coming in does not. Reaches: the signal rises above its baseline (the low part of the
last 8 s, so it also works live), bursts close together are one reach, and the worker must be at the seat
(yellow cap seen). File and live use the same code, so a file run shows what the live counter would do.

    python lane_counter.py 20261223-135927                    # a clip: signals cached in output/, counts ->
                                                              #   output/<clip>_lane_result.json
    python lane_counter.py 20261223-135927 --render           # + output/<clip>_lane_result.mp4 with the counts
    python lane_counter.py --config stations_config_20261223-135927.json --video rtsp://user:pass@cam/stream --show
                                                              # live: window with the counts, Ctrl+C or q stops;
                                                              #   results saved every minute
    python lane_counter.py --config ... --video 0             # a local camera

Learned counter (2026-12-28): add --reach-model to any of the above. Video models trained on eye-checked reaches
(experiments/reachnet/) decide what is a reach instead of the rules here; counts come ~5 s later. Results go to
<clip>_net_result.json / .mp4, so the two can be compared.

Experimental, off by default: --arm-model runs/arms/v1/weights/best_int8_openvino_model (YOLO arm outlines,
train_arms.py, OpenVINO INT8 export) tells whose arm is in the lane instead of the motion trace. With --arm-every 2
(default) the lane signal runs ~37 frames/s on CPU (best.pt every frame: ~12). Tried 2026-12-24: no better on
configs/lane_truth_full.json than the default (7.4% pieces off), so not used; see experiments/arms/README.md.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from main import WORKDAY_S, AsyncCapReader, CapFinder, CapReader, H264Writer, find_config, load_config, \
    read_frames, shade, text
from roster import Ledger, Roster

ROOT = Path(__file__).resolve().parent
DEFAULT_LANES = {"top": [0.452, 0.490], "bot": [0.584, 0.622]}   # outer belt lanes, share of the height (135927)
DEFAULTS = dict(on=.1, off=.05, min_dur=.07, merge_s=.8, min_gap=2.5, need_present=.5,   # by speed per seat on
                vote_s=.4, vote_min=1, vote_win=1.5,  # lane_truth_full.json; vote: judge whose arm it is over this
                rel_s=60., rel_q=90, rel_on=.3, on_min=.04,   # long; give it away only on a clear win (x vote_win);
                nb_s=.3, nb_ratio=0., nb_edge=.15, nb_absorb=0, nb_keep=1, nb_strad=0., nb_regap=0, gap_frac=0., gap_lo=1.5)   # nb: a hand at the stretch's edge, no vote
#   for this seat, while the seat next to it (someone there) has a burst within nb_s: that seat's arm, not counted
#                                                               on = rel_on x the seat's usual 0.5 s peak, in [on_min, on]
CAP_EVERY = 3                                    # look for caps on every 3rd frame


# --------------------------------------------------------------------------- signal
def zones(cfg, stations, w, h):
    """per station: (lane key, y0, y1, x0, x1) of its stretch of the outer lane. Neighbours in a row share the
    lane: a gap or an overlap between two boxes is split in the middle, so a reach at a box edge still lands
    in exactly one worker's stretch."""
    lanes = cfg.get("lanes", DEFAULT_LANES)
    x0 = {s.id: s.box[0] for s in stations}
    x1 = {s.id: s.box[2] for s in stations}
    for top in (True, False):
        row = sorted([s for s in stations if s.top == top], key=lambda s: s.box[0])
        for a, b in zip(row, row[1:]):
            mid = (a.box[2] + b.box[0]) / 2
            x1[a.id], x0[b.id] = mid, mid
    out = []
    for s in stations:
        key = "top" if s.top else "bot"
        y0, y1 = (int(round(v * h)) for v in lanes[key])
        out.append((key, y0, y1, int(x0[s.id]), int(x1[s.id])))
    return lanes, out


class LaneSignal:
    """update(blurred gray frame) -> per station: the largest share of changed pixels in any hand-wide
    (hand_w of the width) stretch of its lane zone, against the previous distinct frame moved with the belt."""

    def __init__(self, cfg, stations, w, h, thr=22, repeat_thr=.3, hand_w=.025, arm_h=.12, owner_from=.05,
                 static=True, near=1.):
        self.w, self.thr, self.repeat_thr, self.static, self.near = w, thr, repeat_thr, static, near
        lanes, self.zones = zones(cfg, stations, w, h)
        self.bands = {k: (int(round(v[0] * h)), int(round(v[1] * h))) for k, v in lanes.items()}
        self.kw = max(3, int(round(hand_w * w)))
        self.arm_h = int(round(arm_h * h))            # px beyond the lane (towards the workers) to follow an arm
        self.owner_from = owner_from                  # only look for the arm's owner when the signal is this high
        self.row = {k: [j for j, z in enumerate(self.zones) if z[0] == k] for k in self.bands}
        self.prev, self.last = None, np.zeros(len(stations), np.float32)
        self.owner = np.full(len(stations), -1, np.int16)
        self.pos = np.full(len(stations), .5, np.float32)
        self.shift = {k: 0. for k in self.bands}      # belt px per distinct frame, last measured
        self.arm = None                               # optional ArmModel: whose arm, from outlined arms
        self.heads = None                             # per station (x, y) of its cap centre, or None (set by caller)
        self.by_head = False                          # owner = nearest head to the arm's far end (else: its stretch)
        self.distinct = False

    def update(self, gray, frame=None):
        """-> signal per station. Also sets self.owner: per station, the station whose arm is in its lane stretch
        now (-1 = not known: the stretch is quiet, or no arm reaches into it from the workers' side).
        frame (colour): needed only with an arm model (self.arm, see ArmModel)."""
        if self.prev is not None and float(np.mean(cv2.absdiff(gray, self.prev))) < self.repeat_thr:
            self.distinct = False
            return self.last                          # repeated frame: nothing new to compare
        self.distinct = True
        if self.prev is None:
            self.prev = gray
            return self.last
        prof, lane_mask = {}, {}
        for k, (y0, y1) in self.bands.items():
            a, c = self.prev[y0:y1].astype(np.float32), gray[y0:y1].astype(np.float32)
            (dx, _), _ = cv2.phaseCorrelate(a, c)
            dx = dx if abs(dx) < 6 else 0.
            self.shift[k] = dx
            warped = cv2.warpAffine(self.prev[y0:y1], np.float32([[1, 0, dx], [0, 1, 0]]), (self.w, y1 - y0),
                                    borderMode=cv2.BORDER_REPLICATE)
            m = cv2.absdiff(gray[y0:y1], warped) > self.thr                 # not the belt's load moving along...
            if self.static:
                m &= cv2.absdiff(gray[y0:y1], self.prev[y0:y1]) > self.thr   # ...nor a fixed rod / post over it
            lane_mask[k] = m
            nh = max(1, int(round(self.near * (y1 - y0))))                       # a hand comes in from the workers'
            col = (m[:nh] if k == "top" else m[-nh:]).mean(axis=0)               # side: watch that part of the lane
            prof[k] = np.convolve(col, np.ones(self.kw) / self.kw, mode="same")  # per hand-wide stretch
        self.last = np.array([prof[k][x0:x1].max() for k, _, _, x0, x1 in self.zones], np.float32)
        self.pos = np.array([(np.argmax(prof[k][x0:x1]) + .5) / (x1 - x0) for k, _, _, x0, x1 in self.zones],
                            np.float32)               # where the hand is across the stretch: 0 left edge, 1 right
        self.owner[:] = -1
        if frame is not None and hasattr(self.arm, "step"):
            for k in self.bands:                          # a tracker follows every arm all the time (to know
                self.arm.step(frame, k)                   # where each hand rests), not only when a hand is in
        for k in self.bands:
            hot = [j for j in self.row[k] if self.last[j] >= self.owner_from]
            if hot and self.arm is not None and frame is not None:
                hot = self._owners_model(k, frame, prof[k], hot)   # left: no arm outline under the hand
            if hot:
                self._owners(k, gray, lane_mask[k], prof[k], hot)
        self.prev = gray
        return self.last

    def _owners_model(self, key, frame, prof, hot):
        """Owner from the arm model: the outlined arm under the hand in the lane, followed to its far (shoulder)
        end. -> the stations it could not tell"""
        cy0, masks = self.arm.masks(frame, key)
        y0, y1 = self.bands[key][0] - cy0, self.bands[key][1] - cy0
        top = key == "top"
        left = []
        for j in hot:
            _, _, _, x0, x1 = self.zones[j]
            cx = x0 + int(np.argmax(prof[x0:x1]))
            a, b = max(0, cx - self.kw), cx + self.kw + 1
            best, bn, bi = None, 0, -1
            for i, m in enumerate(masks):
                n = int(m[max(0, y0):y1, a:b].sum())
                if n > bn:
                    best, bn, bi = m, n, i
            if best is None or bn < 6:
                left.append(j)
                continue
            hx = self.arm.home_x(key, bi) if hasattr(self.arm, "home_x") else None
            if hx is not None and self.heads is not None:  # tracked arm: the seat its hand rested in front of
                hs = [(abs(self.heads[q][0] - hx), q) for q in self.row[key] if self.heads[q] is not None]
                if hs:
                    self.owner[j] = min(hs)[1]
                    continue
            ys, xs = np.nonzero(best)
            d = (y0 - ys) if top else (ys - y1)            # px beyond the lane edge, towards the workers
            if d.max() < .3 * self.arm_h:
                left.append(j)                             # outline does not leave the lane: not an arm we can follow
                continue
            sel = d >= .8 * d.max()
            q = self._who(key, xs[sel].mean(), cy0 + ys[sel].mean())
            if q is not None:
                self.owner[j] = q
        return left

    def _who(self, key, fx, fy):
        """the station an arm's far (shoulder) end belongs to: with heads known (self.heads, cap centres) the
        nearest head in the row, else the stretch it lies over"""
        if self.by_head and self.heads is not None:
            hs = [(np.hypot(self.heads[q][0] - fx, self.heads[q][1] - fy), q) for q in self.row[key]
                  if self.heads[q] is not None]
            if hs:
                return min(hs)[1]
        for q in self.row[key]:
            if self.zones[q][3] <= fx < self.zones[q][4]:
                return q
        return None


    def _owners(self, key, gray, lane_m, prof, hot):
        """Follows each moving hand in the lane back along the arm to the worker: the moving pixels beyond the
        lane (the ledge, the forearm) connected to the hand; the arm's far end lies in its owner's stretch."""
        y0, y1 = self.bands[key]
        top = key == "top"
        a0, a1 = (max(0, y0 - self.arm_h), y0) if top else (y1, min(gray.shape[0], y1 + self.arm_h))
        arm_m = cv2.absdiff(gray[a0:a1], self.prev[a0:a1]) > self.thr    # the ledge does not move: no shift
        m = np.vstack([arm_m, lane_m] if top else [lane_m, arm_m]).astype(np.uint8)
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        n, lab = cv2.connectedComponents(m)
        lane_rows = slice(a1 - a0, None) if top else slice(0, y1 - y0)
        for j in hot:
            _, _, _, x0, x1 = self.zones[j]
            cx = x0 + int(np.argmax(prof[x0:x1]))                        # where the hand is in the lane
            win = lab[lane_rows, max(0, cx - self.kw // 2):cx + self.kw // 2 + 1]
            ids, cnt = np.unique(win[win > 0], return_counts=True)
            if not len(ids):
                continue
            ys, xs = np.nonzero(lab == ids[np.argmax(cnt)])
            d = (a1 - a0) - ys if top else ys - (y1 - y0)               # px beyond the lane edge, towards the worker
            if d.max() < .3 * self.arm_h:
                continue                                                  # nothing reaching out of the lane: no arm
            sel = d >= .8 * d.max()
            q = self._who(key, xs[sel].mean(), (a0 if top else y0) + ys[sel].mean())
            if q is not None:
                self.owner[j] = q


class ArmModel:
    """YOLO segmentation of arms (train_arms.py) on the same row strips it was trained on (make_arm_frames.py).
    masks(frame, row) -> (strip top y, [bool mask per arm, strip-sized]); one run per frame and row.
    path: best.pt, or the OpenVINO export (best_int8_openvino_model: ~1.4x faster on CPU, same arms; exported at
    a fixed 224 x 1120, so imgsz must stay that)."""

    def __init__(self, path, cfg, h, conf=.25, imgsz=(224, 1120), every=1):
        from ultralytics import YOLO
        from make_arm_frames import crop_rows
        self.m, self.conf, self.ys = YOLO(str(path), task="segment"), conf, crop_rows(cfg, h)
        self.imgsz, self.every = imgsz, every      # every N: run on every Nth asked frame of a row, reuse between
        self.cache, self.asked, self.last = {}, {}, {}

    def masks(self, frame, row):
        key = (id(frame), row)
        if key not in self.cache:
            if len(self.cache) > 4:
                self.cache.clear()
            self.asked[row] = self.asked.get(row, -1) + 1
            if self.asked[row] % self.every and row in self.last:
                self.cache[key] = self.last[row]          # outlines of a frame ago (~0.07 s): owners barely move
                return self.cache[key]
            y0, y1 = self.ys[row]
            strip = frame[y0:y1]
            r = self.m.predict(strip, imgsz=self.imgsz, conf=self.conf, device="cpu", verbose=False,
                               retina_masks=True)[0]
            ms = [] if r.masks is None else list(r.masks.data.cpu().numpy().astype(bool))
            self.cache[key] = self.last[row] = (y0, [m[:strip.shape[0], :strip.shape[1]] for m in ms])
        return self.cache[key]


class ArmTracker:
    """Arm outlines (as ArmModel) tracked over time with ByteTrack, one tracker per row. step(frame, row) on every
    distinct frame (runs the model on every Nth); for each track it remembers where its hand was while out of
    the lane: the seat it rests in front of. masks(frame, row) -> the last step's (strip top y, masks);
    home_x(row, i) -> median x of mask i's hand at rest (None: not seen at rest yet). Uses only the past (live)."""

    def __init__(self, path, cfg, h, conf=.25, imgsz=(224, 1120), every=2, rest=60, forget=150):
        from ultralytics import YOLO
        from make_arm_frames import crop_rows
        self.m = {row: YOLO(str(path), task="segment") for row in ("top", "bot")}   # own tracker per row
        self.conf, self.imgsz, self.every, self.ys = conf, imgsz, every, crop_rows(cfg, h)
        self.lane = {row: (int(cfg["lanes"][row][0] * h) - self.ys[row][0], int(cfg["lanes"][row][1] * h)
                           - self.ys[row][0]) for row in ("top", "bot")}
        self.rest, self.forget = rest, forget             # hand-at-rest samples kept per track; steps to forget it
        self.n = {"top": -1, "bot": -1}
        self.homes = {"top": {}, "bot": {}}               # track id -> deque of hand x while out of the lane
        self.seen = {"top": {}, "bot": {}}                # track id -> step last seen
        self.cur = {row: (self.ys[row][0], [], []) for row in ("top", "bot")}   # y0, masks, track ids

    def step(self, frame, row):
        self.n[row] += 1
        if self.n[row] % self.every:
            return
        y0, y1 = self.ys[row]
        strip = frame[y0:y1]
        r = self.m[row].track(strip, imgsz=self.imgsz, conf=self.conf, device="cpu", verbose=False,
                              retina_masks=True, persist=True, tracker="bytetrack.yaml")[0]
        masks, tids = [], []
        if r.masks is not None:
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [-1] * len(r.masks)
            ly0, ly1 = self.lane[row]
            for mk, tid in zip(r.masks.data.cpu().numpy().astype(bool), ids):
                mk = mk[:strip.shape[0], :strip.shape[1]]
                masks.append(mk)
                tids.append(int(tid))
                if tid < 0 or mk[max(0, ly0):ly1].any():
                    continue                              # in the lane (or not tracked): not at rest
                ys, xs = np.nonzero(mk)
                if not len(ys):
                    continue
                d = (ly0 - ys) if row == "top" else (ys - ly1)
                hand = xs[d <= d.min() + 3].mean()         # the end nearest the lane
                self.homes[row].setdefault(int(tid), deque(maxlen=self.rest)).append(float(hand))
                self.seen[row][int(tid)] = self.n[row]
        for tid in [t for t, s in self.seen[row].items() if self.n[row] - s > self.forget]:
            self.seen[row].pop(tid)
            self.homes[row].pop(tid, None)
        self.cur[row] = (y0, masks, tids)

    def masks(self, frame, row):
        return self.cur[row][:2]

    def home_x(self, row, i):
        tid = self.cur[row][2][i]
        h = self.homes[row].get(tid)
        return float(np.median(h)) if h and len(h) >= 3 else None


# --------------------------------------------------------------------------- reaches
class ReachDetector:
    """Online: update(t, signal per station, cap seen per station) -> [(station index, reach start time)].
    Uses only the past, so a file run and a live run give the same counts."""

    def __init__(self, n, fps, params, win_s=8., q=30, block_s=.5, nbrs=None):
        self.fps, self.p, self.q = fps, params, q
        self.nbrs = nbrs or [[] for _ in range(n)]                 # next seats in the same row (see neighbours())
        self.peak = np.zeros(n)                                    # highest level in the burst going on now
        self.last_burst = [(-1e9, -1e9, 0.)] * n                   # (start, end, peak) of the last burst
        self.rawmax = np.full(n, -1.)                              # highest raw signal in the burst, till judged,
        self.hpos = np.full(n, .5)                                 # and where across the stretch the hand was then
        self.strad = np.zeros(n, int)                              # frames, till judged, with the hand on a border
        self.nfr = np.zeros(n, int)                                # the next seat sees too; frames till judged
        self.last_edge = [False] * n                               # the last counted reach had its hand on a border
        self.gaps = [deque(maxlen=12) for _ in range(n)]           # time between the last counted pieces
        self.block = max(1, int(round(block_s * fps)))
        self.buf = [[] for _ in range(n)]                         # current block of raw values
        self.blocks = [deque(maxlen=max(1, int(round(win_s / block_s)))) for _ in range(n)]
        self.base = np.zeros(n)
        self.recent = [deque(maxlen=3) for _ in range(n)]         # last 3 frames above baseline: smoothing
        self.seen = [deque(maxlen=max(1, int(round(fps)))) for _ in range(n)]   # cap seen, last second
        self.start = [None] * n                                    # start of the burst going on now
        self.decided = [False] * n                                 # the burst going on now was judged
        self.last_end = np.full(n, -1e9)                           # end of the last burst
        self.last_kept = [False] * n                               # that burst was (part of) a counted reach
        self.last_reach = np.full(n, -1e9)                         # start of the last counted reach
        self.act = np.zeros(n)                                     # for the HUD
        self.votes = [{} for _ in range(n)]                        # whose arm, frames, in the burst going on now
        self.peaks = [deque(maxlen=max(1, int(round(params[k]["rel_s"] / block_s)))) for k in range(n)]
        self.on = np.array([p["on"] for p in params], float)       # thresholds in use, per station
        self.off = np.array([p["off"] for p in params], float)

    def update(self, t, sig, visible, owner=None, pos=None):
        """owner: per station, whose arm is in its lane stretch on this frame (-1 = not known), from LaneSignal.
        A reach whose arm comes from the next seat is that seat's reach: counted there, once.
        pos: per station, where the hand is across its stretch (0 left edge .. 1 right edge), from LaneSignal."""
        out = []
        for k, v in enumerate(sig):
            p = self.p[k]
            b = self.buf[k]
            b.append(float(v))
            if len(b) == self.block:                               # baseline: low part of the last 8 s
                self.blocks[k].append(np.percentile(b, self.q))
                self.base[k] = np.percentile(self.blocks[k], self.q)
                self.peaks[k].append(max(b) - self.base[k])
                if len(self.peaks[k]) >= self.peaks[k].maxlen // 6:  # a hazy seat's hands make smaller changes:
                    lvl = np.percentile(self.peaks[k], p["rel_q"])    # thresholds follow its usual reach height
                    self.on[k] = float(np.clip(p["rel_on"] * lvl, p["on_min"], p["on"]))
                    self.off[k] = self.on[k] * p["off"] / p["on"]
                b.clear()
            self.recent[k].append(float(v) - self.base[k])
            a = self.act[k] = float(np.mean(self.recent[k]))
            self.seen[k].append(bool(visible[k]))
            if self.start[k] is None:
                if a > self.on[k]:
                    self.start[k], self.decided[k], self.votes[k], self.peak[k] = t, False, {}, 0.
                    self.rawmax[k], self.strad[k], self.nfr[k] = -1., 0, 0
                else:
                    continue
            self.peak[k] = max(self.peak[k], a / self.on[k])
            if not self.decided[k] and v >= self.rawmax[k]:
                self.rawmax[k], self.hpos[k] = v, (.5 if pos is None else float(pos[k]))
            if not self.decided[k] and pos is not None:
                self.nfr[k] += 1
                e = p["nb_edge"]
                for q, side in self.nbrs[k]:                       # one arm across the border: our hand at the
                    if ((pos[k] < e and pos[q] > 1 - e) if side < 0 else (pos[k] > 1 - e and pos[q] < e)) \
                            and sig[q] - self.base[q] >= self.off[q]:  # edge, the next seat's at the facing edge
                        self.strad[k] += 1
                        break
            if owner is not None and owner[k] >= 0 and not self.decided[k]:
                self.votes[k][int(owner[k])] = self.votes[k].get(int(owner[k]), 0) + 1
            ending = a < self.off[k]
            dur = t - self.start[k]
            if not self.decided[k] and dur >= p["min_dur"] and (dur >= p["vote_s"] or ending):
                self.decided[k] = True
                self._decide(k, self.start[k], out)
            if ending:
                if not self.decided[k]:
                    self.last_kept[k] = False                      # too short to be a hand
                self.last_burst[k] = (self.start[k], t, self.peak[k])
                self.start[k], self.last_end[k] = None, t
        return out

    def _decide(self, k, s0, out):
        p = self.p[k]
        e = p["nb_edge"]
        mid = e <= self.hpos[k] <= 1 - e
        regap = p["nb_regap"] and self.last_edge[k] and mid and self.votes[k].get(k, 0) >= p["nb_regap"]
        if s0 - self.last_end[k] < p["merge_s"] and self.last_kept[k] and not regap:
            self.last_kept[k] = True                               # same reach, its hand came back in
            return
        if s0 - self.last_reach[k] < self._gap(k, p) and not regap:
            self.last_kept[k] = True                               # too soon after the last piece: same reach
            return                                                 # (unless that one was a hand on the border
            #                                                        and this one is our own arm, mid-stretch)
        if p["nb_strad"] > 0 and self.nfr[k] and self.strad[k] >= p["nb_strad"] * self.nfr[k]:
            self.last_kept[k] = False                              # an arm on the border both seats see: whose it
            return                                                 # is can't be told; it must not block a reach
        v = self.votes[k]
        q = max(v, key=v.get) if v else k
        if q != k and v[q] >= p["vote_min"] and v[q] > p["vote_win"] * v.get(k, 0):
            self.last_kept[k] = False                              # the next seat's arm: not this seat's piece
                                                                   # (and the next burst here is judged afresh),
            if s0 - self.last_reach[q] >= self.p[q]["min_gap"] and np.mean(self.seen[q]) >= self.p[q]["need_present"]:
                self.last_reach[q] = s0                            # but that seat's, if it has not counted it
                out.append((q, s0))
            return
        if np.mean(self.seen[k]) < p["need_present"]:
            self.last_kept[k] = False                              # nobody at the seat: a passer-by's arm
            return
        if p["nb_s"] > 0 and not v.get(k, 0) and self._from_next_seat(k, s0, p):
            self.last_kept[k] = p["nb_keep"] == 1                  # the next seat's arm across the border; keep 1:
            if p["nb_absorb"]:                                     # a burst right after it is the same arm (best
                                                                   # overall; 0 finds 927 T5 84.5 but adds 5 extras)
                self.last_reach[k] = s0                            # its hand may linger here: same rules as a piece
            return
        if self.last_reach[k] > -1e8:
            self.gaps[k].append(s0 - self.last_reach[k])
        self.last_kept[k], self.last_reach[k] = True, s0
        self.last_edge[k] = not mid
        out.append((k, s0))

    def _gap(self, k, p):
        """shortest time between two pieces: min_gap, or for a fast worker gap_frac x their usual time per piece
        (median of the last counted ones), not below gap_lo"""
        if p["gap_frac"] <= 0 or len(self.gaps[k]) < 5:
            return p["min_gap"]
        return float(np.clip(p["gap_frac"] * np.median(self.gaps[k]), p["gap_lo"], p["min_gap"]))

    def _from_next_seat(self, k, s0, p):
        """the hand sits at the edge of this stretch (within nb_edge of it) next to a seat that has a burst of
        its own (going on, or within nb_s of s0) at least nb_ratio x as strong, each against its own threshold:
        that seat's arm reaching over the border"""
        for q, side in self.nbrs[k]:
            if not (self.hpos[k] < p["nb_edge"] if side < 0 else self.hpos[k] > 1 - p["nb_edge"]):
                continue
            if np.mean(self.seen[q]) < self.p[q]["need_present"]:
                continue                                           # nobody there to reach over
            if self.start[q] is not None and self.start[q] <= s0 + p["nb_s"]:
                pk = self.peak[q]
            else:
                bs, be, pk = self.last_burst[q]
                if not (be >= s0 - p["nb_s"] and bs <= s0 + p["nb_s"]):
                    continue
            if pk >= p["nb_ratio"] * self.peak[k]:
                return True
        return False


def params_for(cfg, stations, **kw):
    """global defaults < command line < per worker "lane": {...} in the config"""
    base = dict(DEFAULTS, **{k: v for k, v in kw.items() if v is not None})
    return [dict(base, **cfg["workers"][s.id].get("lane", {})) for s in stations]


def neighbours(cfg, ids):
    """per station index: [(index, side)] of the seats next to it in its row (by the boxes' left edge);
    side -1 = on its left, +1 = on its right"""
    wk = cfg["workers"]
    rows = [wk[i].get("row", i[:1]) for i in ids]
    out = [[] for _ in ids]
    for r in set(rows):
        row = sorted((k for k in range(len(ids)) if rows[k] == r), key=lambda k: wk[ids[k]]["box"][0])
        for a, b in zip(row, row[1:]):
            out[a].append((b, 1))
            out[b].append((a, -1))
    return out


# --------------------------------------------------------------------------- one clip with cached signals
def compute_signals(cfg_path, arm_model=None, by_head=False, arm_every=2, arm_track=False):
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(ROOT / cfg["video_source"]))
    w, h, fps, total = int(cap.get(3)), int(cap.get(4)), cap.get(5), int(cap.get(7))
    stations, _ = load_config(cfg_path, w, h)
    lane, caps = LaneSignal(cfg, stations, w, h), CapFinder(stations)
    if arm_model:
        lane.arm = (ArmTracker if arm_track else ArmModel)(arm_model, cfg, h, every=arm_every)
    lane.by_head, lane.heads = by_head, [None] * len(stations)
    sig = np.zeros((total, len(stations)), np.float32)
    present = np.zeros((total, len(stations)), bool)
    owner = np.full((total, len(stations)), -1, np.int16)
    pos = np.full((total, len(stations)), .5, np.float32)
    seen, n, t0 = [False] * len(stations), 0, time.time()
    for i, (frame, gray) in enumerate(read_frames(cap, total, blur=(3, 3))):
        n = i + 1
        if i % CAP_EVERY == 0:
            found = caps.find(frame)
            seen = [c is not None for c in found]
            lane.heads = [lane.heads[k] if c is None else (c[0] + c[2] / 2, c[1] + c[3] / 2)
                          for k, c in enumerate(found)]          # last place each cap was seen
        present[i], sig[i] = seen, lane.update(gray, frame)
        owner[i] = lane.owner if lane.distinct else -1
        pos[i] = lane.pos
        if n % 1000 == 0:
            print(f"{n}/{total} frames, {n / (time.time() - t0):.0f} fps", flush=True)
    cap.release()
    return dict(sig=sig[:n], present=present[:n], owner=owner[:n], pos=pos[:n], fps=fps, ids=np.array([s.id for s in stations]),
                video=str(cfg["video_source"]))


def count(data, cfg, **kw):
    """cached signals -> {station id: [(reach time, 0, 0)]} with exactly the live counter's logic"""
    fps, ids = float(data["fps"]), list(data["ids"])

    class S:                                                       # params_for only needs .id
        def __init__(self, i):
            self.id = i
    det = ReachDetector(len(ids), fps, params_for(cfg, [S(i) for i in ids], **kw), nbrs=neighbours(cfg, ids))
    per = {sid: [] for sid in ids}
    own, pos = data.get("owner"), data.get("pos")
    for i in range(len(data["sig"])):
        for k, t in det.update(i / fps, data["sig"][i], data["present"][i], None if own is None else own[i],
                               None if pos is None else pos[i]):
            per[ids[k]].append((t, 0, 0))
    return per


def write_result(path, video, fps, per, cfg, method="lane_counter"):
    workers = []
    for sid, evs in per.items():
        ts = [round(a, 2) for a, _, _ in evs]
        gaps = np.diff(ts) if len(ts) > 1 else np.array([])
        workers.append({"worker_id": cfg["workers"][sid].get("cap_id", sid), "stations": [sid], "counted": True,
                        "id_source": "config", "pcs": len(ts),
                        "avg_sec_per_pc": round(float(np.median(gaps)), 2) if len(gaps) else None,
                        "tosses": [{"time_s": t, "station": sid} for t in ts]})
    out = {"video": video, "fps": fps, "method": method, "total_pcs": sum(w["pcs"] for w in workers),
           "workers": workers}
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- live (or a file, frame by frame)
class Live:
    """Everything per frame for a live run: signal, reaches, who is where (caps, OCR), totals per person."""

    def __init__(self, cfg, stations, w, h, fps, a):
        self.st, self.fps, self.cfg = stations, fps, cfg
        self.lane = LaneSignal(cfg, stations, w, h)
        if getattr(a, "arm_model", None):
            self.lane.arm = (ArmTracker if a.arm_track else ArmModel)(a.arm_model, cfg, h, every=a.arm_every)
        self.lane.heads = [None] * len(stations)
        self.det = ReachDetector(len(stations), fps, params_for(cfg, stations, on=a.on, off=a.off,
                                                               merge_s=a.merge_s, min_gap=a.min_gap),
                                 nbrs=neighbours(cfg, [s.id for s in stations]))
        self.caps = CapFinder(stations)
        self.reader = None if a.no_ocr else AsyncCapReader(CapReader())
        self.roster = Roster([s.id for s in stations], [s.cfg_cap for s in stations], fps, a.ocr_every,
                             self.reader is not None)
        self.roster.ABSENT_S = a.absent_s
        self.ledger = Ledger(self.roster, 1.0, 15.0, WORKDAY_S)
        self.cap_fix = cfg.get("cap_fix", {})
        self.found, self.seen = [None] * len(stations), [False] * len(stations)
        self.flash = np.full(len(stations), -1e9)
        self.i = 0
        self.net, self.sched = None, None                          # learned detector; or reaches found beforehand
        if a.reach_model:
            from reach_net import NetDetector
            self.net = NetDetector(self.lane.zones, h, fps, None if a.reach_model == "default" else a.reach_model)

    def reaches(self, t, frame, sig):
        """-> [(seat index, reach time)] to count now"""
        own = self.lane.owner if self.lane.distinct else None
        if self.sched is not None:                                 # found in a first pass: count at the right moment
            out = []
            while self.sched and self.sched[0][1] <= t:
                out.append(self.sched.pop(0))
            return out
        if self.net:
            return self.net.update(t, frame, sig, self.seen, np.full(len(self.st), -1) if own is None else own, self.lane.pos)
        return self.det.update(t, sig, self.seen, own, self.lane.pos)

    def update(self, frame, gray):
        i, t = self.i, self.i / self.fps
        if i % CAP_EVERY == 0:
            self.found = self.caps.find(frame)
            self.seen = [c is not None for c in self.found]
            self.caps.track(frame, self.found)
            self.lane.heads = [self.lane.heads[k] if c is None else (c[0] + c[2] / 2, c[1] + c[3] / 2)
                               for k, c in enumerate(self.found)]   # last place each cap was seen
        self.roster.see(t, self.seen)
        if self.reader:
            for _, k, cid in self.reader.done():
                if cid:
                    self.roster.read(t, k, self.cap_fix.get(cid, cid))
            for k, s in enumerate(self.st):
                if self.roster.ocr_due(k, t):
                    self.reader.submit(i, k, frame, self.found[k], s.rot180)
        sig = self.lane.update(gray, frame)
        for k, t0 in self.reaches(t, frame, sig):
            self.ledger.add(t0, k)
            self.flash[k] = t
        self.i += 1

    def result(self, video, secs):
        led, tosses = self.ledger, {}
        led.refresh()
        for (t, k), (who, cyc, ok) in zip(led.tosses, led.rows):
            tosses.setdefault(who, []).append({"time_s": round(float(t), 2), "station": self.st[k].id,
                                               "cycle_s": None if cyc is None else round(float(cyc), 2),
                                               "cycle_valid": bool(ok)})
        workers = []
        for who, names in led.people():
            n, spc, pps, day = led.stats(who)
            workers.append({"worker_id": who, "stations": names, "counted": True, "id_source": self.roster.source(who),
                            "pcs": int(n), "valid_cycles": int(led.cyc_n[who]),
                            "avg_sec_per_pc": round(float(spc), 2) if spc else None,
                            "avg_pcs_per_sec": round(float(pps), 3) if spc else None,
                            "est_pcs_per_8h": round(float(day)) if spc else None,
                            "tosses": tosses.get(who, [])})
        return {"video": video, "fps": float(self.fps), "method": "reach_net" if self.net or self.sched is not None else "lane_counter", "analysed_s": round(float(secs), 2),
                "total_pcs": len(led.tosses), "workers": workers}

    def draw(self, f):
        h, w = f.shape[:2]
        u = max(.45, w / 2560 * 1.6)
        t = self.i / self.fps
        for k, (s, (_, y0, y1, x0, x1)) in enumerate(zip(self.st, self.lane.zones)):
            hot = t - self.flash[k] < .7
            col = (0, 255, 0) if hot else (255, 200, 0)
            cv2.rectangle(f, (x0 + 1, y0), (x1 - 1, y1), col, 3 if hot else 1)
            if not self.roster.present[k]:
                continue                                           # nobody there: no card (the total is kept)
            who = self.roster.person(k)
            n, spc, _, _ = self.ledger.stats(who)
            name = s.id if who == s.id else f"{s.id} #{who}"
            cw, chh = 150 * u, 46 * u
            x = min(max(0, s.box[0] + 2), w - cw - 2)
            y = s.box[1] + 2 if s.top else s.box[3] - chh - 2
            shade(f, x, y, x + cw, y + chh, .35)
            if hot:
                cv2.rectangle(f, (int(x), int(y)), (int(x + cw), int(y + chh)), (0, 255, 0), 2)
            text(f, f"{name}: {n}", x + 5 * u, y + 20 * u, .62 * u, (0, 255, 0) if hot else (255, 255, 255), 1)
            text(f, f"{spc:.1f} s/pc" if spc else "-- s/pc", x + 5 * u, y + 40 * u, .5 * u, (0, 255, 255), 1)
        shade(f, 0, 0, 470 * u, 30 * u, .35)
        text(f, f"t={t:6.1f}s  TOTAL {len(self.ledger.tosses)} pcs  {sum(self.roster.present)} people",
             8 * u, 21 * u, .62 * u, (255, 255, 255), 1)


def net_reaches(a, cfg_path, cfg, src, seconds=None):
    """a file with the learned detector, exactly as live -> ([(seat index, time)] in time order, seat ids, fps, seconds)"""
    from reach_net import NetDetector
    cap = cv2.VideoCapture(str(src))
    w, h, fps, total = int(cap.get(3)), int(cap.get(4)), cap.get(5), int(cap.get(7))
    if seconds:
        total = min(total, round(seconds * fps))
    stations, _ = load_config(cfg_path, w, h)
    lane, caps = LaneSignal(cfg, stations, w, h), CapFinder(stations)
    det = NetDetector(lane.zones, h, fps, None if a.reach_model == "default" else a.reach_model)
    none, seen, out, n, t0 = np.full(len(stations), -1), [False] * len(stations), [], 0, time.time()
    for i, (frame, gray) in enumerate(read_frames(cap, total, blur=(3, 3))):
        if i % CAP_EVERY == 0:
            seen = [c is not None for c in caps.find(frame)]
        sig = lane.update(gray, frame)
        out += det.update(i / fps, frame, sig, seen, lane.owner if lane.distinct else none, lane.pos)
        n = i + 1
        if n % 1000 == 0:
            print(f"finding reaches: {n}/{total} frames, {n / (time.time() - t0):.0f} fps", flush=True)
    cap.release()
    return sorted(out + det.flush(), key=lambda e: e[1]), [s.id for s in stations], fps, n / fps


def run_stream(a, cfg_path, cfg, src, live):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 < fps <= 120:                                         # streams often report 0 or 90000
        fps = cfg.get("fps", 30.)
    total = 10 ** 12 if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.seconds:
        total = min(total, round(a.seconds * fps))
    stations, _ = load_config(cfg_path, w, h)
    name = ("live_" + Path(cfg_path).stem.replace("stations_config_", "")) if live else Path(src).stem
    kind = "net" if a.reach_model else "lane"
    out_json = a.out / f"{name}_{kind}_result.json"
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{'live' if live else 'file'}: {src}  {w}x{h} @ {fps:g} fps  -> {out_json}"
          + ("  (Ctrl+C or q stops and saves; results saved every minute)" if live else ""), flush=True)
    lv = Live(cfg, stations, w, h, fps, a)
    if a.reach_model and not live:                                 # so the video shows each count when it happens
        lv.sched, lv.net = net_reaches(a, cfg_path, cfg, src, a.seconds)[0], None
    writer = H264Writer(a.out / f"{name}_{kind}_result.mp4", w, h, fps, a.out_width) if a.render else None
    win = "lane counter (q = stop)"
    frames, t0 = read_frames(cap, total, blur=(3, 3)), time.time()
    save = lambda: out_json.write_text(json.dumps(lv.result(str(src) if live else Path(src).name, lv.i / fps),
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        for frame, gray in frames:
            lv.update(frame, gray)
            if writer or a.show:
                lv.draw(frame)
            if writer:
                writer.write(frame)
            if a.show:
                k = min(1., 1600 / w)
                cv2.imshow(win, frame if k == 1 else cv2.resize(frame, None, fx=k, fy=k))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if live and lv.i % round(60 * fps) == 0:
                save()
            if lv.i % 500 == 0:
                lag = f", {lv.i / fps - (time.time() - t0):+.1f} s ahead of real time" if live else ""
                print(f"{lv.i} frames, {lv.i / (time.time() - t0):.0f} fps{lag}, total {len(lv.ledger.tosses)}", flush=True)
    except KeyboardInterrupt:
        print("stopped (Ctrl+C): saving", flush=True)
    finally:
        frames.close()
        cap.release()
        if writer:
            writer.close()
        if a.show:
            cv2.destroyAllWindows()
    if lv.reader:
        lv.reader.wait()
        for _, k, cid in lv.reader.done():
            if cid:
                lv.roster.read(lv.i / fps, k, lv.cap_fix.get(cid, cid))
    save()
    res = json.loads(out_json.read_text(encoding="utf-8"))
    print(" ".join(f"{'/'.join(w_['stations'])} #{w_['worker_id']}:{w_['pcs']}" for w_ in res["workers"]),
          "| total", res["total_pcs"])


# --------------------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", nargs="?", help="clip name: uses configs/stations_config_<clip>.json and its video")
    p.add_argument("--config", help="default: stations_config_<clip>.json")
    p.add_argument("--video", help="rtsp://... / http://... / camera number / a file; default: the config's video")
    p.add_argument("--recompute", action="store_true", help="clip mode: ignore the cached signals")
    p.add_argument("--render", action="store_true", help="also write a video with the counts drawn")
    p.add_argument("--show", action="store_true", help="show the counts in a window while running")
    p.add_argument("--seconds", type=float, help="only the first N seconds")
    p.add_argument("--no-ocr", action="store_true", help="do not read cap numbers (worker = the config's cap_id)")
    p.add_argument("--ocr-every", type=float, default=10., help="s between cap readings once a worker is known")
    p.add_argument("--absent-s", type=float, default=None, help="s unseen before a seat counts as empty")
    p.add_argument("--out", type=Path, default=ROOT / "output")
    p.add_argument("--out-width", type=int, default=1920)
    p.add_argument("--on", type=float, help=f"signal above baseline that starts a reach (default {DEFAULTS['on']})")
    p.add_argument("--off", type=float, help=f"signal above baseline that ends it (default {DEFAULTS['off']})")
    p.add_argument("--merge-s", type=float, help=f"bursts closer than this are one reach (default {DEFAULTS['merge_s']})")
    p.add_argument("--min-gap", type=float, help=f"s between two pieces of one worker (default {DEFAULTS['min_gap']})")
    p.add_argument("--reach-model", nargs="?", const="default", help="learned reach detector (reach_net.py); optional: one .pt or a folder, default models/reachnet_s*.pt")
    p.add_argument("--arm-model", type=Path, help="YOLO arm outlines (train_arms.py) to tell whose arm it is; fastest: runs/arms/v1/weights/best_int8_openvino_model")
    p.add_argument("--arm-every", type=int, default=2, help="run the arm model on every Nth frame (default 2)")
    p.add_argument("--arm-track", action="store_true", help="with --arm-model: track arms (ByteTrack); owner = the seat the hand rests in front of")
    a = p.parse_args()
    if not a.clip and not a.config:
        p.error("give a clip name or --config")
    cfg_path = find_config(a.config or f"stations_config_{a.clip}.json")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    if a.absent_s is None:
        a.absent_s = cfg.get("defaults", {}).get("absent_s", 5.)
    src = str(a.video or (ROOT / cfg["video_source"]))
    live = src.isdigit() or "://" in src

    if live or a.render or a.show or a.video:                     # frame by frame, as live
        run_stream(a, cfg_path, cfg, src, live)
        return
    clip = a.clip or Path(cfg["video_source"]).stem
    if a.reach_model:
        ev, ids, fps, _ = net_reaches(a, cfg_path, cfg, src)
        per = {s: [(t, 0, 0) for k, t in ev if ids[k] == s] for s in ids}
        out = write_result(a.out / f"{clip}_net_result.json", str(cfg["video_source"]), fps, per, cfg, "reach_net")
        print(" ".join(f"{w['stations'][0]}:{w['pcs']}" for w in out["workers"]), "| total", out["total_pcs"])
        return
    cache = a.out / f"{clip}_lane_signals.npz"
    if cache.exists() and not a.recompute:
        data = dict(np.load(cache, allow_pickle=False))
    else:
        data = compute_signals(cfg_path, a.arm_model, arm_every=a.arm_every, arm_track=a.arm_track)
        np.savez_compressed(cache, **data)
    per = count(data, cfg, on=a.on, off=a.off, merge_s=a.merge_s, min_gap=a.min_gap)
    out = write_result(a.out / f"{clip}_lane_result.json", str(data["video"]), float(data["fps"]), per, cfg)
    print(" ".join(f"{w['stations'][0]}:{w['pcs']}" for w in out["workers"]), "| total", out["total_pcs"])


if __name__ == "__main__":
    main()
