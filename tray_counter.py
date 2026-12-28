"""Counter for the pink-cap line: one finished shrimp = one shrimp dropped into the worker's own tray.

    python tray_counter.py                         # uses stations_config_pink.json

No neural network is needed: a tray is perfectly still between drops, so a drop shows up as a short burst of motion
inside the tray that leaves its content changed. Ignored: arms/scissors reaching across a tray, slow shadows, moved trays
(give each tray position its own time range in the config) and a second burst within `min_gap` seconds.

Start of work: after a drop the hand goes straight out for the next shrimp (middle lane or the pile in front of the worker).
The moment it comes back is taken as the pick, so work time = pick -> drop. Without such a reach the pick is left empty.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from main import WORKDAY_S, H264Writer, text

ROOT = Path(__file__).resolve().parent


def load(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    w, h = cfg["resolution"]
    trays = {}
    for sid, d in cfg["workers"].items():
        trays[sid] = [(t.get("from_s", 0), t.get("to_s", 1e9), [round(v * s) for v, s in zip(t["box"], (w, h, w, h))])
                      for t in d.get("trays", [])]
    return cfg, trays


class HandDepth:
    """How far (px) each worker's glove is past the table rail, per frame. -20 when it is not over the table."""

    def __init__(self, cfg):
        w, h = cfg["resolution"]
        self.k = h / 682                         # sizes below were chosen on a 682 px high picture
        self.x = np.arange(w)
        self.rail = {r: np.linspace(a * h, b * h, w) for r, (a, b) in cfg["rails"].items()}
        self.row = {r: [] for r in self.rail}    # index, centre, and the x range this worker's arms come from
        for i, d in enumerate(cfg["workers"].values()):
            a, b = d["box"][0] * w, d["box"][2] * w
            lo, hi = [v * w for v in d["reach_x"]] if "reach_x" in d else (a - 25 * self.k, b + 25 * self.k)
            self.row[d["row"]].append((i, (a + b) / 2, lo, hi))
        self.n = len(cfg["workers"])

    def __call__(self, frame):
        out, k = np.full(self.n, -20.), self.k
        for r, rail in self.rail.items():
            sign = 1 if r == "top" else -1
            edge = sorted((rail.min() - sign * 40 * k, rail.max() + sign * 40 * k, rail.min() + sign * 115 * k, rail.max() + sign * 115 * k))
            y0, y1 = max(0, int(edge[0])), int(edge[-1])
            m = cv2.inRange(cv2.cvtColor(frame[y0:y1], cv2.COLOR_BGR2HSV), (90, 125, 130), (107, 255, 255))
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            for j in range(1, n):
                x, y, w, h, area = st[j]
                if area < 60 * k * k:
                    continue
                ys, xs = np.nonzero(lab[y:y + h, x:x + w] == j)
                xs = xs + x
                d = sign * (ys + y + y0 - rail[xs])
                far = np.percentile(d, 92)
                if far > 115 * k:
                    continue                     # comes from the other side of the table
                base = xs[d <= np.percentile(d, 15)].mean()                  # where the arm comes from
                own = [(abs(base - c), i) for i, c, lo, hi in self.row[r] if lo <= base <= hi]
                if own:
                    i = min(own)[1]
                    out[i] = max(out[i], far)
        return out


class Presence:
    """Is somebody standing at each station? Share of pink (cap, sleeves) on the person's side of the table rail."""
    ARRIVE, LEAVE = .14, .085                    # nobody or a passer-by: up to .12; a worker: usually .18 to .4
    ABSENT_S = 5.0                               # hidden only after this long, so bending away does not flicker

    def __init__(self, cfg):
        w, h = cfg["resolution"]
        k, self.areas = h / 682, []
        for d in cfg["workers"].values():
            x1, x2 = int(d["box"][0] * w), int(d["box"][2] * w)
            a, b = cfg["rails"][d["row"]]
            y = int((a + (b - a) * (x1 + x2) / 2 / w) * h)
            self.areas.append((max(0, y - int(125 * k)), y, x1, x2) if d["row"] == "top" else (y, y + int(140 * k), x1, x2))

    def share(self, frame):
        out = []
        for y1, y2, x1, x2 in self.areas:
            hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            out.append(np.count_nonzero(cv2.inRange(hsv, (145, 28, 110), (179, 190, 255))) / hsv[..., 0].size)
        return out

    def timeline(self, shares, per_s):
        """shares: (samples, workers) taken per_s times a second -> same shape, True while the worker is there"""
        out = np.zeros(shares.shape, bool)
        half = max(1, round(per_s / 2))
        for j in range(shares.shape[1]):
            here, last = False, -1e9
            for i in range(len(shares)):
                v = np.median(shares[max(0, i - half):i + half + 1, j])
                if v >= (self.LEAVE if here else self.ARRIVE):
                    here, last = True, i
                elif here and i - last > self.ABSENT_S * per_s:
                    here = False
                out[i, j] = here
        return out


def picks(depth, times, fps, k=1.):
    """For each drop: the time its shrimp was picked, or None. The reach must follow the previous drop directly."""
    d = np.convolve(np.pad(depth, 2, mode="edge"), np.ones(5) / 5, "valid")
    on = np.concatenate([[False], d > np.median(d) + 18 * k, [False]])
    a, b = np.flatnonzero(~on[:-1] & on[1:]), np.flatnonzero(on[:-1] & ~on[1:]) - 1
    out = [(x / fps, y / fps, d[x:y + 1].max() - np.median(d)) for x, y in zip(a, b) if y - x >= .1 * fps]
    res = [None]                                 # the first shrimp was picked before we were watching
    for prev, nxt in zip(times, times[1:]):
        end = first = None
        for x, y, deep in out:
            if y < prev - .1 or x > nxt - .7:
                continue
            if end is None:
                if x <= prev + 1.5:
                    end, first = y, deep
                continue
            quick = end - prev < .3              # that was only the hand letting go; the real reach comes next
            if x - end > (2 if quick else 1.2):
                break
            if deep >= (.5 * first if first < 35 * k else max(30 * k, .5 * first)):  # further real reaches = gathering; shallow ones = working at the edge
                end = y
        res.append(end if end is not None and end < nxt - .5 else None)
    return res


PRESENCE_STEP = 5                                # look for people on every 5th frame


def read_table(video, trays, seconds, hand, people=None):
    """-> fps, frame count, {worker: [(first frame, gray crops, glove masks)] per tray position}, hand depths, pink shares.
    Only the tray crops are kept, so long clips fit in memory."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    pad = max(1, round(.067 * fps))              # drops() compares with the frame this far back
    segs = {s: [(max(0, round(t0 * fps) - pad), min(1e9, t1 * fps), box, [], []) for t0, t1, box in t] for s, t in trays.items()}
    ys = [b for t in trays.values() for _, _, b in t]
    y0, y1 = min(b[1] for b in ys), max(b[3] for b in ys)
    n, depth, shares = 0, [], []
    while not seconds or n < seconds * fps:
        ok, f = cap.read()
        if not ok:
            break
        depth.append(hand(f))
        if people and n % PRESENCE_STEP == 0:
            shares.append(people.share(f))
        f = f[y0:y1]
        gray = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        glove = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), (90, 110, 110), (118, 255, 255)) > 0
        for t in segs.values():
            for lo, hi, (xa, ya, xb, yb), g, h in t:
                if lo <= n < hi:
                    g.append(gray[ya - y0:yb - y0, xa:xb].copy())
                    h.append(glove[ya - y0:yb - y0, xa:xb].copy())
        n += 1
    cap.release()
    return fps, n, {s: [(lo, np.array(g), np.array(h)) for lo, _, _, g, h in t] for s, t in segs.items()}, np.array(depth), np.array(shares)


def tray_motion(crops, fps, contrast):
    """-> per tray position: (first frame, gray, glove, moving share per frame)"""
    out, step = [], max(1, round(.067 * fps))
    for first, g, h in crops:
        if len(g) < fps:
            continue
        g = g.astype(np.int16)
        diff = (np.abs(g[step:] - g[:-step]) > contrast) & ~h[step:] & ~h[:-step]
        mv = np.array([cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).mean() for d in diff])
        out.append((first + step, g[step:], h[step:], mv))
    return out


def picture_pulses(motion, n):
    """Per frame, the motion most trays show at the same moment = the picture itself flickering (video compression, light)."""
    m = np.full((len(motion), n), np.nan)
    for r, segs in enumerate(motion.values()):
        for first, _, _, mv in segs:
            m[r, first:first + len(mv)] = mv
    seen = np.isfinite(m).sum(0)
    return np.where(seen >= 5, np.nan_to_num(np.sort(np.nan_to_num(m, nan=0), 0)[-(len(m) // 3 + 1)]), 0.)


def hand_out(depth, fps, k=1.):
    """Frames where the worker's own hand is reaching out, or did so a moment ago (a thrown shrimp lands a bit later)."""
    d = np.convolve(np.pad(np.clip(depth, -20, 120 * k), 2, mode="edge"), np.ones(5) / 5, "valid")
    on = d > np.median(d) + 10 * k
    n = round(.4 * fps)
    return np.convolve(on, np.ones(n), "full")[:len(on)] > 0


def tray_shifted(before, after, level, change, check, reach=4):
    """check = [min change share, max share left]: for a big change only, line the after-picture up with the before
    one (shifts up to `reach` px). If most of the change goes away, the tray itself was nudged (e.g. a tray carried
    past knocked it), not a shrimp dropped in."""
    if not check or change < check[0]:
        return False
    b, a, best = before.astype(np.float32), after.astype(np.float32), change
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            w = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            best = min(best, cv2.medianBlur((np.abs(b - w)[reach:-reach, reach:-reach] > level).astype(np.uint8), 3).mean())
    return best < check[1] * change


def placed_drops(g, h, lo, fps, a, contrast, min_change, reach, factor, min_glove, found, arms):
    """Shrimp laid down gently: the glove covers the spot, so the tray barely 'moves', but the picture after differs
    clearly from the one before. Counted only while the owner's hand is out, with some glove over the tray (the
    owner's hand, not a far arm) and no more than max_glove (not an arm passing). -> [(time, 0, change)]"""
    s, out, step = (lambda x: round(x * fps)), [], 2
    hand = h.mean(axis=(1, 2))
    curve = np.zeros(len(g))
    for i in range(s(.55), len(g) - s(.57), step):
        if not reach[lo + i]:
            continue
        before, after = np.median(g[i - s(.55):i - s(.23)], 0), np.median(g[i + s(.27):i + s(.57)], 0)
        curve[i:i + step] = cv2.medianBlur((np.abs(before - after) > contrast + 3).astype(np.uint8), 3).mean()
    for i in np.argsort(-curve, kind="stable"):
        if curve[i] < factor * min_change:
            break
        t = float((lo + i) / fps)
        if any(abs(t - f[0]) < a.min_gap for f in found + out):
            continue                             # (the arms list is not used: the owner's own hand laying the shrimp
        glove = hand[max(0, i - s(.6)):i + s(.3)].max()   # down covers the tray and lands in it; the glove test below suffices)
        if min_glove <= glove <= a.max_glove:
            out.append((t, 0., float(curve[i])))
    return out


def drops(motion, pulse, fps, a, min_motion, contrast=22, min_change=None, reach=None, placed=None):
    """-> [(time, motion share, lasting change share)] for one worker's tray.
    placed = [factor, min glove share]: also count gentle drops (see placed_drops); needs hand_assist."""
    found, arms, s = [], [], lambda x: round(x * fps)
    min_change = a.min_change if min_change is None else min_change
    for lo, g, h, mv in motion:
        hand = h.mean(axis=(1, 2))
        gain = mv - 2 * pulse[lo:lo + len(mv)]
        combo = getattr(a, "combo", None)
        for i in np.argsort(-gain, kind="stable"):                # strongest burst first
            if gain[i] <= 0:
                break
            helped = reach is not None and reach[lo + i]                     # weaker evidence is enough while the hand is out
            need_m = min_motion * (a.hand_factor if helped else 1)
            if mv[i] < need_m * (combo[0] if combo else 1):
                continue
            t = float((lo + i) / fps)
            if any(abs(t - f[0]) < a.min_gap for f in found) or any(abs(t - x) < 1 for x in arms):
                continue
            if mv[i] < 3 * pulse[lo + i]:
                continue                         # a third of all trays moved too: flicker, not a shrimp
            if hand[max(0, i - s(.27)):i + s(.3)].max() > a.max_glove:
                arms.append(t)                   # an arm is reaching across: skip its arrival and departure too
                continue
            pre, post = g[max(0, i - s(.55)):max(1, i - s(.23))], g[min(len(g) - 2, i + s(.27)):i + s(.57)]
            before, after = np.median(pre, 0), np.median(post, 0)
            change = cv2.medianBlur((np.abs(before - after) > contrast + 3).astype(np.uint8), 3).mean()
            need_c = min_change * (a.hand_factor if helped else 1)
            if mv[i] >= need_m and change >= need_c:
                ok = True
            elif combo:                          # one test just short, the other clearly passed: the two together decide
                ok = change >= need_c * combo[0] and (mv[i] / need_m) * (change / need_c) >= combo[1]
            else:
                ok = False
            if ok and tray_shifted(before, after, contrast + 3, change, getattr(a, "shift_check", None)):
                arms.append(t)                   # the rest of the knock (smaller changes) must not count either
                continue
            if ok:
                found.append((t, float(mv[i]), float(change)))
        if placed and reach is not None:
            found += placed_drops(g, h, lo, fps, a, contrast, min_change, reach, placed[0], placed[1], found, arms)
    return sorted(found)


def step_curves(crops, fps, n):
    """For murky pictures and full trays ("detector": "step" in the config). Per tray and frame: how much the averaged
    picture just before differs from the one just after (averaging removes the noise), in gray levels over the ~60 pixels
    that changed most. A jump that most trays show together is the picture itself and is subtracted.
    (Masking bright glare pixels was tried for T2 on the blur clip, 2026-12-23: no help, and it moved other drops.)"""
    wide, gap, out = round(.47 * fps), max(1, round(.13 * fps)), {}
    for s, segs in crops.items():
        c = np.zeros(n)
        for first, g, h in segs:
            if len(g) < 4 * wide:
                continue
            g = np.stack([cv2.GaussianBlur(x, (5, 5), 0) for x in g]).astype(np.float32)
            g -= g.mean((1, 2), keepdims=True)
            total = np.concatenate([np.zeros((1, *g.shape[1:])), np.cumsum(g, 0, dtype=np.float64)])
            for t in range(wide + gap, len(g) - wide - gap):
                d = np.abs(total[t - gap] - total[t - gap - wide] - total[t + gap + wide] + total[t + gap]) / wide
                c[first + t] = np.partition(d.ravel(), -60)[-60:].mean()
            arm = np.convolve(h.mean((1, 2)), np.ones(round(1.33 * fps)), "same") > .8
            c[first:first + len(g)][arm[:n - first]] = 0
        out[s] = c
    if len(out) >= 8:
        together = np.sort(np.stack(list(out.values())), 0)[-6]
        out = {s: np.maximum(c - together, 0) for s, c in out.items()}
    return out


def step_drops(curve, depth, fps, a, min_step, min_hand, max_step=None, max_hand=None):
    """-> [(time, hand reach in standard deviations, step in gray levels)]: the tray changed while its owner reached out.
    max_step: a step far bigger than one shrimp makes (glare changing, the tray moved) is skipped, with its surroundings.
    max_hand: a "reach" far beyond what this worker ever does is a neighbour's arm passing over the tray: skipped too."""
    d = np.convolve(np.pad(np.clip(depth, -20, 120), 2, mode="edge"), np.ones(5) / 5, "valid")
    z = (d - d.mean()) / (d.std() + 1e-6)
    b, f = round(.53 * fps), round(.33 * fps)
    reach = np.array([z[max(0, i - b):i + f].max() for i in range(len(z))])
    y, found, gap = np.where(reach >= min_hand, curve, 0), [], round(a.min_gap * fps)
    while y.max() >= min_step:
        i = int(y.argmax())
        if (max_step is None or y[i] <= max_step) and (max_hand is None or reach[i] <= max_hand):
            found.append((i / fps, float(reach[i]), float(y[i])))
        y[max(0, i - gap):i + gap + 1] = 0
    return sorted(found)


def stats(times, a):
    cyc = [b - c for c, b in zip(times, times[1:]) if b - c <= a.max_cycle]
    m = float(np.mean(cyc)) if cyc else None
    return len(times), m, len(cyc)


def per_hour(count, segs, now, least=10.):
    """Real output per hour, pauses included: pieces / time the tray has been watched. None in the first seconds."""
    seen = sum(max(0., min(now, t1) - t0) for t0, t1, _ in segs)
    return count * 3600 / seen if seen >= least else None


def render(video, out, cfg, trays, found, picked, here, fps, n, a, y_pad=140):
    cap = cv2.VideoCapture(str(video))
    w, h = cfg["resolution"]
    k = 1920 / w
    H = round(h * k) + 2 * y_pad
    wr = H264Writer(out, 1920, H, fps, 1920)
    row = {r: sorted((d["box"][0] + d["box"][2], s) for s, d in cfg["workers"].items() if d["row"] == r) for r in ("top", "bot")}
    slot = {s: (r, i, len(row[r])) for r in row for i, (_, s) in enumerate(row[r])}
    try:
        for i in range(n):
            ok, f = cap.read()
            if not ok:
                break
            t = i / fps
            img = np.zeros((H, 1920, 3), np.uint8)
            img[y_pad:H - y_pad] = cv2.resize(f, (1920, H - 2 * y_pad), interpolation=cv2.INTER_CUBIC)
            total = 0
            for who, (s, d) in enumerate(cfg["workers"].items()):
                times = [x[0] for x in found[s] if x[0] <= t]
                total += len(times)
                if not here[min(i // PRESENCE_STEP, len(here) - 1), who]:
                    continue                     # nobody there: no card and no tray frame (the total is kept)
                hot = bool(times) and t - times[-1] < .8
                col = (0, 255, 0) if hot else (255, 255, 255)
                for t0, t1, (x1, ya, x2, yb) in trays[s]:
                    if t0 <= t < t1:
                        p, q = (round(x1 * k), round(ya * k) + y_pad), (round(x2 * k), round(yb * k) + y_pad)
                        cv2.rectangle(img, p, q, col, 4 if hot else 2)
                        text(img, d["cap_id"], p[0], p[1] - 5, .55, col, 2)
                r, j, m = slot[s]
                x, y = round(j * 1920 / m) + 6, 4 if r == "top" else H - y_pad + 6
                cnt, c, _ = stats(times, a)
                if hot:
                    cv2.rectangle(img, (x - 4, y), (x + 1920 // m - 12, y + 130), (0, 255, 0), 3)
                text(img, f"#{d['cap_id']}: {cnt} pcs" + (" ?" if d.get("unverified") else ""), x + 4, y + 27, .8, col, 2)
                text(img, f"{c:.1f} s/pc  {60 / c:.1f}/min" if c else "-- s/pc", x + 4, y + 52, .58, (0, 255, 255), 2)
                text(img, f"8h: {WORKDAY_S / c:,.0f}" if c else "8h: --", x + 4, y + 75, .58, (120, 255, 120), 2)
                done = len(times)                # shrimp number `done` is the one being worked on now
                start = picked[s][done] if done < len(picked[s]) else None
                if start is not None and t >= start:
                    text(img, f"working {t - start:.1f} s", x + 4, y + 121, .58, (255, 255, 255), 2)
                elif start is not None and done:
                    text(img, "picking", x + 4, y + 121, .58, (0, 165, 255), 2)
                else:
                    text(img, "--", x + 4, y + 121, .58, (150, 150, 150), 2)
                real = per_hour(cnt, trays[s], t)
                text(img, f"actual {real:,.0f}/h" if real is not None else "actual --/h", x + 4, y + 98, .58, (255, 200, 90), 2)
            text(img, f"t={t:5.1f}s  TOTAL {total} pcs", 620, y_pad + 45, 1.1, (255, 255, 255), 3)
            wr.write(img)
    finally:
        cap.release()
        wr.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=ROOT / "configs" / "stations_config_pink.json")
    p.add_argument("--video")
    p.add_argument("--seconds", type=float)
    p.add_argument("--out", type=Path, default=ROOT / "output")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--min-motion", type=float, default=.045, help="share of the tray that moves (a worker can override it in the config)")
    p.add_argument("--min-change", type=float, default=.015, help="share of the tray that stays changed")
    p.add_argument("--max-glove", type=float, default=.15, help="more glove than this over the tray = an arm passing")
    p.add_argument("--min-gap", type=float, default=2.0, help="s between two pieces of one worker")
    p.add_argument("--hand-factor", type=float, default=.5, help="with hand_assist in the config: thresholds while the owner's hand is out")
    p.add_argument("--max-cycle", type=float, default=40.0, help="longer gaps are pauses, not cycles")
    p.add_argument("--combo", type=float, nargs=2, default=None, metavar=("SHARE", "PRODUCT"),
                   help="also count a drop when motion or change is only SHARE of its threshold but "
                        "(motion/threshold)*(change/threshold) >= PRODUCT, e.g. 0.8 2")
    a = p.parse_args()
    if not Path(a.config).exists() and (ROOT / "configs" / Path(a.config).name).exists():
        a.config = ROOT / "configs" / Path(a.config).name     # a bare name: look in configs/
    cfg, trays = load(a.config)
    a.combo = a.combo or cfg.get("combo")        # per clip: off where neighbours' arms pass over the trays
    a.shift_check = cfg.get("shift_check")       # per clip: [0.15, 0.5] skips big changes that are the tray being nudged
    video = Path(a.video) if a.video else ROOT / cfg["video_source"]
    people = Presence(cfg)
    fps, n, crops, depth, shares = read_table(video, trays, a.seconds, HandDepth(cfg), people)
    here = people.timeline(shares, fps / PRESENCE_STEP)
    if cfg.get("detector") == "step":
        curves = step_curves(crops, fps, n)
        found = {s: step_drops(curves[s], depth[:, i], fps, a, cfg["workers"][s].get("min_step", cfg.get("min_step", 2.)),
                               cfg["workers"][s].get("min_hand", cfg.get("min_hand", 1.)),
                               cfg["workers"][s].get("max_step", cfg.get("max_step")),
                               cfg["workers"][s].get("max_hand", cfg.get("max_hand"))) for i, s in enumerate(crops)}
    else:
        contrast = cfg.get("contrast", 22)           # gray levels; lower it when the shrimp are nearly the colour of the tray
        level = {s: cfg["workers"][s].get("contrast", contrast) for s in crops}
        motion = {s: tray_motion(c, fps, level[s]) for s, c in crops.items()}
        pulse = picture_pulses(motion, n)
        found = {s: drops(m, pulse, fps, a, cfg["workers"][s].get("min_motion", cfg.get("min_motion", a.min_motion)), level[s],
                          cfg["workers"][s].get("min_change", cfg.get("min_change")),
                          hand_out(depth[:, i], fps, cfg["resolution"][1] / 682) if cfg["workers"][s].get("hand_assist", cfg.get("hand_assist")) else None,
                          cfg["workers"][s].get("placed"))
                 for i, (s, m) in enumerate(motion.items())}
    picked = {s: picks(depth[:, i], [x[0] for x in found[s]], fps, cfg["resolution"][1] / 682) for i, s in enumerate(cfg["workers"])}
    a.out.mkdir(parents=True, exist_ok=True)
    stem, workers = video.stem, []
    for s, d in cfg["workers"].items():
        cnt, c, valid = stats([x[0] for x in found[s]], a)
        real = per_hour(cnt, trays[s], n / fps)
        work = [x[0] - b for x, b in zip(found[s], picked[s]) if b is not None]                       # pick -> drop
        idle = [b - x[0] for x, b in zip(found[s], picked[s][1:]) if b is not None]                    # drop -> next pick
        workers.append({"worker_id": d["cap_id"], "station": s, "pcs": cnt, "verified": not d.get("unverified", False), "valid_cycles": valid,
                        "avg_sec_per_pc": round(c, 2) if c else None, "avg_pcs_per_min": round(60 / c, 2) if c else None,
                        "est_pcs_per_8h": round(WORKDAY_S / c) if c else None,
                        "actual_pcs_per_hour": None if real is None else round(real),
                        "avg_work_s": round(float(np.mean(work)), 2) if work else None,
                        "avg_pick_s": round(float(np.mean(idle)), 2) if idle else None, "timed_pcs": len(work),
                        "drops": [{"time_s": round(t, 2), "picked_s": None if b is None else round(b, 2),
                                   "work_s": None if b is None else round(t - b, 2), "motion": round(m, 3), "change": round(q, 3)}
                                  for (t, m, q), b in zip(found[s], picked[s])]})
        print(f"{s:3} #{d['cap_id']} {cnt:3} pcs", f"{c:5.1f} s/pc" if c else "   --", f"{real:5.0f}/h actual" if real is not None else "", "" if workers[-1]["verified"] else "  (not reliable)", *(f"{x[0]:.1f}" for x in found[s]))
    total = sum(x["pcs"] for x in workers)
    print("total", total, f"in {n / fps:.1f}s")
    (a.out / f"{stem}_result.json").write_text(json.dumps({"video": video.name, "fps": fps, "analysed_s": round(n / fps, 2), "total_pcs": total,
                                                           "workers": workers}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(a.out / f"{stem}_pieces.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["worker_id", "piece", "picked_s", "done_s", "work_s"])
        for x in workers:
            for i, d in enumerate(x["drops"], 1):
                wr.writerow([x["worker_id"], i, d["picked_s"], d["time_s"], d["work_s"]])
    with open(a.out / f"{stem}_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        keys = [k for k in workers[0] if k != "drops"]
        wr = csv.DictWriter(fh, keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(workers)
    if not a.no_video:
        render(video, a.out / f"{stem}_result.mp4", cfg, trays, found, picked, here, fps, n, a)


if __name__ == "__main__":
    main()
