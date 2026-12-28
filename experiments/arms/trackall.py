"""reach = a tracked arm (ByteTrack) entering the outer lane; owner decided once per track (nearest cap to its far
end when it reaches out furthest). Pieces per seat vs lane_truth_full, against the current counter and per-frame."""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json, itertools
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
SP = rf"{ROOT}\output\arms_exp"
T = json.load(open(rf"{ROOT}\configs\lane_truth_full.json", encoding="utf-8"))
import os
if os.environ.get('ONLY'): T = {k: v for k, v in T.items() if k.endswith(os.environ['ONLY'])}
TR = {(c, row): dict(np.load(rf"{SP}\{c}_{row}_tracks.npz")) for c in T for row in ("top", "bot")}


def reaches(c, row, npx, gap, mind, mgap, own="track"):
    d = TR[(c, row)]
    R, H, ids, fps = d["recs"], d["heads"], [str(s) for s in d["ids"]], float(d["fps"])
    out = {s: [] for s in ids}
    for tid in np.unique(R[:, 1]):
        r = R[R[:, 1] == tid]
        fr = r[:, 0].astype(int)

        def owner(rows):
            k = int(np.argmax(rows[:, 5]))            # the frame it reaches out furthest
            f, fx, fy = int(rows[k, 0]), rows[k, 3], rows[k, 4]
            dist = np.hypot(H[f, :, 0] - fx, H[f, :, 1] - fy)
            return None if np.all(np.isnan(dist)) else ids[int(np.nanargmin(dist))]
        def home(rows):
            """seat in front of which the hand rests (frames out of the lane): nearest cap by x"""
            out_ = rows[rows[:, 2] == 0]
            if not len(out_):
                return owner(rows)
            hx = np.nanmedian(H[out_[:, 0].astype(int), :, 0], axis=0)
            if np.all(np.isnan(hx)):
                return owner(rows)
            return ids[int(np.nanargmin(np.abs(hx - np.median(out_[:, 7]))))]
        tw = owner(r) if own == "track" else home(r) if own == "home" else None
        on = r[:, 2] >= npx
        s, last = None, None
        segs = []
        for i, v in enumerate(on):
            if v:
                if s is None:
                    s = i
                elif (fr[i] - fr[last]) / fps > gap:
                    segs.append((s, last)); s = i
                last = i
        if s is not None:
            segs.append((s, last))
        for a, b in segs:
            if (fr[b] - fr[a]) / fps + 1 / fps < mind:
                continue
            if own in ("track", "home"):
                q = tw
            elif own == "episode":
                q = owner(r[a:b + 1])
            else:                                     # home2: where the hand rests within 2 s of this reach
                near = (fr >= fr[a] - 2 * fps) & (fr <= fr[b] + 2 * fps)
                q = home(r[near])
            if q is not None:
                out[q].append(fr[a] / fps)
    for q in out:                                     # one worker: pieces at least mgap apart
        ev, keep = sorted(out[q]), []
        for t in ev:
            if not keep or t - keep[-1] >= mgap:
                keep.append(t)
        out[q] = keep
    return out


def score(get):
    r, num, den = {}, 0, 0
    for c in T:
        for w in T[c]["windows"]:
            amb = w.get("ambiguous", [])
            ok = lambda t: w["from"] <= t <= w["to"] and not any(a <= t <= b for a, b in amb)
            tr = sum(map(ok, w["reaches"]))
            if not tr:
                continue
            n = sum(map(ok, get(c, w["seat"])))
            r[c[-3:] + w["seat"]] = (tr, n)
            num, den = num + abs(n - tr), den + tr
    return num / den, r


res = []
for npx, gap, mind, mgap, own in itertools.product((20, 40, 80), (.2, .4, .7), (.07, .15, .3), (0., 1.5, 2.5),
                                                  ("track", "episode", "home", "home2")):
    P = {c: {**reaches(c, "top", npx, gap, mind, mgap, own), **reaches(c, "bot", npx, gap, mind, mgap, own)}
         for c in T}
    e, r = score(lambda c, s: P[c].get(s, []))
    res.append((e, npx, gap, mind, mgap, own, r))
res.sort(key=lambda x: x[0])
for e, npx, gap, mind, mgap, own, r in res[:10]:
    print(f"{e:.1%} npx={npx} gap={gap} mind={mind} mgap={mgap} owner={own}")
for o in ("track", "episode", "home", "home2"):
    e, npx, gap, mind, mgap, own, r = next(x for x in res if x[5] == o)
    print(f"best owner={o}: {e:.1%} (npx={npx} gap={gap} mind={mind} mgap={mgap})",
          " ".join(f"{k}:{n}/{t}" for k, (t, n) in r.items() if n != t))

