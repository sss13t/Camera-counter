"""reach = own arm (model outline, far end nearest own cap) in the outer lane; pieces per seat vs lane_truth_full"""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json, itertools
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
SP = rf"{ROOT}\output\arms_exp"
T = json.load(open(rf"{ROOT}\configs\lane_truth_full.json", encoding="utf-8"))
A = {}
for c in T:
    for row in ("top", "bot"):
        d = dict(np.load(rf"{SP}\{c}_{row}_armlane.npz"))
        for j, s in enumerate(d["ids"]):
            A[(c, str(s))] = (d["inlane"][:, j], float(d["fps"]))
CUR = {}
for c in T:
    cfg = json.load(open(rf"{ROOT}\configs\stations_config_{c}.json", encoding="utf-8"))
    CUR[c] = lc.count(dict(np.load(rf"{ROOT}\output\{c}_lane_signals.npz")), cfg)


def episodes(x, fps, npx, gap, mind, mgap):
    on = x >= npx
    ev, s, last = [], None, -1
    for i, v in enumerate(list(on) + [False] * int(gap * fps + 2)):
        if v:
            if s is None:
                s = i
            last = i
        elif s is not None and (i - last) / fps > gap:
            if (last - s + 1) / fps >= mind and (not ev or s / fps - ev[-1] >= mgap):
                ev.append(s / fps)
            s = None
    return ev


def score(get):
    r, num, den = {}, 0, 0
    for c in T:
        for w in T[c]["windows"]:
            amb = w.get("ambiguous", [])
            ok = lambda t: w["from"] <= t <= w["to"] and not any(a <= t <= b for a, b in amb)
            tr = sum(map(ok, w["reaches"]))
            ts = get(c, w["seat"])
            if not tr:
                continue
            n = sum(map(ok, ts))
            r[c[-3:] + w["seat"]] = (tr, n)
            num, den = num + abs(n - tr), den + tr
    return num / den, r


e0, r0 = score(lambda c, s: [t for t, _, _ in CUR[c][s]])
print(f"current counter: {e0:.1%}")
res = []
for npx, gap, mind, mgap in itertools.product((20, 40, 80, 150), (.2, .4, .7), (.07, .15, .3), (0., 1.5, 2.5)):
    e, r = score(lambda c, s: episodes(*A[(c, s)], npx, gap, mind, mgap) if (c, s) in A else [])
    res.append((e, npx, gap, mind, mgap, r))
res.sort(key=lambda x: x[0])
for e, npx, gap, mind, mgap, r in res[:10]:
    print(f"{e:.1%} npx={npx} gap={gap} mind={mind} mgap={mgap}")
e, npx, gap, mind, mgap, r = res[0]
print("best per seat (counted/truth):", " ".join(f"{k}:{n}/{t}" for k, (t, n) in r.items()))
print("current per seat           :", " ".join(f"{k}:{n}/{t}" for k, (t, n) in r0.items()))
