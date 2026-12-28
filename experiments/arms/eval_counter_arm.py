"""Counter with an arm model (as lane_counter --arm-model [--arm-track]) vs the default, on lane_truth_full.

    python experiments/arms/eval_counter_arm.py TAG MODEL [--track] [--every N] [--reuse]
        -> output/arms_exp/<clip>_<TAG>.npz, then pieces off per seat, with and without the 135927 B2 override
"""
import sys, json, copy, argparse
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)
import numpy as np
import lane_counter as lc

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("model")
ap.add_argument("--track", action="store_true")
ap.add_argument("--every", type=int, default=2)
ap.add_argument("--reuse", action="store_true")
a = ap.parse_args()
OUT = _Path(ROOT) / "output" / "arms_exp"
T = json.load(open(rf"{ROOT}\configs\lane_truth_full.json", encoding="utf-8"))
CFG = {c: json.load(open(rf"{ROOT}\configs\stations_config_{c}.json", encoding="utf-8")) for c in T}
NOB2 = copy.deepcopy(CFG)
NOB2["20261223-135927"]["workers"]["B2"].pop("lane", None)
OLD = {c: dict(np.load(rf"{ROOT}\output\{c}_lane_signals.npz")) for c in T}
NEW = {}
for c in T:
    f = OUT / f"{c}_{a.tag}.npz"
    if a.reuse and f.exists():
        NEW[c] = dict(np.load(f))
    else:
        NEW[c] = lc.compute_signals(rf"{ROOT}\configs\stations_config_{c}.json", a.model, by_head=True,
                                    arm_every=a.every, arm_track=a.track)
        np.savez_compressed(f, **NEW[c])


def score(D, cfgs):
    r, num, den = {}, 0, 0
    for c in T:
        per = lc.count(D[c], cfgs[c])
        for w in T[c]["windows"]:
            amb = w.get("ambiguous", [])
            ok = lambda t: w["from"] <= t <= w["to"] and not any(x <= t <= y for x, y in amb)
            tr = sum(map(ok, w["reaches"]))
            if tr:
                n = sum(ok(t) for t, _, _ in per[w["seat"]])
                r[c[-3:] + w["seat"]] = (tr, n)
                num, den = num + abs(n - tr), den + tr
    return num / den, r


for name, D in (("current", OLD), (a.tag, NEW)):
    for cn, cfgs in (("with B2 override", CFG), ("without", NOB2)):
        e, r = score(D, cfgs)
        print(f"{name:14s} {cn:17s} {e:.1%}  " + " ".join(f"{k}:{n}/{t}" for k, (t, n) in r.items() if n != t))
