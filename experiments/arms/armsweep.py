"""re-tune the vote / neighbour knobs on the arm-model owners (output/arms_exp/*_arm.npz) vs the old ones"""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json, copy, itertools
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
from pathlib import Path
SP = Path(ROOT) / "output" / "arms_exp"
T = json.loads(Path(rf"{ROOT}\configs\lane_truth_full.json").read_text(encoding="utf-8"))
CFG = {c: json.loads(Path(rf"{ROOT}\configs\stations_config_{c}.json").read_text(encoding="utf-8")) for c in T}
NOB2 = copy.deepcopy(CFG)
NOB2["20261223-135927"]["workers"]["B2"].pop("lane", None)
OLD = {c: dict(np.load(rf"{ROOT}\output\{c}_lane_signals.npz")) for c in T}
NEW = {c: dict(np.load(SP / f"{c}_{sys.argv[1] if len(sys.argv) > 1 else 'arm'}.npz")) for c in T}


def score(D, cfgs, **kw):
    r, num, den = {}, 0, 0
    for c in T:
        per = lc.count(D[c], cfgs[c], **kw)
        for w in T[c]["windows"]:
            amb = w.get("ambiguous", [])
            ok = lambda t: w["from"] <= t <= w["to"] and not any(a <= t <= b for a, b in amb)
            tr = sum(map(ok, w["reaches"]))
            if tr:
                n = sum(ok(t) for t, _, _ in per[w["seat"]])
                r[c[-3:] + w["seat"]] = (tr, n)
                num, den = num + abs(n - tr), den + tr
    return num / den, r


base, rb = score(OLD, CFG)
print(f"now (old owners, B2 override): {base:.1%}")
res = []
for D, dn in ((OLD, "old"), (NEW, "arm")):
    for cfgs, cn in ((CFG, "B2ovr"), (NOB2, "noB2")):
        for vw, vm, nb, vs in itertools.product((1., 1.5, 2.), (1, 2, 3), (0., .3), (.4, .6)):
            e, r = score(D, cfgs, vote_win=vw, vote_min=vm, nb_s=nb, vote_s=vs)
            res.append((e, dn, cn, vw, vm, nb, vs, r))
res.sort(key=lambda x: x[0])
for e, dn, cn, vw, vm, nb, vs, r in res[:12]:
    print(f"{e:.1%} owners={dn} {cn} vote_win={vw} vote_min={vm} nb_s={nb} vote_s={vs}")
for dn in ("old", "arm"):
    e, _, cn, vw, vm, nb, vs, r = next(x for x in res if x[1] == dn)
    print(f"best {dn}: {e:.1%} ({cn} vote_win={vw} vote_min={vm} nb_s={nb} vote_s={vs})",
          " ".join(f"{k}:{n}/{t}" for k, (t, n) in r.items() if n != t))

