"""python evalarm.py MODEL [--reuse] -> signals with the arm model for both clips (output/arms_exp/*_arm.npz),
then pieces per seat in the eye-checked minutes vs the current counter"""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
from pathlib import Path
SP = Path(ROOT) / "output" / "arms_exp"
model = sys.argv[1]
T = json.loads(Path(rf"{ROOT}\configs\lane_truth_full.json").read_text(encoding="utf-8"))
CFG = {c: json.loads(Path(rf"{ROOT}\configs\stations_config_{c}.json").read_text(encoding="utf-8")) for c in T}
old = {c: dict(np.load(rf"{ROOT}\output\{c}_lane_signals.npz")) for c in T}
new = {}
for c in T:
    f = SP / f"{c}_arm.npz"
    if "--reuse" in sys.argv and f.exists():
        new[c] = dict(np.load(f))
    else:
        new[c] = lc.compute_signals(rf"{ROOT}\configs\stations_config_{c}.json", model)
        np.savez_compressed(f, **new[c])
    o, n = old[c]["owner"], new[c]["owner"]
    m = (o >= 0) | (n >= 0)
    print(c, "owner known: old", int((o >= 0).sum()), "new", int((n >= 0).sum()), "| differ", int((o != n)[m].sum()),
          "of", int(m.sum()), flush=True)


def per_seat(D):
    r = {}
    for c in T:
        per = lc.count(D[c], CFG[c])
        for w in T[c]["windows"]:
            amb = w.get("ambiguous", [])
            ok = lambda t: w["from"] <= t <= w["to"] and not any(a <= t <= b for a, b in amb)
            tr = sum(map(ok, w["reaches"]))
            if tr:
                r[c[-3:] + w["seat"]] = (tr, sum(ok(t) for t, _, _ in per[w["seat"]]))
    return r


a, b = per_seat(old), per_seat(new)
wa = sum(abs(n - t) for t, n in a.values()) / sum(t for t, _ in a.values())
wb = sum(abs(n - t) for t, n in b.values()) / sum(t for t, _ in b.values())
print(f"pieces off: now {wa:.1%}  with arm model {wb:.1%}")
print(" ".join(f"{k}:{a[k][1]}->{b[k][1]}/{a[k][0]}" for k in a if a[k] != b[k]))
