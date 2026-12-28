"""current reach signal + owners from ByteTrack arm tracks ("home": the seat in front of which the hand rests)."""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json, copy, itertools
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
from main import load_config
SP = rf"{ROOT}\output\arms_exp"
T = json.load(open(rf"{ROOT}\configs\lane_truth_full.json", encoding="utf-8"))
CFG = {c: json.load(open(rf"{ROOT}\configs\stations_config_{c}.json", encoding="utf-8")) for c in T}
NOB2 = copy.deepcopy(CFG)
NOB2["20261223-135927"]["workers"]["B2"].pop("lane", None)
OLD = {c: dict(np.load(rf"{ROOT}\output\{c}_lane_signals.npz")) for c in T}


def home_owners(c):
    cfgp = rf"{ROOT}\configs\stations_config_{c}.json"
    st, _ = load_config(cfgp, 1126, 632)
    _, zs = lc.zones(CFG[c], st, 1126, 632)
    ids_all = [s.id for s in st]
    own = np.full(OLD[c]["owner"].shape, -1, np.int16)
    best = np.zeros(own.shape, np.int32)
    for row in ("top", "bot"):
        d = dict(np.load(rf"{SP}\{c}_{row}_tracks.npz"))
        R, H, ids = d["recs"], d["heads"], [str(s) for s in d["ids"]]
        for tid in np.unique(R[:, 1]):
            r = R[R[:, 1] == tid]
            out_ = r[r[:, 2] == 0]
            if not len(out_):
                continue
            hx = np.nanmedian(H[out_[:, 0].astype(int), :, 0], axis=0)
            if np.all(np.isnan(hx)):
                continue
            q = ids_all.index(ids[int(np.nanargmin(np.abs(hx - np.median(out_[:, 7]))))])
            for rec in r[r[:, 2] > 0]:
                f, n, lx = int(rec[0]), int(rec[2]), rec[6]
                for j, z in enumerate(zs):
                    if z[0] == row and z[3] <= lx < z[4] and n > best[f, j]:
                        own[f, j], best[f, j] = q, n
    return own


TRK = {c: home_owners(c) for c in T}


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


VAR = {"old": OLD}
VAR["tracks only"] = {c: {**OLD[c], "owner": TRK[c]} for c in T}
VAR["tracks, else old"] = {c: {**OLD[c], "owner": np.where(TRK[c] >= 0, TRK[c], OLD[c]["owner"])} for c in T}
res = []
for vn, D in VAR.items():
    for cfgs, cn in ((CFG, "B2ovr"), (NOB2, "noB2")):
        for vw, vm, nb in itertools.product((1., 1.5, 2.), (1, 2, 3), (0., .3)):
            e, r = score(D, cfgs, vote_win=vw, vote_min=vm, nb_s=nb)
            res.append((e, vn, cn, vw, vm, nb, r))
res.sort(key=lambda x: x[0])
e0, r0 = score(OLD, CFG)
print(f"current: {e0:.1%}")
for vn in VAR:
    e, _, cn, vw, vm, nb, r = next(x for x in res if x[1] == vn)
    print(f"best {vn}: {e:.1%} ({cn} vote_win={vw} vote_min={vm} nb_s={nb})",
          " ".join(f"{k}:{n}/{t}" for k, (t, n) in r.items() if n != t))
    e, _, cn, vw, vm, nb, r = next(x for x in res if x[1] == vn and x[2] == "noB2")
    print(f"   without the B2 override: {e:.1%} (vote_win={vw} vote_min={vm} nb_s={nb})")
