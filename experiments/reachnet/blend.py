"""Step 4: mixes the models and the old counter. The mix, threshold and gap for each group of seats (or clip) are chosen
only on the OTHER groups, so the score is honest: a mix that wins by luck does not get credit.

    python experiments/reachnet/blend.py"""
import itertools
import sys

import numpy as np

import compare as C
from common import CLIPS, cfg_of, match, report, signals
from lane_counter import count
from net import peaks

TAGS = ["base", "v3", "v4", "sig_tcn", "mbv3_mstcn", "mbv3_gru", "s3d_gru", "dino_gru"]
GRID = list(itertools.product(np.arange(.3, .66, .05), (1.5, 2.)))


def old_bumps():
    """the old counter's counts as a curve like the models' (a bump per count)"""
    per = {c: count(signals(c), cfg_of(c)) for c in CLIPS}
    return lambda w, t: np.max([np.exp(-.5 * ((t - x) / .4) ** 2) for x, _, _ in per[w["clip"]][w["seat"]]] + [0 * t], 0)


def cost(p, t, w, g):
    h, n, k = match(peaks(p, t, *g), w)
    return (n - h) + (k - h) + abs(n - k)


def main():
    bump = old_bumps()
    for kind in sys.argv[1:] or ("seat", "clip"):         # "seat" and "clip" can run side by side
        P ={t: C.load(t, kind) for t in TAGS}
        T = [x[0] for x in P["v3"]]
        P["old"] = [(t, bump(w, t)) for w, t in zip(C.W, T)]
        names = TAGS + ["old"]
        mixes = [m for r in (1, 2, 3) for m in itertools.combinations(names, r) if m != ("old",)]
        mixes += [("v3", "v3", m) for m in names if m != "v3"] + [("v3", "v3", "v3", "old"), ("base", "v3", "s3d_gru", "old")]
        group = C.FO if kind == "seat" else [w["clip"] for w in C.W]
        n = len(C.W)
        tab = np.array([[[cost(np.mean([P[m][i][1] for m in mix], 0), T[i], C.W[i], g) for i in range(n)] for g in GRID]
                        for mix in mixes])                                  # mix, setting, window
        flat = tab.reshape(-1, n)
        res, pick = [None] * n, {}
        for k in sorted(set(group), key=str):
            oth = np.array([group[i] != k for i in range(n)])
            b = int(np.argmin(flat[:, oth].sum(1)))
            mix, g = mixes[b // len(GRID)], GRID[b % len(GRID)]
            pick[k] = "+".join(mix)
            for i in range(n):
                if group[i] == k:
                    res[i] = (C.W[i], peaks(np.mean([P[m][i][1] for m in mix], 0), T[i], *g))
        print(f"--- unseen {kind}s")
        C.scored(P["v3"], kind, "v3 alone")
        report(res, "best mix (chosen elsewhere)")
        print("   chosen:", pick)
        print("   lowest cost with hindsight:", [("+".join(mixes[b]), int(tab[b].sum(1).min())) for b in np.argsort(tab.sum(2).min(1))[:8]],
              "| v3 alone", int(tab[mixes.index(("v3",))].sum(1).min()))
        for mix in (("base", "v3", "v4"), ("base", "v3", "v4", "old"), tuple(names), ("base", "v3"), ("v3", "old"), ("base", "v3", "old"), ("base", "v3", "s3d_gru"), ("base", "v3", "sig_tcn")):
            C.scored([(T[i], np.mean([P[m][i][1] for m in mix], 0)) for i in range(n)], kind, "+".join(mix))


if __name__ == "__main__":
    main()
