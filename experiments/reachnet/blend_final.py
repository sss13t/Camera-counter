"""Step 5: the mixes that can really be shipped (v3 and v4 models + the old counter's bumps), by weight.
Threshold and gap for each group are picked on the other groups (compare.scored). Also the full-data setting.

    python experiments/reachnet/blend_final.py seat|clip"""
import sys

import numpy as np

import compare as C
from blend import old_bumps

MIX = {"v3": (1, 0, 0), "v3+v4": (1, 1, 0), "v3 .8 + old .2": (.8, 0, .2), "v3+v4 .8 + old .2": (.4, .4, .2),
       "v3+v4 .75 + old .25": (.375, .375, .25), "v3+v4 .67 + old .33": (.333, .333, .333), "2v3+v4 .75 + old .25": (.5, .25, .25)}

if __name__ == "__main__":
    bump = old_bumps()
    for kind in sys.argv[1:] or ("seat", "clip"):
        a, b = C.load("v3", kind), C.load("v4", kind)
        old = [bump(w, t) for w, (t, _) in zip(C.W, a)]
        print(f"--- unseen {kind}s")
        for name, (p, q, r) in MIX.items():
            P = [(x[0], p * x[1] + q * y[1] + r * o) for x, y, o in zip(a, b, old)]
            C.scored(P, kind, name)
            all_ = {g: C.cost(range(len(C.W)), P, g) for g in C.GRID}
            print("      best settings on everything:", [(round(float(g[0]), 2), g[1], c) for g, c in sorted(all_.items(), key=lambda z: z[1])[:4]])
