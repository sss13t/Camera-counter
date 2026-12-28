"""Step 3: scores the predictions of train.py on seats / clips they were not trained on.

    python experiments/reachnet/compare.py base [more tags]      # several tags or seeds: also their average
The threshold and the shortest gap for a fold are picked on the OTHER folds only, never on the seats being scored."""
import itertools
import sys

import numpy as np

from common import OUT, match, report, signals, truth
from net import peaks
from train import folds

W, FO = truth(), folds()
KEY = [f"{w['clip']}|{w['seat']}" for w in W]
GRID = list(itertools.product(np.arange(.15, .71, .05), (1.5, 2., 2.5)))


def load(tag, kind):
    """-> [(t, p)] per window, averaged over seeds"""
    names = [str(k) for k in range(6)] if kind == "seat" else ["135849", "135927"]
    acc = {}
    for n in names:
        for f in sorted(OUT.glob(f"pred_{tag}_{n}_s*.npz")):
            z = np.load(f)
            for k in z.files:
                if not k.startswith("t|"):
                    acc.setdefault(k, []).append(z[k])
                    acc["t|" + k] = z["t|" + k]
    return [(acc["t|" + k], np.mean(acc[k], 0) * seated(k, acc["t|" + k])) for k in KEY]


_CAP = {}


def seated(key, t):
    """1 where the cap was seen at the seat for at least half of the last second (the current counter's rule:
    nobody there = a passer-by's arm), else 0"""
    clip, seat = key.split("|")
    if clip not in _CAP:
        s = signals(clip)
        _CAP[clip] = (float(s["fps"]), list(s["ids"]), s["present"].astype(float))
    fps, ids, pr = _CAP[clip]
    c, n = np.r_[0, np.cumsum(pr[:, ids.index(seat)])], int(round(fps))
    i = np.clip(np.round(t * fps).astype(int) + 1, 1, len(c) - 1)
    return ((c[i] - c[np.maximum(0, i - n)]) / np.minimum(i, n) >= .5).astype(float)


def cost(ix, P, g):
    """misses + extras + pieces off, over the windows ix"""
    c = 0
    for i in ix:
        h, n, k = match(peaks(P[i][1], P[i][0], *g), W[i])
        c += (n - h) + (k - h) + abs(n - k)
    return c


def scored(P, kind, name, verbose=False):
    group = FO if kind == "seat" else [w["clip"] for w in W]
    tab = {(k, g): cost([i for i in range(len(W)) if group[i] == k], P, g) for k in set(group) for g in GRID}
    res = [None] * len(W)
    for k in set(group):
        g = min(GRID, key=lambda g: sum(tab[o, g] for o in set(group) if o != k))
        for i in range(len(W)):
            if group[i] == k:
                res[i] = (W[i], peaks(P[i][1], P[i][0], *g))
    return report(res, name, verbose)


if __name__ == "__main__":
    tags = [a for a in sys.argv[1:] if not a.startswith("-")] or ["base"]
    for kind in ("seat", "clip"):
        print(f"--- unseen {kind}s")
        Ps = []
        for t in tags:
            try:
                Ps.append(load(t, kind))
            except KeyError:
                print(t, "not complete")
                continue
            scored(Ps[-1], kind, t, "-v" in sys.argv)
        if len(Ps) > 1:
            scored([(x[0][0], np.mean([q[1] for q in x], 0)) for x in zip(*Ps)], kind, "average of " + "+".join(tags), "-v" in sys.argv)
