"""Shared by the reach-model experiments: truth, scoring, cached data. Run everything from the project root."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output" / "reachnet"
CLIPS = ["20261223-135927", "20261223-135849"]
TOL = .8


def cfg_of(clip):
    return json.loads((ROOT / "configs" / f"stations_config_{clip}.json").read_text(encoding="utf-8"))


def truth():
    """-> [dict(clip, seat, from, to, reaches, ambiguous)]"""
    v = json.loads((ROOT / "configs" / "lane_truth_full.json").read_text(encoding="utf-8"))
    return [dict(w, clip=c, ambiguous=w.get("ambiguous", [])) for c in CLIPS for w in v[c]["windows"]]


def signals(clip):
    return dict(np.load(ROOT / "output" / f"{clip}_lane_signals.npz"))


def match(times, w, tol=TOL):
    """one-to-one, in time order (optimal for a count of hits) -> hits, n_truth, n_got. Ambiguous stretches are
    left out of both sides, as in test_speed_per_seat."""
    ok = lambda t: w["from"] <= t <= w["to"] and not any(a <= t <= b for a, b in w["ambiguous"])
    tr, got = sorted(filter(ok, w["reaches"])), sorted(filter(ok, times))
    i = j = hit = 0
    while i < len(tr) and j < len(got):
        if abs(tr[i] - got[j]) <= tol + 1e-6:
            hit, i, j = hit + 1, i + 1, j + 1
        elif got[j] < tr[i]:
            j += 1
        else:
            i += 1
    return hit, len(tr), len(got)


def report(per_window, name="", verbose=False):
    """per_window: [(window, times)] -> dict of scores, printed on one line"""
    H = N = G = off = near = seats = 0
    for w, ts in per_window:
        h, n, g = match(ts, w)
        H, N, G, off = H + h, N + n, G + g, off + abs(n - g)
        if n:
            seats += 1
            near += abs(n - g) / n <= .2
        if verbose:
            print(f"   {w['clip'][-6:]} {w['seat']}: truth {n:2d} counted {g:2d} | right {h:2d} missed {n - h:2d} extra {g - h:2d}")
    f1 = 2 * H / max(1, N + G)
    print(f"{name:34s} right {H}/{N} missed {N - H} extra {G - H} | F1 {f1:.3f} | pieces off {off}/{N} = {off / N:.1%}"
          f" | seats within 20%: {near}/{seats}", flush=True)
    return dict(hit=H, n=N, got=G, f1=f1, off=off / N, near=near)
