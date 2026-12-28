"""Guards lane_counter.py against configs/lane_truth.json (reaches checked by eye on the yellow-cap clips).
Uses the cached signals in output/<clip>_lane_signals.npz (run lane_counter.py <clip> once to make them)."""
import json
from pathlib import Path

import numpy as np
import pytest

import lane_counter as lc
import lane_eval as le

ROOT = Path(__file__).resolve().parent
LIMITS = {"20261223-135927": (23, 2), "20261223-135849": (2, 1)}   # at least this many right, at most this many extra
# (exact reach times; the goal is speed per worker, guarded by test_speed_per_seat below)


@pytest.mark.parametrize("clip", sorted(LIMITS))
def test_lane_counter_matches_truth(clip):
    cache = ROOT / "output" / f"{clip}_lane_signals.npz"
    if not cache.exists():
        pytest.skip(f"no cached signals: python lane_counter.py {clip}")
    data = dict(np.load(cache))
    cfg = json.loads((ROOT / "configs" / f"stations_config_{clip}.json").read_text(encoding="utf-8"))
    per = lc.count(data, cfg)
    truth = json.loads((ROOT / "configs" / "lane_truth.json").read_text(encoding="utf-8"))[clip]
    right = extra = 0
    for w in truth["windows"]:
        hit, _, ex = le.score([a for a, _, _ in per[w["seat"]]], w, .6)
        right += hit
        extra += len(ex)
    need, max_extra = LIMITS[clip]
    assert right >= need and extra <= max_extra, f"right {right} (need {need}), extra {extra} (max {max_extra})"


def _run(bursts, owner_of):
    """Two seats side by side, 15 fps. bursts: {seat: start s} (0.6 s in the lane); owner_of: {seat: whose arm}."""
    fps = 15.
    det = lc.ReachDetector(2, fps, [dict(lc.DEFAULTS)] * 2)
    got = []
    for i in range(int(14 * fps)):
        t = i / fps
        sig = [.5 if s in bursts and bursts[s] <= t < bursts[s] + .6 else 0. for s in (0, 1)]
        own = [owner_of.get(s, s) if sig[s] else -1 for s in (0, 1)]
        got += [(k, round(t0, 1)) for k, t0 in det.update(t, sig, [True, True], own)]
    return sorted(got)


def test_one_arm_at_the_seat_boundary_counts_once_for_its_owner():
    assert _run({0: 10., 1: 10.1}, {0: 1}) == [(1, 10.0)]        # both stretches saw seat 1's arm
    assert _run({0: 10.}, {0: 1}) == [(1, 10.0)]                  # only seat 0's stretch saw it
    assert _run({0: 10., 1: 10.1}, {}) == [(0, 10.0), (1, 10.1)]  # two arms: two pieces


def test_speed_per_seat():
    """Pieces per seat over the eye-labelled minute (configs/lane_truth_full.json, every seat), ambiguous stretches
    left out of both: the speed per worker must be within 20% of the truth on most seats."""
    truth = json.loads((ROOT / "configs" / "lane_truth_full.json").read_text(encoding="utf-8"))
    errs, miss, total = [], 0, 0                  # miss/total: pieces off over all seats (a 4 s window with one
    for clip, v in truth.items():                 # reach does not weigh like a full minute)
        cache = ROOT / "output" / f"{clip}_lane_signals.npz"
        if not cache.exists():
            pytest.skip(f"no cached signals: python lane_counter.py {clip}")
        cfg = json.loads((ROOT / "configs" / f"stations_config_{clip}.json").read_text(encoding="utf-8"))
        per = lc.count(dict(np.load(cache)), cfg)
        for w in v["windows"]:
            amb = w.get("ambiguous", [])
            ok = lambda t: w["from"] <= t <= w["to"] and not any(a <= t <= b for a, b in amb)
            n_true = sum(map(ok, w["reaches"]))
            if n_true:
                off = abs(sum(ok(t) for t, _, _ in per[w["seat"]]) - n_true)
                errs.append(off / n_true)
                miss, total = miss + off, total + n_true
            else:
                assert not any(ok(t) for t, _, _ in per[w["seat"]]), f"{clip} {w['seat']}: empty seat counted"
    errs = np.array(errs)
    assert (errs <= .2).sum() >= 19 and errs.mean() <= .16, f"within 20%: {(errs <= .2).sum()}/{len(errs)}, mean {errs.mean():.0%}"
    assert miss / total <= .08, f"pieces off: {miss}/{total}"
