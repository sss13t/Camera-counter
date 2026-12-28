"""Scores the current counter (lane_counter.py) on every eye-labelled seat-minute, with and without the B2 override."""
import copy

from common import CLIPS, cfg_of, report, signals, truth
from lane_counter import count

for name, strip in (("current counter", False), ("current, no per-seat overrides", True)):
    per = {}
    for c in CLIPS:
        cfg = copy.deepcopy(cfg_of(c))
        if strip:
            for w in cfg["workers"].values():
                w.pop("lane", None)
        per[c] = count(signals(c), cfg)
    report([(w, [t for t, _, _ in per[w["clip"]][w["seat"]]]) for w in truth()], name, verbose=not strip)
