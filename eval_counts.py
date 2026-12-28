"""Score the toss counter against the hand-checked answers for VDO4 (vdo4_truth.json).

    python eval_counts.py                       # current stations_config.json + main.py defaults
    python eval_counts.py --generic             # same, but without any per-worker overrides
    python eval_counts.py --config other.json

Two kinds of answers:
  tosses  - every real toss in a window was marked by eye; a count within 0.64 s of one is right,
            others in the window are extra, unmatched tosses are missed
  windows - spots checked with the user: how many real tosses the window holds
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import main as M

ROOT = Path(__file__).resolve().parent
OVERRIDES = ("cooldown", "min_reach", "min_depth", "rearm", "weak_to", "return_s", "fresh_reach", "max_area", "yield_to",
             "hand_gate")
DEFAULTS = dict(min_area=80, min_speed=110, window=.4, motion_hold=.3, max_dx=130, home_tol=22, min_travel=25,
                min_depth=25, max_area=8000, cooldown=1.4, share_margin=None)   # keep in step with main.py


def add_cached_gate(counter, signals, stations, fps, generic=False):
    """workers with "hand_gate" in the config use the saved hand scores (make_gate_scores.py), as main.py does"""
    gate = Path(str(signals).replace("_signals.npz", "_gate.npz"))
    if not generic and any(s.hand_gate for s in stations):
        if not gate.exists():
            raise SystemExit(f"{gate.name} missing: run python make_gate_scores.py")
        from hands import CachedGate
        counter.gate = CachedGate(gate, stations, fps)


def count(signals, config, generic=False, **params):
    """-> [(station id, time s)] counted from saved signals"""
    z = np.load(signals)
    st, ch = M.load_config(config, *z["size"])
    if generic:
        for s in st:
            for k in OVERRIDES:
                setattr(s, k, None)
    c = M.TossCounter(st, ch, float(z["fps"]), SimpleNamespace(**{**DEFAULTS, **params}))
    add_cached_gate(c, signals, st, float(z["fps"]), generic)
    for i in range(len(z["wrists"])):
        c.update(i, z["wrists"][i], z["motion"][i])
    c.flush()
    return sorted((st[e[1]].id, float(e[0])) for e in c.events)


def score(events, truth, tol=.64):
    ok = extra = missed = 0
    amb = truth.get("ambiguous_s", {})
    for w in truth["tosses"]:
        got = [t for s, t in events if s == w["station"] and w["from_s"] <= t < w["to_s"]]
        for x in w["tosses_s"]:
            near = [t for t in got if abs(t - x) <= tol]
            if near:
                got.remove(min(near, key=lambda t: abs(t - x)))
                ok += 1
            else:
                missed += 1
        extra += sum(not any(abs(t - q) <= .6 for q in amb.get(w["station"], [])) for t in got)
    wrong = []
    for w in truth["windows"]:
        n = sum(1 for s, t in events if s == w["station"] and w["from_s"] <= t < w["to_s"])
        if n != w["count"]:
            wrong.append((w["station"], w["from_s"], w["to_s"], n, w["count"], w["note"]))
    return {"ok": ok, "extra": extra, "missed": missed, "windows_ok": len(truth["windows"]) - len(wrong),
            "windows": len(truth["windows"]), "wrong_windows": wrong, "total": len(events)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=ROOT / "configs" / "stations_config.json")
    p.add_argument("--signals", default=ROOT / "output" / "VDO4_full_signals.npz")
    p.add_argument("--truth", default=ROOT / "configs" / "vdo4_truth.json")
    p.add_argument("--generic", action="store_true", help="ignore per-worker overrides")
    a = p.parse_args()
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    r = score(count(a.signals, a.config, a.generic), truth)
    print(f"marked tosses: {r['ok']} right, {r['extra']} extra, {r['missed']} missed | "
          f"checked windows: {r['windows_ok']}/{r['windows']} right | total {r['total']}")
    for s, f, t, n, want, note in r["wrong_windows"]:
        print(f"  {s} {f}-{t}s: counted {n}, should be {want}  ({note})")


if __name__ == "__main__":
    main()
