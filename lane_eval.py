"""Scores lane_counter (and the old counter, for comparison) against configs/lane_truth.json.

    python lane_eval.py 20261223-135927
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def score(times, win, tol):
    lo, hi = win["from"], win["to"]
    amb = win.get("ambiguous", [])
    got = [t for t in times if lo <= t <= hi and not any(a <= t <= b for a, b in amb)]
    used, hit, missed = set(), 0, []
    for r in win["reaches"]:
        best = min((abs(t - r), i) for i, t in enumerate(got) if i not in used) if len(used) < len(got) else None
        if best and best[0] <= tol:
            used.add(best[1]); hit += 1
        else:
            missed.append(r)
    extra = [t for i, t in enumerate(got) if i not in used]
    return hit, missed, extra


def tosses(path, seat):
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    return [t["time_s"] for w in r["workers"] for t in w["tosses"] if t["station"] == seat]


def main(clip, tol=.6, quiet=False, truth_file="lane_truth.json"):
    truth = json.loads((ROOT / "configs" / truth_file).read_text(encoding="utf-8"))[clip]
    files = {"new": ROOT / "output" / f"{clip}_lane_result.json", "old": ROOT / "output" / f"{clip}_result.json"}
    totals = {}
    for name, path in files.items():
        if not path.exists():
            continue
        h = n = e = 0
        for w in truth["windows"]:
            hit, missed, extra = score(tosses(path, w["seat"]), w, tol)
            h += hit; n += len(w["reaches"]); e += len(extra)
            if not quiet:
                print(f"{name} {w['seat']} {w['from']}-{w['to']}: right {hit}/{len(w['reaches'])}"
                      f" missed {missed} extra {extra}")
        totals[name] = (h, n, e)
        print(f"== {name}: right {h}/{n}, extra {e}")
    return totals


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--full", action="store_true", help="score on configs/lane_truth_full.json (every seat, 60 s)")
    p.add_argument("--tol", type=float, help="seconds; default .6, or .8 with --full (labels are on a 0.5 s grid)")
    a = p.parse_args()
    main(a.clip, a.tol or (.8 if a.full else .6), truth_file="lane_truth_full.json" if a.full else "lane_truth.json")
