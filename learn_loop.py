"""Learning loop for one clip (VDO4): rerun the counter on the saved signals, try small changes to the
settings, keep only the changes that make the score better against the hand-checked answers
(vdo4_truth.json), and list the seconds whose count changed but nobody has checked yet.

Each round:
    python learn_loop.py                 # search; writes stations_config_learned.json + output/learn_check.csv
    (look at the seconds in output/learn_check.csv in the video)
    python learn_loop.py --answer T6 46.32 0     # "T6 at 46.32 s: no toss"  -> saved in vdo4_truth.json
    python learn_loop.py --answer B7 46.04 1     # "B7 at 46.04 s: one toss"
    python learn_loop.py                 # search again with the new answers ...
    python learn_loop.py --accept        # happy: copy the learned settings to stations_config.json

A change is kept only if no checked window gets worse, no marked toss is lost, no extra is added, and
(right - extra) goes up. The history of every round is in output/learn_history.jsonl.
"""
import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import eval_counts as E
import main as M

ROOT = Path(__file__).resolve().parent
SIG = ROOT / "output" / "VDO4_full_signals.npz"
TRUTH = ROOT / "configs" / "vdo4_truth.json"
CONFIG = ROOT / "configs" / "stations_config.json"
LEARNED = ROOT / "configs" / "stations_config_learned.json"
HISTORY = ROOT / "output" / "learn_history.jsonl"
CHECK = ROOT / "output" / "learn_check.csv"

GLOBAL_STEPS = {"min_speed": [90, 100, 120, 130], "window": [.3, .35, .45, .5], "motion_hold": [.2, .25, .35, .4],
                "max_dx": [110, 120, 140, 150], "home_tol": [18, 20, 25, 28], "min_travel": [21, 23, 27, 30],
                "min_depth": [22, 28], "cooldown": [1.3, 1.5], "min_area": [60, 70, 90, 100]}
WORKER_STEPS = {"cooldown": [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.7, 1.9], "min_depth": [15, 20, 30, 35],
                "min_reach": [18, 21, 29, 32], "rearm": [10, 15, 20], "return_s": [1.0, 1.5, 2.0]}

_z = None


def _load():
    global _z
    if _z is None:
        z = np.load(SIG)
        _z = {k: z[k] for k in ("size", "fps", "wrists", "motion")}
    return _z


def run(cfg):
    """cfg = {"global": {param: value}, "workers": {id: {param: value}}} on top of stations_config.json"""
    z = _load()
    st, ch = M.load_config(CONFIG, *z["size"])
    for s in st:
        for k, v in cfg["workers"].get(s.id, {}).items():
            setattr(s, k, v)
    c = M.TossCounter(st, ch, float(z["fps"]), SimpleNamespace(**{**E.DEFAULTS, **cfg["global"]}))
    E.add_cached_gate(c, SIG, st, float(z["fps"]))
    for i in range(len(z["wrists"])):
        c.update(i, z["wrists"][i], z["motion"][i])
    c.flush()
    return sorted((st[e[1]].id, round(float(e[0]), 2)) for e in c.events)


def checked(truth, s, t):
    return any(w["station"] == s and w["from_s"] <= t < w["to_s"] for w in truth["tosses"] + truth["windows"])


def better(r, base):
    if r["windows_ok"] < base["windows_ok"] or r["ok"] < base["ok"] or r["extra"] > base["extra"]:
        return False
    return (r["windows_ok"], r["ok"] - r["extra"]) > (base["windows_ok"], base["ok"] - base["extra"])


def candidates(cfg, truth):
    # workers that the answers cover, plus their chute neighbours (they share chutes)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    seen = {w["station"] for w in truth["tosses"] + truth["windows"]}
    near = set(seen)
    for c in raw["chutes"]:
        ids = c["top_workers"] + c["bot_workers"]
        if seen & set(ids):
            near |= set(ids)
    out = []
    for k, vals in GLOBAL_STEPS.items():
        for v in vals:
            if cfg["global"].get(k, E.DEFAULTS[k]) != v:
                out.append((f"all {k}={v}", {**cfg, "global": {**cfg["global"], k: v}}))
    for wid in sorted(near & set(raw["workers"])):
        cur = {**raw["workers"][wid], **cfg["workers"].get(wid, {})}
        for k, vals in WORKER_STEPS.items():
            for v in vals:
                if cur.get(k) != v:
                    w = {**cfg["workers"], wid: {**cfg["workers"].get(wid, {}), k: v}}
                    out.append((f"{wid} {k}={v}", {**cfg, "workers": w}))
    return out


def learn(rounds, jobs):
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    cfg = {"global": {}, "workers": {}}
    start = run(cfg)
    base = E.score(start, truth)
    print(f"start: {base['ok']} right, {base['extra']} extra, {base['missed']} missed, "
          f"windows {base['windows_ok']}/{base['windows']}, total {base['total']}")
    kept = []
    with ProcessPoolExecutor(jobs) as pool:
        for n in range(1, rounds + 1):
            cand = candidates(cfg, truth)
            t0 = time.time()
            events = list(pool.map(run, [c for _, c in cand]))
            best = None
            for (name, c), ev in zip(cand, events):
                r = E.score(ev, truth)
                if not better(r, base):
                    continue
                moved = len(set(ev) ^ set(start))       # fewer side effects = safer
                key = (r["windows_ok"], r["ok"] - r["extra"], -moved)
                if best is None or key > best[0]:
                    best = (key, name, c, r, ev)
            print(f"round {n}: tried {len(cand)} changes in {time.time() - t0:.0f}s", end=" -> ")
            if best is None:
                print("nothing better, stop")
                break
            _, name, cfg, base, _ = best
            kept.append(name)
            print(f"keep '{name}': {base['ok']} right, {base['extra']} extra, {base['missed']} missed, "
                  f"windows {base['windows_ok']}/{base['windows']}, total {base['total']}")
    final = run(cfg)
    return truth, cfg, start, final, base, kept


def save(truth, cfg, start, final, score, kept):
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    for wid, d in cfg["workers"].items():
        raw["workers"][wid].update(d)
    if cfg["global"]:
        raw["learned_global"] = cfg["global"]   # pass these as command-line options to main.py
    LEARNED.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    a, b = set(start), set(final)
    rows = [(s, t, "new count") for s, t in sorted(b - a)] + [(s, t, "count removed") for s, t in sorted(a - b)]
    rows = [r for r in rows if not checked(truth, r[0], r[1])]
    with CHECK.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["worker", "time_s", "change", "answer with"])
        for s, t, what in sorted(rows, key=lambda r: (r[0], r[1])):
            w.writerow([s, t, what, f"python learn_loop.py --answer {s} {t} <0 or 1>"])
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kept": kept, "config": cfg,
                            "score": {k: score[k] for k in ("ok", "extra", "missed", "windows_ok", "windows", "total")},
                            "unchecked_changes": len(rows)}) + "\n")
    print(f"\nkept {len(kept)} change(s): {kept or '-'}")
    print(f"learned settings -> {LEARNED.name}" + (f"  (global: {cfg['global']})" if cfg["global"] else ""))
    print(f"{len(rows)} unchecked second(s) changed -> {CHECK}")
    for s, t, what in rows[:20]:
        print(f"   {s} {t:7.2f}s  {what}")


def answer(station, t, n, note):
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    truth["windows"].append({"station": station, "from_s": round(t - .6, 2), "to_s": round(t + .6, 2),
                             "count": n, "note": note or f"user (learn_loop): {n} toss at {t}s"})
    TRUTH.write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {station} {t}s = {n} toss(es); {len(truth['windows'])} checked windows now")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--answer", nargs=3, metavar=("WORKER", "SECOND", "TOSSES"))
    p.add_argument("--note", default="")
    p.add_argument("--accept", action="store_true", help="copy stations_config_learned.json over stations_config.json")
    a = p.parse_args()
    if a.answer:
        answer(a.answer[0], float(a.answer[1]), int(a.answer[2]), a.note)
    elif a.accept:
        shutil.copy(CONFIG, CONFIG.parent / "backup" / (CONFIG.name + ".bak"))
        shutil.copy(LEARNED, CONFIG)
        print(f"{CONFIG.name} replaced (old copy: configs/backup/{CONFIG.name}.bak); run: python -m pytest test_counts.py")
    else:
        save(*learn(a.rounds, a.jobs))


if __name__ == "__main__":
    main()
