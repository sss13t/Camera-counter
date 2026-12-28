"""Learning loop for the pink clips (tray_counter.py). Default clip 20261221-162124 (stations_config_pink_0127.json);
others with --clip 20261221-151319 / 20261221-162904blur (the blur clip uses the step detector: min_step, min_hand).

The video is read once; then many settings are tried on the kept tray pictures and scored against the
hand-checked answers in pink_truth.json. Only settings the config can hold are tried (per worker:
min_motion, min_change, hand_assist; per clip: combo), so the result is a normal config file.

    python pink_learn.py                         # search; -> stations_config_pink_0127_learned.json
                                                 #          + output/pink_learn_check.csv (seconds to look at)
    python pink_learn.py --answer T5 157.4 0     # "T5 at 157.4 s: no drop"   -> pink_truth.json "not"
    python pink_learn.py --answer T3 230.1 1     # "T3 at 230.1 s: one drop"  -> pink_truth.json "must"
    python pink_learn.py --accept                # copy the learned config over the clip's config (backup .bak)
    python tray_counter.py --config stations_config_pink_0127.json --no-video && python eval_pink.py

A change is kept only if no must-count drop is lost, no must-not drop is added, and (found - wrong) goes up.
Ties go to the change that moves the fewest unchecked drops. History: output/pink_learn_history.jsonl.
"""
import argparse
import copy
import csv
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import tray_counter as T

ROOT = Path(__file__).resolve().parent
CLIP = "20261221-162124"
CONFIG = ROOT / "configs" / "stations_config_pink_0127.json"
LEARNED = ROOT / "configs" / "stations_config_pink_0127_learned.json"
TRUTH = ROOT / "configs" / "pink_truth.json"
CHECK = ROOT / "output" / "pink_learn_check.csv"
HISTORY = ROOT / "output" / "pink_learn_history.jsonl"
TOL = .8                                          # same as eval_pink.py
SCALE = [.6, .7, .8, .9, 1.1, 1.25, 1.4, 1.6]
COMBOS = [None, [.7, 2.0], [.75, 2.0], [.8, 1.6], [.8, 1.8], [.8, 2.2], [.8, 2.5], [.85, 2.0], [.9, 2.0]]
ARGS = dict(min_motion=.045, min_change=.015, max_glove=.15, min_gap=2.0, hand_factor=.5, max_cycle=40.0)  # tray_counter defaults


class Clip:
    """The video read once; drops() can then be rerun with any settings."""

    def __init__(self, cfg):
        self.cfg = cfg
        _, trays = T.load(CONFIG)
        self.fps, self.n, crops, self.depth, _ = T.read_table(ROOT / cfg["video_source"], trays, None, T.HandDepth(cfg))
        self.index = {s: i for i, s in enumerate(cfg["workers"])}
        self.k = cfg["resolution"][1] / 682
        self.reach = {}
        self.step = cfg.get("detector") == "step"
        if self.step:                            # murky clips: the step curves do not depend on any setting we try
            self.curves = T.step_curves(crops, self.fps, self.n)
            return
        contrast = cfg.get("contrast", 22)
        self.level = {s: cfg["workers"][s].get("contrast", contrast) for s in crops}
        self.motion = {s: T.tray_motion(c, self.fps, self.level[s]) for s, c in crops.items()}
        self.pulse = T.picture_pulses(self.motion, self.n)

    def worker(self, cfg, s):
        """-> drop times of worker s under config cfg"""
        w = cfg["workers"][s]
        a = SimpleNamespace(**ARGS, combo=cfg.get("combo"), shift_check=cfg.get("shift_check"))
        if self.step:
            found = T.step_drops(self.curves[s], self.depth[:, self.index[s]], self.fps, a,
                                 w.get("min_step", cfg.get("min_step", 2.)), w.get("min_hand", cfg.get("min_hand", 1.)),
                                 w.get("max_step", cfg.get("max_step")), w.get("max_hand", cfg.get("max_hand")))
            return [round(t, 2) for t, _, _ in found]
        if w.get("hand_assist", cfg.get("hand_assist")):
            if s not in self.reach:
                self.reach[s] = T.hand_out(self.depth[:, self.index[s]], self.fps, self.k)
            reach = self.reach[s]
        else:
            reach = None
        found = T.drops(self.motion[s], self.pulse, self.fps, a, w.get("min_motion", cfg.get("min_motion", a.min_motion)),
                        self.level[s], w.get("min_change", cfg.get("min_change")), reach, w.get("placed"))
        return [round(t, 2) for t, _, _ in found]

    def all(self, cfg):
        return {s: self.worker(cfg, s) for s in cfg["workers"]}


def near(ts, x):
    return any(abs(t - x) <= TOL for t in ts)


def score(ev, truth, only=None):
    found = sum(near(ev.get(s, []), x) for s, v in truth["must"].items() if only in (None, s) for x in v)
    wrong = sum(near(ev.get(s, []), x) for s, v in truth["not"].items() if only in (None, s) for x in v)
    return found, wrong


def better(r, base):
    return r[0] >= base[0] and r[1] <= base[1] and r[0] - r[1] > base[0] - base[1]


def unchecked(truth, s, t):
    marks = truth["must"].get(s, []) + truth["not"].get(s, [])
    return not near(marks, t)


def moved(a, b, truth):
    return sum(unchecked(truth, s, t) for s in a for t in set(a[s]) ^ set(b.get(s, [])))


def clip_changes(cfg, step):
    """whole-clip changes: combo for the normal detector; min_step / min_hand for the step detector"""
    if step:
        ms, mh = cfg.get("min_step", 2.), cfg.get("min_hand", 1.)
        for f in SCALE:
            yield f"clip min_step={ms * f:.4g}", {"min_step": round(ms * f, 4)}
            yield f"clip min_hand={mh * f:.4g}", {"min_hand": round(mh * f, 4)}
        return
    for combo in COMBOS:
        if combo != cfg.get("combo"):
            yield f"clip combo={combo}", {"combo": combo}


def worker_changes(cfg, s, step=False):
    w = cfg["workers"][s]
    if step:
        ms = w.get("min_step", cfg.get("min_step", 2.))
        mh = w.get("min_hand", cfg.get("min_hand", 1.))
        for f in SCALE:
            yield f"{s} min_step={ms * f:.4g}", {"min_step": round(ms * f, 4)}
            yield f"{s} min_hand={mh * f:.4g}", {"min_hand": round(mh * f, 4)}
        for cap in (30, 25, 20, 15, 12, 10):     # a step far bigger than one shrimp: glare, the tray moved
                                                 # (largest first: on a tie the loosest cap wins)
            if w.get("max_step") != cap:
                yield f"{s} max_step={cap}", {"max_step": cap}
        for cap in (6, 5, 4.5, 4):               # a reach far beyond the worker's own: a neighbour's arm (largest first)
            if w.get("max_hand") != cap:
                yield f"{s} max_hand={cap}", {"max_hand": cap}
        return
    mm = w.get("min_motion", cfg.get("min_motion", ARGS["min_motion"]))
    mc = w.get("min_change", cfg.get("min_change", ARGS["min_change"]))
    for f in SCALE:
        yield f"{s} min_motion={mm * f:.4g}", {"min_motion": round(mm * f, 5)}
        yield f"{s} min_change={mc * f:.4g}", {"min_change": round(mc * f, 5)}
    ha = bool(w.get("hand_assist", cfg.get("hand_assist")))
    yield f"{s} hand_assist={not ha}", {"hand_assist": not ha}


def learn(clip, truth, rounds):
    cfg = copy.deepcopy(clip.cfg)
    start = clip.all(cfg)
    ev = dict(start)
    base = score(ev, truth)
    must = sum(map(len, truth["must"].values()))
    nots = sum(map(len, truth["not"].values()))
    print(f"start: must-count {base[0]}/{must}, wrongly counted {base[1]}/{nots}, total {sum(map(len, ev.values()))}")
    kept = []
    for n in range(1, rounds + 1):
        t0, best, tried = time.time(), None, 0
        for name, d in clip_changes(cfg, clip.step):   # whole clip
            c = {**cfg, **d}
            e = clip.all(c)
            tried += 1
            r = score(e, truth)
            if better(r, base):
                key = (r[0] - r[1], -moved(e, ev, truth))
                if best is None or key > best[0]:
                    best = (key, name, c, e, r)
        for s in sorted(set(truth["must"]) | set(truth["not"])):   # one worker at a time (workers are independent)
            if s not in cfg["workers"]:
                continue
            for name, d in worker_changes(cfg, s, clip.step):
                c = copy.deepcopy(cfg)
                c["workers"][s].update(d)
                e = {**ev, s: clip.worker(c, s)}
                tried += 1
                r = score(e, truth)
                if better(r, base):
                    key = (r[0] - r[1], -moved(e, ev, truth))
                    if best is None or key > best[0]:
                        best = (key, name, c, e, r)
        print(f"round {n}: tried {tried} changes in {time.time() - t0:.0f}s", end=" -> ")
        if best is None:
            print("nothing better, stop")
            break
        _, name, cfg, ev, base = best
        kept.append(name)
        print(f"keep '{name}': must-count {base[0]}/{must}, wrongly counted {base[1]}/{nots}, "
              f"total {sum(map(len, ev.values()))}")
    return cfg, start, ev, base, kept


def save(truth, cfg, start, ev, sc, kept):
    LEARNED.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = [(s, t, "new drop") for s in ev for t in sorted(set(ev[s]) - set(start[s])) if unchecked(truth, s, t)]
    rows += [(s, t, "drop removed") for s in ev for t in sorted(set(start[s]) - set(ev[s])) if unchecked(truth, s, t)]
    rows.sort()
    with CHECK.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["worker", "time_s", "change", "answer with"])
        for s, t, what in rows:
            w.writerow([s, t, what, f"python pink_learn.py --answer {s} {t} <0 or 1>"])
    still = [(s, x) for s, v in truth["must"].items() for x in v if not near(ev.get(s, []), x)]
    bad = [(s, x) for s, v in truth["not"].items() for x in v if near(ev.get(s, []), x)]
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kept": kept, "must_found": sc[0],
                            "wrongly_counted": sc[1], "total": sum(map(len, ev.values())), "unchecked_changes": len(rows),
                            "still_missed": still, "still_wrong": bad}) + "\n")
    print(f"\nkept {len(kept)} change(s): {kept or '-'}")
    print(f"total {sum(map(len, start.values()))} -> {sum(map(len, ev.values()))}; learned config -> {LEARNED.name}")
    for s, x in still:
        print(f"   still missed  {s} {x}s")
    for s, x in bad:
        print(f"   still counted {s} {x}s (should not)")
    print(f"{len(rows)} unchecked drop(s) changed -> {CHECK}")
    for s, t, what in rows[:25]:
        print(f"   {s} {t:7.2f}s  {what}")


def answer(s, t, n):
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    c = truth.setdefault(CLIP, {"note": f"started by pink_learn.py --answer on {time.strftime('%Y-%m-%d')}; "
                                        "times in seconds; a drop counts as found within 0.8 s", "must": {}, "not": {}})
    c["must" if n else "not"].setdefault(s, []).append(t)
    TRUTH.write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {s} {t}s = {'a drop' if n else 'no drop'} (pink_truth.json, {CLIP})")


CONFIGS = {"20261221-162124": "stations_config_pink_0127.json", "20261221-151319": "stations_config_pink.json",
           "20261221-162904blur": "stations_config_pink_blur.json"}


def set_clip(clip, config=None):
    """point the module at another clip: its config, learned config, check list and history"""
    global CLIP, CONFIG, LEARNED, CHECK, HISTORY
    CLIP = clip
    CONFIG = Path(config) if config else ROOT / "configs" / CONFIGS[clip]
    LEARNED = CONFIG.with_name(CONFIG.stem + "_learned.json")
    tag = "" if clip == "20261221-162124" else "_" + clip
    CHECK = ROOT / "output" / f"pink_learn_check{tag}.csv"
    HISTORY = ROOT / "output" / f"pink_learn_history{tag}.jsonl"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--clip", default=CLIP, help="clip name in pink_truth.json, e.g. 20261221-151319")
    p.add_argument("--config", type=Path, help="its config (default: 162124 -> stations_config_pink_0127.json, "
                                                "151319 -> stations_config_pink.json, 162904blur -> stations_config_pink_blur.json)")
    p.add_argument("--answer", nargs=3, metavar=("WORKER", "SECOND", "DROPS"))
    p.add_argument("--accept", action="store_true")
    a = p.parse_args()
    set_clip(a.clip, a.config)
    if a.answer:
        return answer(a.answer[0], float(a.answer[1]), int(a.answer[2]))
    if a.accept:
        shutil.copy(CONFIG, CONFIG.parent / "backup" / (CONFIG.name + ".bak"))
        shutil.copy(LEARNED, CONFIG)
        return print(f"{CONFIG.name} replaced (old copy in configs/backup). Now: python tray_counter.py --config {CONFIG.name} --no-video")
    truth = json.loads(TRUTH.read_text(encoding="utf-8")).get(CLIP)
    if not truth or not (truth["must"] or truth["not"]):
        raise SystemExit(f"no answers for {CLIP} yet: add some first, e.g.\n"
                         f"   python pink_learn.py --clip {CLIP} --answer T2 54.9 1   (a real drop)\n"
                         f"   python pink_learn.py --clip {CLIP} --answer B6 63.3 0   (not a drop)")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    t0 = time.time()
    clip = Clip(cfg)
    print(f"video read in {time.time() - t0:.0f}s")
    save(truth, *learn(clip, truth, a.rounds))


if __name__ == "__main__":
    main()
