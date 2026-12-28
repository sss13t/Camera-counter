"""Pick the counted drops the counter is least sure about, and make a picture strip for each, so the user can
check many spots quickly and answer them with pink_learn.py --answer.

    python make_check_sheet.py --clip 20261221-162904blur        # -> output/check_<clip>/  (one .jpg per spot + index.csv)
    python make_check_sheet.py --clip 20261221-162124 --per-worker 3

Per worker (skipping spots already answered in pink_truth.json):
  - "weak":  drops whose evidence is closest to the worker's threshold (they might be nothing)
  - "huge":  drops far bigger than the worker's usual drop (glare, a tray moved - like B6 63.3 / 138.67 on the blur clip)
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import pink_learn as P

ROOT = Path(__file__).resolve().parent


def spots(clip, cfg, res, truth, per_worker, workers=None):
    step = cfg.get("detector") == "step"
    marks = {s: truth.get("must", {}).get(s, []) + truth.get("not", {}).get(s, []) for s in cfg["workers"]}
    out = []
    for w in res["workers"]:
        s = w["station"]
        if workers and s not in workers:
            continue
        wc = cfg["workers"][s]
        if step:
            need_a, need_b = wc.get("min_step", cfg.get("min_step", 2.)), wc.get("min_hand", cfg.get("min_hand", 1.))
            ev = [(d["time_s"], d["change"] / need_a, d["motion"] / need_b, d["change"]) for d in w["drops"]]
        else:
            need_a = wc.get("min_motion", cfg.get("min_motion", .045))
            need_b = wc.get("min_change", cfg.get("min_change", .015))
            ev = [(d["time_s"], d["motion"] / need_a, d["change"] / need_b, d["change"]) for d in w["drops"]]
        ev = [e for e in ev if not any(abs(e[0] - x) <= 1.0 for x in marks.get(s, []))]
        if not ev:
            continue
        size = np.median([e[3] for e in ev]) or 1e-9
        weak = sorted(ev, key=lambda e: min(e[1], e[2]))[:per_worker]
        huge = [e for e in sorted(ev, key=lambda e: -e[3]) if e[3] > 2.5 * size and e not in weak][:1]
        out += [(s, e[0], "weak", f"margin x{min(e[1], e[2]):.2f}") for e in weak]
        out += [(s, e[0], "huge", f"{e[3] / size:.1f}x usual") for e in huge]
    return sorted(out)


def strip(cap, fps, W, H, box, t, label, n=8, before=.8, after=.6, pad=60, zoom=2.2):
    x1, y1, x2, y2 = [int(v * d) for v, d in zip(box, (W, H, W, H))]
    xa, ya, xb, yb = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    tiles = []
    for tt in np.linspace(t - before, t + after, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(tt * fps)))
        ok, f = cap.read()
        if not ok:
            continue
        c = f[ya:yb, xa:xb].copy()
        cv2.rectangle(c, (x1 - xa, y1 - ya), (x2 - xa, y2 - ya), (0, 255, 255), 1)
        c = cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, f"{tt:.2f}", (5, 22), 0, .65, (0, 0, 255), 2)
        if abs(tt - t) < (before + after) / (2 * (n - 1)):
            cv2.rectangle(c, (0, 0), (c.shape[1] - 1, c.shape[0] - 1), (0, 0, 255), 3)   # the counted moment
        tiles.append(c)
    img = np.hstack(tiles)
    bar = np.zeros((34, img.shape[1], 3), np.uint8)
    cv2.putText(bar, label, (8, 24), 0, .75, (255, 255, 255), 2)
    return np.vstack([bar, img])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", default="20261221-162904blur")
    p.add_argument("--per-worker", type=int, default=2)
    p.add_argument("--workers", nargs="*", help="only these (default: all)")
    p.add_argument("--suspects", type=int, metavar="N", help="instead: the N unanswered drops drop_checker.py finds "
                                                             "most suspicious (still counted now)")
    p.add_argument("--random", type=int, metavar="N", help="instead: N counted drops picked at random (unanswered), "
                                                           "to measure how many counts are wrong overall")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    P.set_clip(a.clip)
    cfg = json.loads(P.CONFIG.read_text(encoding="utf-8"))
    res = json.loads((ROOT / "output" / f"{a.clip}_result.json").read_text(encoding="utf-8"))
    truth = json.loads(P.TRUTH.read_text(encoding="utf-8")).get(a.clip, {})
    if a.suspects:
        src = ROOT / "output" / f"drop_checker_{a.clip}.csv"
        if not src.exists():
            raise SystemExit(f"run python drop_checker.py --clip {a.clip} first")
        counted = {(w["station"], d["time_s"]) for w in res["workers"] for d in w["drops"]}
        rows = [r for r in csv.DictReader(src.open(encoding="utf-8-sig")) if not r["label"]
                and (r["worker"], float(r["time_s"])) in counted]
        todo = [(r["worker"], float(r["time_s"]), "suspect", f"P(real) {float(r['p_real']):.2f}") for r in rows[:a.suspects]]
    elif a.random:
        answered = [(s, t) for k in ("must", "not") for s, ts in truth.get(k, {}).items() for t in ts]
        pool = [(w["station"], d["time_s"]) for w in res["workers"] for d in w["drops"]
                if not any(s == w["station"] and abs(t - d["time_s"]) <= .8 for s, t in answered)]
        pick = sorted(np.random.default_rng(a.seed).choice(len(pool), min(a.random, len(pool)), replace=False))
        todo = [(*pool[i], "random", f"1 of {len(pool)} unchecked counts") for i in pick]
    else:
        todo = spots(a.clip, cfg, res, truth, a.per_worker, a.workers)
    out = ROOT / "output" / (f"check_{a.clip}" + ("_suspects" if a.suspects else "_random" if a.random else ""))
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    cap = cv2.VideoCapture(str(ROOT / cfg["video_source"]))
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    rows = []
    for k, (s, t, kind, why) in enumerate(todo, 1):
        trays = [tr for tr in cfg["workers"][s]["trays"] if tr.get("from_s", 0) <= t < tr.get("to_s", 1e9)]
        if not trays:
            continue
        name = f"{k:02d}_{s}_{t:.2f}.jpg"
        cv2.imwrite(str(out / name), strip(cap, fps, W, H, trays[0]["box"], t,
                                           f"#{k}  {s} #{cfg['workers'][s].get('cap_id', '')}  counted at {t:.2f}s  ({kind}: {why})  - real drop?"))
        rows.append([k, s, t, kind, why, name, f"python pink_learn.py --clip {a.clip} --answer {s} {t} <1 real / 0 not>"])
    cap.release()
    with (out / "index.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["no", "worker", "time_s", "kind", "why", "picture", "answer with"])
        w.writerows(rows)
    print(f"{len(rows)} spots -> {out}")
    for r in rows:
        print(f"  #{r[0]:<3} {r[1]:3} {r[2]:7.2f}s  {r[3]:4}  {r[4]}")


if __name__ == "__main__":
    main()
