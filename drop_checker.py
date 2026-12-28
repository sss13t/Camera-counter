"""Learn from the user's answers which counted drops are real, and point at the drops that look wrong.

    python drop_checker.py --clip 20261221-162904blur
    -> output/drop_checker_<clip>.csv   every drop with P(not a real drop), most suspicious first
       (leave-one-out accuracy on the answers is printed first: trust the ranking only if that is good)

Nothing is changed in the counts: the list feeds the next check sheet (make_check_sheet.py --suspects).
Works on step-detector clips (the blur clip); drops are taken with every max_step cap off, so the false
counts the caps already remove still teach the model.

Features of a drop (per worker, so a busy and a slow worker compare fairly):
  step, step / worker median, hand reach, gap to previous / next drop / worker median gap,
  other trays jumping at the same moment, glove over the tray, brightest-pixel change (glare), share of the
  change at the box edge
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import pink_learn as P
import tray_counter as T

ROOT = Path(__file__).resolve().parent
NAMES = ["step", "step_rel", "reach", "gap_prev_rel", "gap_next_rel", "together", "glove", "glare", "edge"]


def collect(clip):
    P.set_clip(clip)
    cfg = json.loads(P.CONFIG.read_text(encoding="utf-8"))
    if cfg.get("detector") != "step":
        raise SystemExit("drop_checker.py works on step-detector clips only for now")
    _, trays = T.load(P.CONFIG)
    fps, n, crops, depth, _ = T.read_table(ROOT / cfg["video_source"], trays, None, T.HandDepth(cfg))
    curves = T.step_curves(crops, fps, n)
    idx = {s: i for i, s in enumerate(cfg["workers"])}
    a = SimpleNamespace(**P.ARGS, combo=None, shift_check=None)
    drops = {s: T.step_drops(curves[s], depth[:, idx[s]], fps, a, w.get("min_step", cfg.get("min_step", 2.)),
                             w.get("min_hand", cfg.get("min_hand", 1.)))            # no max_step: see every candidate
             for s, w in cfg["workers"].items()}
    med = {s: float(np.median(c[c > 0])) if (c > 0).any() else 1. for s, c in curves.items()}
    rows = []
    q = lambda x: round(x * fps)
    for s, ds in drops.items():
        times = [d[0] for d in ds]
        steps = [d[2] for d in ds]
        gaps = np.diff(times)
        mg = float(np.median(gaps)) if len(gaps) else 5.
        ms = float(np.median(steps)) if steps else 1.
        for k, (t, reach, step) in enumerate(ds):
            i = q(t)
            others = sum(curves[o][max(0, i - q(.3)):i + q(.3)].max() > 3 * med[o] for o in curves if o != s)
            glove = glare = edge = 0.
            for first, g, h in crops[s]:
                j = i - first
                if q(.6) <= j < len(g) - q(.6):
                    glove = float(h[j - q(.5):j + q(.5)].mean(axis=(1, 2)).max())
                    pre, post = g[j - q(.55):j - q(.13)].astype(np.float32), g[j + q(.13):j + q(.55)].astype(np.float32)
                    glare = float(abs(np.percentile(post.max((1, 2)), 50) - np.percentile(pre.max((1, 2)), 50)))
                    d = np.abs(np.median(pre, 0) - np.median(post, 0))
                    m = d > max(8., np.percentile(d, 95))
                    H, W = m.shape
                    band = np.zeros_like(m)
                    bh, bw = max(1, H // 5), max(1, W // 5)
                    band[:bh], band[-bh:], band[:, :bw], band[:, -bw:] = 1, 1, 1, 1
                    edge = float((m & band).sum() / max(1, m.sum()))
                    break
            prev = (t - times[k - 1]) / mg if k else 3.
            nxt = (times[k + 1] - t) / mg if k + 1 < len(times) else 3.
            rows.append(dict(worker=s, time_s=round(t, 2), step=step, step_rel=step / ms, reach=reach,
                             gap_prev_rel=min(prev, 3.), gap_next_rel=min(nxt, 3.), together=others,
                             glove=glove, glare=glare, edge=edge))
    return cfg, rows


def label(rows, truth, tol=P.TOL):
    for r in rows:
        r["label"] = None
        for key, val in (("must", 1), ("not", 0)):
            if any(abs(r["time_s"] - x) <= tol for x in truth.get(key, {}).get(r["worker"], [])):
                r["label"] = val
    return rows


def model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=2., class_weight="balanced", max_iter=2000))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", default="20261221-162904blur")
    a = p.parse_args()
    cfg, rows = collect(a.clip)
    truth = json.loads(P.TRUTH.read_text(encoding="utf-8")).get(a.clip, {})
    rows = label(rows, truth)
    lab = [r for r in rows if r["label"] is not None]
    X = np.array([[r[k] for k in NAMES] for r in rows], float)
    XL = np.array([[r[k] for k in NAMES] for r in lab], float)
    y = np.array([r["label"] for r in lab])
    print(f"{len(rows)} candidate drops, {len(lab)} answered ({int(y.sum())} real, {int((1 - y).sum())} not)")
    if len(set(y)) < 2 or min(y.sum(), (1 - y).sum()) < 3:
        raise SystemExit("need at least 3 real and 3 not-real answers")
    right, wrong = 0, []
    for k in range(len(lab)):                              # leave one out: is the model better than guessing?
        keep = np.arange(len(lab)) != k
        m = model().fit(XL[keep], y[keep])
        pr = m.predict_proba(XL[k:k + 1])[0, 1]
        ok = (pr >= .5) == bool(y[k])
        right += ok
        if not ok:
            wrong.append((lab[k]["worker"], lab[k]["time_s"], "real" if y[k] else "not", round(float(pr), 2)))
    base = max(y.mean(), 1 - y.mean())
    print(f"leave-one-out: {right}/{len(lab)} right ({right / len(lab):.0%}); always guessing the bigger group: {base:.0%}")
    for w in wrong:
        print(f"   wrong on {w[0]} {w[1]}s (answer {w[2]}, model P(real)={w[3]})")
    m = model().fit(XL, y)
    coef = m[-1].coef_[0]
    print("what it learned (+ = looks real):", ", ".join(f"{k} {c:+.2f}" for k, c in sorted(zip(NAMES, coef), key=lambda x: -abs(x[1]))))
    pr = m.predict_proba(X)[:, 1]
    for r, v in zip(rows, pr):
        r["p_real"] = round(float(v), 3)
    out = ROOT / "output" / f"drop_checker_{a.clip}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["worker", "time_s", "p_real", "label"] + NAMES)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["p_real"]):
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in w.fieldnames})
    sus = [r for r in sorted(rows, key=lambda r: r["p_real"]) if r["label"] is None][:15]
    print(f"-> {out}\nmost suspicious unanswered drops:")
    for r in sus:
        print(f"   {r['worker']} {r['time_s']:7.2f}s  P(real) {r['p_real']:.2f}  step {r['step']:.1f} ({r['step_rel']:.1f}x)  "
              f"reach {r['reach']:.2f}  together {r['together']}  glare {r['glare']:.0f}")


if __name__ == "__main__":
    main()
