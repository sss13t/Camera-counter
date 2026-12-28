"""The same kind of model for the pink-cap clips: 1 piece = a shrimp dropped into the worker's own tray.

    python experiments/reachnet/pink.py extract
    python experiments/reachnet/pink.py train --fold 0..5 | 151319 | 162124 | 162904blur | all [--seed 0]
    python experiments/reachnet/pink.py score

Few drops were checked by eye, so it learns from the tray counter's own counts, corrected with the user's answers
(configs/pink_truth.json, which weigh more). Scored on seats / clips it was not trained on."""
import argparse
import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as fn

from common import OUT, ROOT
from net import HZ, ReachNet, peaks

CLIPS = {"20261221-151319": "stations_config_pink", "20261221-162124": "stations_config_pink_0127",
         "20261221-162904blur": "stations_config_pink_blur"}
CW, CH, WX, FAR, NEAR = 80, 48, .085, .025, .16   # crop: tray centre +- WX of the width; beyond the tray's far / near edge
NF = 6


def cfg(clip):
    return json.loads((ROOT / "configs" / f"{CLIPS[clip]}.json").read_text(encoding="utf-8"))


def tray_at(w, t):
    for b in w["trays"]:
        if b.get("from_s", 0) <= t <= b.get("to_s", 1e9):
            return b["box"]
    return None


def extract():
    for clip in CLIPS:
        c, t0 = cfg(clip), time.time()
        cap = cv2.VideoCapture(str(ROOT / c["video_source"]))
        w, h, fps, n = int(cap.get(3)), int(cap.get(4)), cap.get(5), int(cap.get(7))
        ids, X, V, T, sheet = list(c["workers"]), [], [], [], []
        step = round(fps / HZ)
        for i in range(n):
            if not cap.grab():
                break
            if i % step:
                continue
            im, t = cv2.blur(cap.retrieve()[1], (3, 3)), i / fps
            row, ok = [], []
            for s in ids:
                b = tray_at(c["workers"][s], t)
                if b is None:
                    row.append(np.zeros((CH, CW, 3), np.uint8)), ok.append(False)
                    continue
                top, m = c["workers"][s]["row"] == "top", (b[0] + b[2]) / 2
                y0, y1 = (b[1] - NEAR, b[3] + FAR) if top else (b[1] - FAR, b[3] + NEAR)
                x0, x1, y0, y1 = (m - WX) * w, (m + WX) * w, y0 * h, y1 * h
                M = np.float32([[CW / (x1 - x0), 0, -x0 * CW / (x1 - x0)], [0, CH / (y1 - y0), -y0 * CH / (y1 - y0)]])
                q = cv2.warpAffine(im, M, (CW, CH), flags=cv2.INTER_AREA)
                row.append(q if top else q[::-1, ::-1]), ok.append(True)
            X.append(np.stack(row)), V.append(ok), T.append(t)
        X = np.stack(X, 1)
        np.savez(OUT / f"pink_{clip}.npz", X=X, ok=np.array(V).T, t=np.array(T), ids=np.array(ids))
        k = int(len(T) * .7)
        cv2.imwrite(str(OUT / f"pink_{clip}.jpg"), cv2.resize(np.vstack([np.hstack([X[j, k + d] for d in range(0, 24, 3)])
                                                                         for j in range(len(ids))]), None, fx=2, fy=2))
        print(clip, X.shape, f"{time.time() - t0:.0f} s", flush=True)


def items():
    truth = json.loads((ROOT / "configs" / "pink_truth.json").read_text(encoding="utf-8"))
    out, k = [], 0
    for clip in CLIPS:
        d = dict(np.load(OUT / f"pink_{clip}.npz"))
        r = json.loads((ROOT / "output" / f"{clip}_result.json").read_text(encoding="utf-8"))
        ev = {w["station"]: [x["time_s"] for x in w["drops"]] for w in r["workers"]}
        for j, s in enumerate(d["ids"]):
            must, no = truth[clip]["must"].get(s, []), truth[clip]["not"].get(s, [])
            old, t = ev.get(s, []), d["t"]
            y, m = np.zeros(len(t), np.float32), d["ok"][j].astype(np.float32) * .6
            for x in [x for x in old if all(abs(x - q) > .8 for q in no)] + must:
                y = np.maximum(y, np.exp(-.5 * ((t - x) / .3) ** 2))
            for x in must + no:                              # the user's answers weigh more
                m[abs(t - x) <= .8] *= 4
            out.append(dict(clip=clip, seat=str(s), fold=k % NF, x=d["X"][j], y=y.astype(np.float32), m=m, t=t, old=old, must=must,
                            no=no, ok=d["ok"][j]))
            k += 1
    return out


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng, I, t0 = np.random.default_rng(a.seed), items(), time.time()
    te = [] if a.fold == "all" else [i for i in I if (a.fold in i["clip"] if len(a.fold) > 2 else i["fold"] == int(a.fold))]
    tr = [i for i in I if not any(i is q for q in te)]
    for i in tr:
        i["lim"] = np.flatnonzero(i["m"])[[0, -1]]
    net = ReachNet(sig=False)
    net.cnn = net.cnn.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.steps, pct_start=.15)
    size = np.array([i["m"].astype(bool).sum() for i in tr], float)
    for s in range(a.steps):
        X, Y, M = [], [], []
        for _ in range(6):
            i = tr[rng.choice(len(tr), p=size / size.sum())]
            lo, hi = i["lim"]
            b = int(np.clip(rng.integers(lo - 20, max(lo - 19, hi - 80)), 0, len(i["t"]) - 100))
            x = np.roll(i["x"][b:b + 100], (rng.integers(-3, 4), rng.integers(-4, 5)), (1, 2))
            if rng.random() < .5:
                x = x[:, :, ::-1]
            x = torch.from_numpy(x.copy()).float() / 255
            x = ((x - .4) * float(rng.uniform(.6, 1.4)) + .4 + float(rng.uniform(-.1, .1))) * torch.tensor(rng.uniform(.85, 1.15, 3), dtype=torch.float32)
            X.append(x), Y.append(torch.from_numpy(i["y"][b:b + 100])), M.append(torch.from_numpy(i["m"][b:b + 100]))
        x, y, m = map(torch.stack, (X, Y, M))
        net.train()
        l = fn.binary_cross_entropy_with_logits(net(x, torch.zeros(6, 100, 5)), y, reduction="none") * m * (1 + 2 * y)
        l = l.sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        sch.step()
    if a.fold == "all":
        torch.save(dict(state=net.state_dict(), sig=False), ROOT / "models" / f"traynet_s{a.seed}.pt")
    net.eval()
    res = {}
    with torch.inference_mode():
        for i in te:
            p = 0
            for f in (1, -1):
                x = torch.from_numpy(i["x"][:, :, ::f].copy()).float()[None] / 255
                p = p + torch.sigmoid(net(x, torch.zeros(1, len(i["t"]), 5)))[0].numpy() / 2
            res[i["clip"] + "|" + i["seat"]] = p * i["ok"]
    if te:
        np.savez_compressed(OUT / f"pinkpred_{a.fold}_s{a.seed}.npz", **res)
    print("fold", a.fold, "s", a.seed, "loss", round(float(l), 3), f"{time.time() - t0:.0f} s", flush=True)


def pairs(a, b, tol=.8):
    a, b, i, j, h = sorted(a), sorted(b), 0, 0, 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            h, i, j = h + 1, i + 1, j + 1
        elif b[j] < a[i]:
            j += 1
        else:
            i += 1
    return h


def preds(names):
    acc = {}
    for n in names:
        for f in sorted(OUT.glob(f"pinkpred_{n}_s*.npz")):
            z = np.load(f)
            for k in z.files:
                acc.setdefault(k, []).append(z[k])
    return {k: np.mean(v, 0) for k, v in acc.items()}


def score():
    I = items()
    for kind, names in (("seats", [str(k) for k in range(NF)]), ("clips", ["151319", "162124", "162904blur"])):
        P = preds(names)
        if len(P) < len(I):
            print(kind, "not complete", len(P), len(I))
            continue
        print(f"--- unseen {kind}: against the tray counter's counts, and the user's answers")
        for clip in CLIPS:
            S = [i for i in I if i["clip"] == clip]
            for thr in (.3, .4, .5):
                got = {i["seat"]: peaks(P[clip + "|" + i["seat"]], i["t"], thr, 1.5) for i in S}
                h, n, g = (sum(v) for v in zip(*[(pairs(i["old"], got[i["seat"]]), len(i["old"]), len(got[i["seat"]])) for i in S]))
                near = lambda i, x: any(abs(q - x) <= .8 for q in got[i["seat"]])
                must, no = [near(i, x) for i in S for x in i["must"]], [near(i, x) for i in S for x in i["no"]]
                print(f"{clip[-10:]:>10} thr {thr}: tray counter {n}, model {g}, same {h} | must-count {sum(must)}/{len(must)}"
                      f" | must-not {len(no) - sum(no)}/{len(no)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["extract", "train", "score"])
    p.add_argument("--fold", default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    a = p.parse_args()
    {"extract": extract, "score": score}[a.what]() if a.what != "train" else train(a)
