"""Step 2: trains on the eye-labelled seat-minutes and predicts the ones it was NOT trained on.

    python experiments/reachnet/train.py --fold 0           # seats split in 6 groups: trains on 5, predicts the 6th
    python experiments/reachnet/train.py --fold 135849      # leave a clip out: trains on the other clip only
    python experiments/reachnet/train.py --fold all         # final model, all seats -> models/reachnet_s<seed>.pt
Predictions -> output/reachnet/pred_<tag>_<fold>_s<seed>.npz ; compare.py scores them."""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as fn

from common import OUT, ROOT, truth
from net import HZ, ReachNet

NF = 6


def folds():
    """window index -> fold; seats spread over the folds within each clip and row"""
    return [i % NF for i, _ in enumerate(truth())]


def load():
    """only the labelled stretch of each seat (+-6 s), to keep memory small when folds run side by side"""
    items, cur, d = [], None, None
    for w in truth():
        if w["clip"] != cur:
            d = None
            cur, d = w["clip"], dict(np.load(OUT / f"{w['clip']}.npz"))
        j, t = list(d["ids"]).index(w["seat"]), d["t"]
        y = np.zeros(len(t), np.float32)
        for r in w["reaches"]:
            y = np.maximum(y, np.exp(-.5 * ((t - r) / .3) ** 2))
        m = ((t >= w["from"]) & (t <= w["to"])).astype(np.float32)
        for a, b in w["ambiguous"]:
            m[(t >= a - .3) & (t <= b + .3)] = 0
        for r in w["reaches"]:                            # a labelled reach stays, even next to an unclear stretch
            m[(abs(t - r) <= .3) & (t >= w["from"]) & (t <= w["to"])] = 1
        q = (t >= w["from"] - 6) & (t <= w["to"] + 6)
        items.append(dict(w=w, x=d["X"][j][q], f=d["F"][j][q], t=t[q], y=y[q], m=m[q]))
    return items


VDO4 = "VDO4_full_lane"


def load_vdo4():
    """VDO4 as extra training seats: the hand-tuned counter's counts (output/VDO4_full_result.json, right on 86 of 87
    marked tosses), replaced by the eye-marked tosses where a stretch was marked. Seats join the folds in turn."""
    import json
    d = dict(np.load(OUT / f"{VDO4}.npz"))
    tr = json.loads((ROOT / "configs" / "vdo4_truth.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "output" / "VDO4_full_result.json").read_text(encoding="utf-8"))
    out, t = [], d["t"]
    for k, s in enumerate(d["ids"]):
        ts = [x["time_s"] for w in res["workers"] for x in w["tosses"] if x["station"] == s]
        m = np.full(len(t), .6, np.float32)
        for w in [w for w in tr["tosses"] if w["station"] == s]:
            ts = [x for x in ts if not w["from_s"] <= x < w["to_s"]] + w["tosses_s"]
            m[(t >= w["from_s"]) & (t < w["to_s"])] = 1.
        for x in tr["ambiguous_s"].get(s, []):
            m[abs(t - x) <= .6] = 0
        y = np.max([np.exp(-.5 * ((t - x) / .3) ** 2) for x in ts], 0).astype(np.float32)
        out.append(dict(w=dict(clip=VDO4, seat=str(s)), x=d["X"][k], f=d["F"][k], t=t, y=y, m=m, fold=k % NF))
    return out


def batch(items, rng, B, T):
    X, F, Y, M = [], [], [], []
    for _ in range(B):
        it = items[rng.integers(len(items))]
        lo, hi = np.flatnonzero(it["m"])[[0, -1]]
        s = int(np.clip(rng.integers(lo - T // 4, max(lo - T // 4 + 1, hi - T * 3 // 4)), 0, len(it["t"]) - T))
        x, f = it["x"][s:s + T], it["f"][s:s + T].copy()
        dy, dx = rng.integers(-3, 4), rng.integers(-5, 6)
        x = np.roll(x, (dy, dx), (1, 2))
        if rng.random() < .5:
            x, f[:, 3] = x[:, :, ::-1], 1 - f[:, 3]
        x = torch.from_numpy(x.copy()).float() / 255
        x = (x - .4) * float(rng.uniform(.7, 1.3)) + .4 + float(rng.uniform(-.1, .1))
        x = x * torch.tensor(rng.uniform(.88, 1.12, 3), dtype=torch.float32)
        if rng.random() < .3:                             # haze, as on the left side of 135849
            a = float(rng.uniform(.1, .4))
            x = x * (1 - a) + a * .6
        if rng.random() < .5:                             # hide a patch
            a, b = rng.integers(0, 36), rng.integers(0, 60)
            x[:, a:a + 12, b:b + 20] = .4
        f[:, 0] *= rng.uniform(.6, 1.5)
        if rng.random() < .3:                             # do not lean on the old signal alone
            f[:, :4] = 0
        X.append(x), F.append(torch.from_numpy(f))
        Y.append(torch.from_numpy(it["y"][s:s + T])), M.append(torch.from_numpy(it["m"][s:s + T]))
    return map(torch.stack, (X, F, Y, M))


def predict(net, it):
    net.eval()
    with torch.no_grad():
        P = 0
        for flip in (False, True):
            x, f = it["x"], it["f"].copy()
            if flip:
                x, f[:, 3] = x[:, :, ::-1], 1 - f[:, 3]
            x = torch.from_numpy(x.copy()).float()[None] / 255
            P = P + torch.sigmoid(net(x, torch.from_numpy(f)[None]))[0].numpy() / 2
    return P


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--no-sig", action="store_true", help="pictures only, without the old counter's signals")
    p.add_argument("--tag", default="base")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--vdo4", action="store_true", help="learn from VDO4 too (load_vdo4)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    items, fo = load(), folds()
    if a.vdo4:
        ex = load_vdo4()
        items, fo = items + ex, fo + [i["fold"] for i in ex]
    if a.fold == "all":
        tr, te = items, []
    elif len(a.fold) > 2:
        tr, te = [i for i in items if a.fold not in i["w"]["clip"]], [i for i in items if a.fold in i["w"]["clip"]]
    else:
        tr, te = [i for i, k in zip(items, fo) if k != int(a.fold)], [i for i, k in zip(items, fo) if k == int(a.fold)]
    net = ReachNet(sig=not a.no_sig)
    net.cnn = net.cnn.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.steps, pct_start=.15)
    t0, run = time.time(), 0.
    for s in range(a.steps):
        net.train()
        x, f, y, m = batch(tr, rng, 6, 100)
        l = fn.binary_cross_entropy_with_logits(net(x, f), y, reduction="none") * m * (1 + 2 * y)
        l = l.sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        sch.step()
        run = .95 * run + .05 * float(l.detach())
        if (s + 1) % 100 == 0:
            print(f"fold {a.fold} s{a.seed} step {s + 1} loss {run:.3f} {time.time() - t0:.0f} s", flush=True)
    if a.fold == "all":
        torch.save(dict(state=net.state_dict(), sig=not a.no_sig), ROOT / "models" / f"reachnet{'' if a.tag in ('base', 'final') else '_' + a.tag}_s{a.seed}.pt")
    else:
        np.savez_compressed(OUT / f"pred_{a.tag}_{a.fold}_s{a.seed}.npz",
                            **{"t|" + f"{i['w']['clip']}|{i['w']['seat']}": i["t"] for i in te},
                            **{f"{i['w']['clip']}|{i['w']['seat']}": predict(net, i) for i in te})


if __name__ == "__main__":
    main()
