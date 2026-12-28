"""Step 2c: small models over time on frozen features (features.py) and/or the old counter's signals. Same folds and
output files as train.py, so compare.py scores them the same way.

    python experiments/reachnet/heads.py --feat mbv3 --head tcn --tag mbv3_tcn [--seeds 0 1 2]
--feat: mbv3 | dino | s3d | none (signals only) ; join two with + ; --head: tcn | mstcn | gru | tf"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

from common import OUT
from net import TBlock, norm_sig
from train import NF, folds, load


class Head(nn.Module):
    def __init__(self, d, kind, c=64, p=.4):
        super().__init__()
        self.kind = kind
        self.inp = nn.Sequential(nn.Dropout(p), nn.Conv1d(d, c, 1), nn.ReLU()) if d else None
        self.mix = nn.Conv1d((c if d else 0) + 5, c, 1)
        tcn = lambda: nn.Sequential(*[TBlock(c, k, .3) for k in (1, 2, 4, 8, 12)])
        if kind == "gru":
            self.t = nn.GRU(c, c // 2, 2, batch_first=True, bidirectional=True, dropout=.3)
        elif kind == "tf":
            self.loc = TBlock(c, 1, .3)
            self.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(c, 4, 128, .3, batch_first=True, norm_first=True), 2,
                                           enable_nested_tensor=False)
        else:
            self.t = tcn()
        self.out = nn.Conv1d(c, 1, 1)
        if kind == "mstcn":                                  # later stages only see the earlier stage's answer
            self.more = nn.ModuleList([nn.Sequential(nn.Conv1d(1, c, 1), tcn(), nn.Conv1d(c, 1, 1)) for _ in range(2)])

    def forward(self, x, f):
        s = norm_sig(f).transpose(1, 2)
        z = self.mix(torch.cat([self.inp(x.transpose(1, 2)), s], 1) if self.inp is not None else s)
        if self.kind == "gru":
            z = self.t(z.transpose(1, 2))[0].transpose(1, 2)
        elif self.kind == "tf":
            T = z.shape[2]
            near = (torch.arange(T)[:, None] - torch.arange(T)[None]).abs() > 40      # look +-4 s
            z = self.t(self.loc(z).transpose(1, 2), mask=near).transpose(1, 2)
        else:
            z = self.t(z)
        o = [self.out(z)]
        for m in getattr(self, "more", []):
            o.append(m(torch.sigmoid(o[-1])))
        return torch.cat(o, 1)                               # B, stages, T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feat", default="mbv3")
    p.add_argument("--head", default="tcn")
    p.add_argument("--tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--pca", type=int, default=128)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    items, fo, t0 = load(), folds(), time.time()
    for it in items:
        del it["x"]
    raw = [np.load(OUT / f"feat_{n}.npz") for n in a.feat.split("+")] if a.feat != "none" else []
    raw = [[[z[f"{i}_{k}"].astype(np.float32) for k in (0, 1)] for i in range(len(items))] for z in raw]
    for fold in [str(k) for k in range(NF)] + ["135849", "135927"]:
        clip = len(fold) > 2
        te = [i for i in range(len(items)) if (fold in items[i]["w"]["clip"] if clip else fo[i] == int(fold))]
        tr = [i for i in range(len(items)) if i not in te]
        X = [[[] for _ in (0, 1)] for _ in items]
        for z in raw:                                        # PCA from the training seats only
            A = torch.from_numpy(np.concatenate([z[i][k][::3] for i in tr for k in (0, 1)]))
            mu = A.mean(0)
            torch.manual_seed(0)
            _, S, V = torch.pca_lowrank(A - mu, a.pca, center=False, niter=3)
            sd = (S / len(A) ** .5).clamp(min=1e-3)
            sd = sd.clamp(min=float(sd[0]) * .05)
            for i in range(len(items)):
                for k in (0, 1):
                    X[i][k].append((torch.from_numpy(z[i][k]) - mu) @ V / sd)
        X = [[torch.cat(v, 1) if v else torch.zeros(len(it["t"]), 0) for v in x] for x, it in zip(X, items)]
        Fs = []
        for it in items:
            g = it["f"].copy()
            g[:, 3] = 1 - g[:, 3]
            Fs.append([torch.from_numpy(it["f"]), torch.from_numpy(g)])
        Y, M = [torch.from_numpy(i["y"]) for i in items], [torch.from_numpy(i["m"]) for i in items]
        for seed in a.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Head(X[0][0].shape[1], a.head)
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.05)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=.15)
            for _ in range(a.steps):
                net.train()
                bx, bf, by, bm = [], [], [], []
                for _ in range(12):
                    i, k = tr[rng.integers(len(tr))], int(rng.integers(2))
                    ok = torch.nonzero(M[i])
                    s = int(np.clip(rng.integers(int(ok[0]) - 40, max(int(ok[0]) - 39, int(ok[-1]) - 80)), 0, len(Y[i]) - 120))
                    f = Fs[i][k][s:s + 120].clone()
                    f[:, 0] *= float(rng.uniform(.6, 1.5))
                    if raw and rng.random() < .3:
                        f[:, :4] = 0
                    x = X[i][k][s:s + 120]
                    bx.append(x + .3 * torch.randn_like(x) + .3 * torch.randn(1, x.shape[1]))
                    bf.append(f), by.append(Y[i][s:s + 120]), bm.append(M[i][s:s + 120])
                x, f, y, m = map(torch.stack, (bx, bf, by, bm))
                o = net(x, f)
                l = fn.binary_cross_entropy_with_logits(o, y[:, None].expand_as(o), reduction="none") * (m * (1 + 2 * y))[:, None]
                l = l.sum() / m.sum().clamp(min=1) / o.shape[1]
                opt.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
                sch.step()
            net.eval()
            res = {}
            with torch.no_grad():
                for i in te:
                    key = f"{items[i]['w']['clip']}|{items[i]['w']['seat']}"
                    res[key] = sum(torch.sigmoid(net(X[i][k][None], Fs[i][k][None])[0, -1]).numpy() for k in (0, 1)) / 2
                    res["t|" + key] = items[i]["t"]
            np.savez_compressed(OUT / f"pred_{a.tag}_{fold}_s{seed}.npz", **res)
    print(a.tag, f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
