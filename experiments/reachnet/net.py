"""The reach model: a small CNN per crop, then convolutions over time -> chance that a reach starts at each moment.
It sees about +-3 s, so live it answers with a delay of about 3 s."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

HZ = 10.


def conv(i, o, s=1, g=1, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class TBlock(nn.Module):
    def __init__(self, c, d, p):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, c, 3, padding=d, dilation=d), nn.GroupNorm(8, c), nn.ReLU(), nn.Dropout(p),
                               nn.Conv1d(c, c, 1))

    def forward(self, x):
        return fn.relu(x + self.f(x))


class ReachNet(nn.Module):
    def __init__(self, sig=True, c=64, p=.3):
        super().__init__()
        self.sig = sig
        self.cnn = nn.Sequential(conv(6, 16, 2), conv(16, 32, 2), conv(32, 32), conv(32, 48, 2), conv(48, 64))
        self.sq = nn.Conv2d(64, 12, 1)                    # keeps where things are: 6 x 10 cells x 12
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(12 * 6 * 10, c), nn.ReLU())
        self.mix = nn.Conv1d(c + (5 if sig else 0), c, 1)
        self.t = nn.Sequential(*[TBlock(c, d, p) for d in (1, 2, 4, 8, 12)])
        self.out = nn.Conv1d(c, 1, 1)
        nn.init.constant_(self.out.bias, -2.)

    def forward(self, x, f):
        """x: B,T,H,W,3 float 0..1 ; f: B,T,5 -> B,T logits"""
        B, T = x.shape[:2]
        x = x.permute(0, 1, 4, 2, 3)
        d = x - torch.cat([x[:, :1], x[:, :-1]], 1)       # change since the last crop
        z = torch.cat([(x - .4) * 3, d * 5], 2).flatten(0, 1).contiguous(memory_format=torch.channels_last)
        z = self.fc(self.sq(self.cnn(z))).view(B, T, -1).transpose(1, 2)
        if self.sig:
            z = torch.cat([z, norm_sig(f).transpose(1, 2)], 1)
        return self.out(self.t(self.mix(z)))[:, 0]


def norm_sig(f):
    return torch.stack([f[..., 0] * 4, f[..., 1], f[..., 2], f[..., 3] * 2 - 1, f[..., 4]], -1)


def peaks(p, t, thr, gap):
    """times of the highest points above thr, none closer than gap s to a higher one"""
    p = np.convolve(p, [.25, .5, .25], mode="same")
    out = []
    for i in np.argsort(-p):
        if p[i] < thr:
            break
        if all(abs(t[i] - o) >= gap for o in out):
            out.append(float(t[i]))
    return sorted(out)
