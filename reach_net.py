"""Learned reach detector for lane_counter.py (--reach-model): small video models trained on eye-checked reaches
(experiments/reachnet/). Frame by frame, only the past plus a few seconds of delay, so a file and a live camera give
the same counts. Several models/reachnet_s*.pt are averaged."""
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "reachnet"))
THR, GAP = .5, 2.                 # chosen on seats the models had not seen (compare.py, 2026-12-28)
WIN, LOOK, EVERY = 14., 3., 1.    # s: stretch given to the model; it needs this much after a moment; run this often


class NetDetector:
    def __init__(self, zones, h, fps, models=None, thr=THR, gap=GAP):
        import torch
        from extract import seat_crop
        from net import HZ, ReachNet, norm_sig, peaks
        self.torch, self.crop, self.peaks, self.norm = torch, seat_crop, peaks, norm_sig
        files = [Path(models)] if models and Path(models).is_file() else sorted(Path(models or ROOT / "models").glob("reachnet_s*.pt"))
        if not files:
            raise SystemExit("no models/reachnet_s*.pt: python experiments/reachnet/train.py --fold all --seed 0")
        self.nets = []
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=True)
            n = ReachNet(sig=d["sig"])
            n.load_state_dict(d["state"])
            self.nets.append(n.eval())
        self.z, self.h, self.fps, self.hz, self.thr, self.gap = zones, h, fps, HZ, thr, gap
        self.J = len(zones)
        n = int(round(WIN * HZ))
        self.t, self.sit, self.f = deque(maxlen=n), deque(maxlen=n), deque(maxlen=n)
        self.emb = [deque(maxlen=n) for _ in range(2 * len(files))]      # picture part, per model and mirror
        self.prev = None
        self.seen = deque(maxlen=max(1, int(round(fps))))
        self.acc, self.i, self.k = [], 0, 0
        self.last = np.full(self.J, -1e9)                                # last emitted reach per seat
        self.new = 0

    def update(self, t, frame, sig, seen, owner, pos):
        """every frame -> [(seat index, reach time)], given about LOOK + gap seconds after the reach"""
        own = np.asarray(owner)
        self.acc.append((np.array(sig), own == np.arange(self.J), (own >= 0) & (own != np.arange(self.J)), np.array(pos),
                         np.array(seen, float)))
        self.seen.append(np.array(seen, float))
        i, self.i = self.i, self.i + 1
        if i < round(self.k / self.hz * self.fps):
            return []
        self.k += 1
        self._sample(t, frame)
        self.new += 1
        if self.new < EVERY * self.hz:
            return []
        self.new = 0
        return self._emit(False)

    def flush(self):
        """at the end of a file: the last seconds too"""
        return self._emit(True) if len(self.t) > 10 else []

    def _sample(self, t, frame):
        g, o, a, p, c = (np.stack(v) for v in zip(*self.acc))
        self.acc = []
        m, r = g.argmax(0), np.arange(self.J)
        pos = p[m, r]
        pos = np.where([z[0] == "bot" for z in self.z], 1 - pos, pos)
        self.f.append(np.stack([g.max(0), o.any(0), a.any(0), pos, c.mean(0)], 1).astype(np.float32))
        self.t.append(t)
        self.sit.append(np.mean(self.seen, 0) >= .5)                     # somebody at the seat in the last second
        im = cv2.blur(frame, (3, 3))
        x = np.stack([self.crop(im, z, self.h) for z in self.z]).astype(np.float32) / 255
        prev, self.prev = (x if self.prev is None else self.prev), x
        torch = self.torch
        with torch.inference_mode():
            for fl in (0, 1):
                u, v = (x[:, :, ::-1], prev[:, :, ::-1]) if fl else (x, prev)
                u, v = (torch.from_numpy(np.ascontiguousarray(q)).permute(0, 3, 1, 2) for q in (u, v))
                z = torch.cat([(u - .4) * 3, (u - v) * 5], 1)            # as ReachNet.forward
                for q, n in enumerate(self.nets):
                    self.emb[2 * q + fl].append(n.fc(n.sq(n.cnn(z))))

    def _emit(self, end):
        torch, t = self.torch, np.array(self.t)
        f = torch.from_numpy(np.stack(self.f, 1))                        # J, T, 5
        g = f.clone()
        g[..., 3] = 1 - g[..., 3]
        P = 0
        with torch.inference_mode():
            for q, n in enumerate(self.nets):
                for fl, s in ((0, f), (1, g)):
                    z = torch.stack(tuple(self.emb[2 * q + fl]), 2)
                    if n.sig:
                        z = torch.cat([z, self.norm(s).transpose(1, 2)], 1)
                    P = P + torch.sigmoid(n.out(n.t(n.mix(z)))[:, 0]).numpy()
        P = P / (2 * len(self.nets)) * np.stack(self.sit, 1)
        safe, out = t[-1] - (0 if end else LOOK + self.gap), []
        first = t[0] + (0 if t[0] < 1 else 2.)                           # the start of the stretch lacks context too
        for j in range(self.J):
            for r in self.peaks(P[j], t, self.thr, self.gap):
                if first <= r <= safe and r - self.last[j] >= self.gap - 1e-6:
                    self.last[j] = r
                    out.append((j, r))
        return sorted(out, key=lambda e: e[1])
