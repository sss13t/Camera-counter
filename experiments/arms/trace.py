"""python trace.py clip seat t0 t1 [key=val ...] -> every _decide for that seat with its state"""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys, json
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
from pathlib import Path
clip, seat, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
kw = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[5:]}
cfg = json.loads(Path(rf"{ROOT}\configs\stations_config_{clip}.json").read_text(encoding="utf-8"))
d = dict(np.load(rf"{ROOT}\output\{clip}_lane_signals.npz"))
fps, ids = float(d["fps"]), list(d["ids"])


class S:
    def __init__(s, i): s.id = i


det = lc.ReachDetector(len(ids), fps, lc.params_for(cfg, [S(i) for i in ids], **kw), nbrs=lc.neighbours(cfg, ids))
K = ids.index(seat)
orig = det._decide


def dec(k, s0, out):
    if k == K and t0 <= s0 <= t1:
        n0 = len(out)
        st = dict(s0=round(s0, 2), hpos=round(det.hpos[k], 2), votes={ids[q]: n for q, n in det.votes[k].items()},
                  last_end=round(det.last_end[k], 2), last_kept=det.last_kept[k],
                  last_reach=round(det.last_reach[k], 2), last_edge=det.last_edge[k], strad=f"{det.strad[k]}/{det.nfr[k]}")
        orig(k, s0, out)
        print(st, "->", [(ids[q], round(t, 2)) for q, t in out[n0:]] or "not counted")
    else:
        orig(k, s0, out)


det._decide = dec
for i in range(len(d["sig"])):
    det.update(i / fps, d["sig"][i], d["present"][i], d["owner"][i], d["pos"][i])
