"""python recomp_head.py TAG [MODEL] -> output/arms_exp/<clip>_<TAG>.npz with owner = nearest cap to the arm's far end"""
from pathlib import Path as _Path
ROOT = str(_Path(__file__).resolve().parents[2])   # the project folder
import sys
sys.path.insert(0, ROOT)
import numpy as np, lane_counter as lc
SP = rf"{ROOT}\output\arms_exp"
tag, model = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
for c in ("20261223-135927", "20261223-135849"):
    d = lc.compute_signals(rf"{ROOT}\configs\stations_config_{c}.json", model, by_head=True)
    np.savez_compressed(rf"{SP}\{c}_{tag}.npz", **d)
    print(c, "done", flush=True)
