"""Runs train.py for many folds side by side (5 at a time, one thread each: fastest on this 4-core PC).
    python experiments/reachnet/run_folds.py --tag base [--seeds 0 1] [--folds 0 1 2 ...] [-- extra train.py options]"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--tag", default="base")
p.add_argument("--seeds", nargs="+", default=["0"])
p.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4", "5", "135849", "135927"])
p.add_argument("--jobs", type=int, default=5)
a, extra = p.parse_known_args()
extra = [e for e in extra if e != "--"]


def one(j):
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("train.py")), "--fold", j[1], "--seed", j[0], "--tag",
                        a.tag, *extra], capture_output=True, text=True)
    print((r.stdout.strip().splitlines() or ["?"])[-1] if r.returncode == 0 else r.stderr[-1500:], flush=True)
    return r.returncode


t0 = time.time()
with ThreadPoolExecutor(a.jobs) as ex:
    rc = list(ex.map(one, [(s, f) for s in a.seeds for f in a.folds]))
print(f"done in {time.time() - t0:.0f} s, failed {sum(map(bool, rc))}")
sys.exit(any(rc))
