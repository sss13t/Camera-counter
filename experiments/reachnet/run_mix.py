"""Runs every fold of the v4 (train.py --vdo4) and pink (pink.py) models; folds already predicted are skipped, so an
interrupted run can simply be started again. Delete the pred files in output/reachnet to train them afresh."""
import subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from common import OUT
D=r"experiments\reachnet"
J=[[D+r"\train.py","--fold",f,"--tag","v4","--vdo4"] for f in ("0","1","2","3","4","5","135849","135927") if not (OUT/f"pred_v4_{f}_s0.npz").exists()]
P=[[D+r"\pink.py","train","--fold",f,"--steps","300"] for f in ("0","1","2","3","4","5","151319","162124","162904blur") if not (OUT/f"pinkpred_{f}_s0.npz").exists()]
def one(c):
    r=subprocess.run([sys.executable,*c],capture_output=True,text=True)
    print((r.stdout.strip().splitlines() or ["?"])[-1] if not r.returncode else r.stderr[-1500:],flush=True); return r.returncode
t=time.time()
with ThreadPoolExecutor(5) as ex: rc=list(ex.map(one,J+P))
print(f"done {time.time()-t:.0f} s, failed {sum(map(bool,rc))}")
