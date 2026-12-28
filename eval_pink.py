"""Score pink-line results (output/<clip>_result.json from tray_counter.py) against pink_truth.json.

    python eval_pink.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def score(clip, truth, out=ROOT / "output", tol=.8):
    res = json.loads((out / f"{clip}_result.json").read_text(encoding="utf-8"))
    ev = {w["station"]: [d["time_s"] for d in w["drops"]] for w in res["workers"]}
    near = lambda k, x: any(abs(t - x) <= tol for t in ev.get(k, []))
    missed = [(k, x) for k, v in truth["must"].items() for x in v if not near(k, x)]
    wrong = [(k, x) for k, v in truth["not"].items() for x in v if near(k, x)]
    return {"total": res["total_pcs"], "must": sum(map(len, truth["must"].values())), "missed": missed,
            "not": sum(map(len, truth["not"].values())), "wrongly_counted": wrong}


def main():
    truth = json.loads((ROOT / "configs" / "pink_truth.json").read_text(encoding="utf-8"))
    for clip, t in truth.items():
        if not (ROOT / "output" / f"{clip}_result.json").exists():
            print(clip, "no result yet")
            continue
        r = score(clip, t)
        print(f"{clip}: total {r['total']} | must-count {r['must'] - len(r['missed'])}/{r['must']} "
              f"| must-not {r['not'] - len(r['wrongly_counted'])}/{r['not']}")
        for k, x in r["missed"]:
            print(f"   missed    {k} {x}s")
        for k, x in r["wrongly_counted"]:
            print(f"   counted   {k} {x}s (should not)")


if __name__ == "__main__":
    main()
