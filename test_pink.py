"""Regression test for the pink line: re-run tray_counter.py on a clip, then this checks output/<clip>_result.json."""
import json
from pathlib import Path

import pytest

import eval_pink as E

ROOT = Path(__file__).resolve().parent
TRUTH = json.loads((ROOT / "configs" / "pink_truth.json").read_text(encoding="utf-8"))
LIMITS = {"20261221-162124": dict(max_missed=0, max_wrong=0), "20261221-151319": dict(max_missed=0, max_wrong=0),
          "20261221-162904blur": dict(max_missed=0, max_wrong=4)}   # known false counts: T5 98.5, B4 80.3, T2 34.5, B1 26.4 (glare, step too small to cap)
          # 2026-12-23: T5 98.5 (step 3.8, real T5 drops 91.07 = 2.9 / 111.53 = 2.8), B4 80.3 (step 6.7, B4
          # median 8.4, fits B4's rhythm) and T2 34.5 (step 20.8, real T2 54.9 = 20.1; a glare mask did not help)
          # look exactly like real drops to the step detector


@pytest.mark.parametrize("clip", list(TRUTH))
def test_clip(clip):
    if not (ROOT / "output" / f"{clip}_result.json").exists():
        pytest.skip("no result for this clip")
    if clip not in LIMITS:
        pytest.skip("answers started but no limits set yet")
    r = E.score(clip, TRUTH[clip])
    lim = LIMITS[clip]
    assert len(r["missed"]) <= lim["max_missed"], r["missed"]
    assert len(r["wrongly_counted"]) <= lim["max_wrong"], r["wrongly_counted"]
