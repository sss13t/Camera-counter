"""Regression test: the toss counter must keep matching the hand-checked answers for VDO4.

Needs output/VDO4_full_signals.npz (made by: python main.py --video VDO4_full.avi). Skipped without it.
"""
import json
from pathlib import Path

import pytest

import eval_counts as E

ROOT = Path(__file__).resolve().parent
SIG = ROOT / "output" / "VDO4_full_signals.npz"
pytestmark = pytest.mark.skipif(not SIG.exists(), reason="VDO4 signals not available")


@pytest.fixture(scope="module")
def result():
    truth = json.loads((ROOT / "configs" / "vdo4_truth.json").read_text(encoding="utf-8"))
    return E.score(E.count(SIG, ROOT / "configs" / "stations_config.json"), truth)


def test_checked_windows_all_right(result):
    assert result["wrong_windows"] == [], result["wrong_windows"]


def test_marked_tosses(result):
    assert result["ok"] >= 86
    assert result["extra"] <= 0
    assert result["missed"] <= 1                 # T6 44.52: a shallow flick, not fixable without extras (2026-12-23)


def test_defaults_match_main():
    import sys
    argv, sys.argv = sys.argv, ["main.py"]
    try:
        a = vars(E.M.parse_args())
    finally:
        sys.argv = argv
    for k, v in E.DEFAULTS.items():
        assert a[k] == v, f"eval_counts.DEFAULTS[{k!r}]={v} but main.py default is {a[k]}"
