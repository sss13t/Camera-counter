"""Made-up shift events for roster.py:  python -m pytest -q test_roster.py"""
from roster import Ledger, Roster

FPS = 10


class Sim:
    """caps(t) -> {station: cap number, "?" = person with unreadable cap}; a missing station is empty."""

    def __init__(self, caps, end, cfg=("111", "222", ""), misread=None, has_ocr=True, toss_every=2.0):
        ids = ["A", "B", "C"]
        self.r = Roster(ids, cfg, FPS, has_ocr=has_ocr)
        self.l = Ledger(self.r, 1, 15, 28800)
        self.truth, self.shown = {}, []
        for i in range(round(end * FPS)):
            t = i / FPS
            now = caps(t)
            self.r.see(t, [s in now for s in ids])
            for k, s in enumerate(ids):
                if has_ocr and self.r.ocr_due(k, t):
                    cid = (misread or (lambda t, s: None))(t, s) or now.get(s, "?")
                    if cid != "?":
                        self.r.read(t, k, cid)
                if s in now and i % round(toss_every * FPS) == 5:
                    self.l.add(t, k)
                    who = now[s] if now[s] != "?" else s
                    self.truth[who] = self.truth.get(who, 0) + 1
            self.shown.append(list(self.r.present))
        self.l.refresh()

    def counts(self):
        return {k: v for k, v in self.l.count.items() if v}


def test_steady():
    s = Sim(lambda t: {"A": "111", "B": "222", "C": "?"}, 60)
    assert s.counts() == s.truth == {"111": 30, "222": 30, "C": 30}
    assert s.r.source("111") == "ocr" and s.r.source("C") == "none"


def test_box_hides_and_returns_and_same_person_continues():
    s = Sim(lambda t: {"A": "111"} if t < 20 or t >= 40 else {}, 60)
    assert s.shown[195][0] and not s.shown[300][0] and s.shown[450][0]
    assert s.counts() == s.truth                       # one person, one total
    assert not any(row[1] or row[2] for row in s.shown)
    assert [p for p, _ in s.l.people()] == ["111"]     # empty stations are not reported


def test_brief_dropout_keeps_box():
    s = Sim(lambda t: {} if 20 <= t < 23 else {"A": "111"}, 40)
    assert all(row[0] for row in s.shown[10:]) and len(s.r.seg[0]) == 1


def test_passer_by_does_not_open_box():
    s = Sim(lambda t: {"C": "?"} if 10 <= t < 10.3 else {}, 20)
    assert not any(row[2] for row in s.shown)


def test_replacement_after_gap():
    s = Sim(lambda t: {"A": "111"} if t < 30 else {} if t < 40 else {"A": "333"}, 80)
    assert s.counts() == s.truth


def test_replacement_without_gap_is_off_by_at_most_one_ocr_round():
    s = Sim(lambda t: {"A": "111" if t < 33 else "333"}, 80)
    assert sum(s.counts().values()) == sum(s.truth.values())
    assert abs(s.counts()["333"] - s.truth["333"]) <= 5     # 10 s round / 2 s per toss


def test_moves_station_total_follows():
    s = Sim(lambda t: {"A": "111"} if t < 30 else {} if t < 36 else {"C": "111"}, 80)
    assert s.counts() == s.truth and len(s.truth) == 1
    assert s.l.people() == [("111", ["A", "C"])]


def test_two_people_swap():
    s = Sim(lambda t: {"A": "111", "B": "222"} if t < 30 else {} if t < 36 else {"A": "222", "B": "111"}, 90)
    assert s.counts() == s.truth


def test_two_people_swap_without_gap():
    s = Sim(lambda t: {"A": "111", "B": "222"} if t < 30 else {"A": "222", "B": "111"}, 90)
    assert s.r.person(0) == "222" and s.r.person(1) == "111"
    assert sum(s.counts().values()) == sum(s.truth.values())


def test_single_misread_changes_nothing():
    s = Sim(lambda t: {"A": "111", "B": "222"}, 60, misread=lambda t, k: "777" if k == "A" and 20 <= t < 20.9 else None)
    assert s.counts() == s.truth


def test_repeated_misread_as_someone_present_is_ignored():
    s = Sim(lambda t: {"A": "111", "B": "222"}, 60, misread=lambda t, k: "222" if k == "A" and 20 <= t < 28 else None)
    assert s.counts() == s.truth


def test_wrong_config_is_corrected_from_the_start():
    s = Sim(lambda t: {"A": "999", "B": "222"}, 60)
    assert s.counts() == s.truth and "111" not in s.counts()


def test_unreadable_replacement_is_not_credited_to_the_old_worker():
    s = Sim(lambda t: {"A": "111"} if t < 30 else {} if t < 40 else {"A": "?"}, 80)
    assert s.counts() == s.truth


def test_without_ocr_config_ids_stay():
    s = Sim(lambda t: {"A": "111"} if t < 20 or t >= 40 else {}, 60, has_ocr=False)
    assert s.counts() == s.truth
