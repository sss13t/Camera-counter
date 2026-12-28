"""Who is standing at which station, and how much each PERSON (not station) has produced.

Pure logic, no video or models, so it can be tested with made-up events (see test_roster.py).
A person is identified by the cap number; when none can be read, by the station id (e.g. "T1").
"""
from collections import Counter, deque

NEVER = -1e9


class Roster:
    ABSENT_S = 5.0        # nobody seen for this long -> the station is empty
    DENSE = .4            # share of the last second a person must be visible (ignores passers-by / flicker)
    FAST_S = 1.0          # OCR retry interval while the identity is uncertain
    FAST_TRIES = 5

    def __init__(self, station_ids, config_ids, fps, ocr_every=10., has_ocr=True):
        n = len(station_ids)
        self.ids, self.fps, self.every, self.has_ocr = list(station_ids), fps, ocr_every, has_ocr
        # history per station: [start time, person, source]
        self.seg = [[[NEVER, c or s, "config" if c else "none"]] for s, c in zip(station_ids, config_ids)]
        self.confirmed = [False] * n              # current person was read by OCR
        self.pend = [None] * n                    # (other id, first time read, number of reads)
        self.present = [False] * n
        self.ever = [False] * n
        self.last_seen = [NEVER] * n
        self.window = [deque(maxlen=max(1, round(fps))) for _ in range(n)]
        self.next_ocr = [NEVER] * n
        self.fast_left = [self.FAST_TRIES] * n
        self.reads = Counter()
        self.version = 0                          # bumped whenever history is rewritten

    # ---- presence
    def see(self, t, visible):
        for k, v in enumerate(visible):
            self.window[k].append(bool(v))
            if sum(self.window[k]) >= self.DENSE * self.window[k].maxlen:
                self.last_seen[k] = t
            now = t - self.last_seen[k] <= self.ABSENT_S
            if now and not self.present[k]:
                self._arrive(k, t)
            self.present[k] = now

    def _arrive(self, k, t):
        self.next_ocr[k], self.fast_left[k] = t, self.FAST_TRIES
        if self.ever[k] and self.has_ocr and self.person(k) != self.ids[k]:
            self._new_segment(k, t, self.ids[k], "none")     # could be anyone until the cap is read
        self.ever[k] = True

    # ---- identity
    def person(self, k):
        return self.seg[k][-1][1]

    def person_at(self, k, t):
        for start, who, _ in reversed(self.seg[k]):
            if start <= t:
                return who
        return self.seg[k][0][1]

    def ocr_due(self, k, t):
        if not self.present[k] or t < self.next_ocr[k]:
            return False
        uncertain = not self.confirmed[k] or self.pend[k]
        if uncertain and self.fast_left[k] > 0:
            self.fast_left[k] -= 1
            self.next_ocr[k] = t + self.FAST_S
        else:
            self.next_ocr[k] = t + self.every
        return True

    def read(self, t, k, cid):
        """One successful OCR reading of the cap at station k."""
        self.reads[cid] += 1
        if cid == self.person(k):
            self.confirmed[k], self.pend[k], self.seg[k][-1][2] = True, None, "ocr"
            return
        p = self.pend[k]
        if p and p[0] == cid:
            p = (cid, p[1], p[2] + 1)
        else:
            p = (cid, t, 1)
            self.fast_left[k] = self.FAST_TRIES
            self.next_ocr[k] = min(self.next_ocr[k], t + self.FAST_S)
        self.pend[k] = p
        holders = [h for h in range(len(self.ids)) if h != k and self.present[h] and self.person(h) == cid]
        came_back = len(self.seg[k]) > 1 and not self.confirmed[k] and self.seg[k][-2][1] == cid and not holders
        if p[2] < 2 and not came_back:
            return                                # one odd reading must not move anybody's count
        if any(self.confirmed[h] and not self.pend[h] for h in holders):
            return                                # that person is verifiably standing somewhere else
        # Never confirmed -> the label was wrong all along. Otherwise the change happened by the first new reading.
        start = p[1] if self.confirmed[k] else self.seg[k][-1][0]
        for h in holders:
            pend = self.pend[h]
            self._new_segment(h, start if self.confirmed[h] else self.seg[h][-1][0], self.ids[h], "none")
            self.pend[h] = pend
        self._new_segment(k, start, cid, "ocr")
        self.confirmed[k] = True

    def _new_segment(self, k, start, who, source):
        s = self.seg[k]
        while len(s) > 1 and s[-1][0] >= start:
            s.pop()
        if s[-1][0] >= start:
            s[-1] = [start, who, source]
        else:
            s.append([start, who, source])
        self.confirmed[k], self.pend[k] = False, None
        self.fast_left[k] = self.FAST_TRIES
        self.version += 1

    def source(self, who):
        found = {src for s in self.seg for _, p, src in s if p == who}
        return next((x for x in ("ocr", "config") if x in found), "none")


class Ledger:
    """Counts and cycle times per person, rebuilt whenever the roster rewrites history."""

    def __init__(self, roster, min_cycle, max_cycle, workday_s):
        self.r, self.lo, self.hi, self.day = roster, min_cycle, max_cycle, workday_s
        self.tosses = []                          # (time, station index)
        self._reset()

    def _reset(self):
        self.version, self.done = self.r.version, 0
        self.rows = []                            # per toss: (person, cycle or None, valid)
        self.count, self.last = Counter(), {}
        self.cyc_sum, self.cyc_n = Counter(), Counter()

    def add(self, t, k):
        self.tosses.append((t, k))

    def refresh(self):
        if self.version != self.r.version:
            self._reset()
        for t, k in self.tosses[self.done:]:
            who = self.r.person_at(k, t)
            cyc = t - self.last[who] if who in self.last else None
            ok = cyc is not None and self.lo <= cyc <= self.hi
            if ok:
                self.cyc_sum[who] += cyc
                self.cyc_n[who] += 1
            self.count[who] += 1
            self.last[who] = t
            self.rows.append((who, cyc, ok))
        self.done = len(self.tosses)

    def stats(self, who):
        """count, s/pc, pcs/s, pcs per workday (None until there is a valid cycle)."""
        self.refresh()
        if not self.cyc_n[who]:
            return self.count[who], None, None, None
        m = self.cyc_sum[who] / self.cyc_n[who]
        return self.count[who], m, 1 / m, self.day / m

    def people(self):
        """[(person, [stations in time order])] for everyone who was present or has a count."""
        self.refresh()
        at = {}
        for k, segs in enumerate(self.r.seg):
            for n, (start, who, _) in enumerate(segs):
                if self.r.ever[k] and (who != self.r.ids[k] or n == len(segs) - 1 or self.count[who]):
                    at.setdefault(who, []).append((start, k))
        out = []
        for who, places in at.items():
            names = []
            for _, k in sorted(places):
                if not names or names[-1] != self.r.ids[k]:
                    names.append(self.r.ids[k])
            if who in self.r.ids and not self.count[who] and self.r.person(self.r.ids.index(who)) != who:
                continue
            out.append((min(places)[1], who, names))
        return [(who, names) for _, who, names in sorted(out)]
