"""Which experts are in RAM. Shared by the simulator and the rewind test."""
import numpy as np


class Residency:
    """rule: 'lru' (recent use), 'ema' (decayed use), 'draft' (ema + known upcoming use),
    'static' (fixed set, misses are read but never kept)."""

    def __init__(self, layers, experts, capacity, rule, start, must=6, half_life=32):
        self.shape, self.cap, self.rule, self.must = (layers, experts), capacity, rule, must
        self.decay = 0.5 ** (1 / half_life)
        self.score = start.astype(np.float64).ravel() / max(start.max(), 1)
        self.res = np.zeros(layers * experts, bool)
        self.res[np.argsort(-self.score, kind="stable")[:capacity]] = True
        self.owed = np.zeros(layers * experts, bool)
        self.offset = np.arange(layers)[:, None] * experts
        self.t = 1
        self.fetched = self.audited = self.hit_must = self.hit_all = 0

    def _trim(self, future=None):
        extra = int(self.res.sum()) - self.cap
        if extra > 0:
            s = self.score if future is None else self.score + 1e6 * future
            idx = np.flatnonzero(self.res)
            self.res[idx[np.argpartition(s[idx], extra - 1)[:extra]]] = False

    def step(self, top, future=None):
        """top: (layers, k) strongest first. Returns a mask of the picks that were used."""
        flat = top.astype(np.int64) + self.offset
        have = self.res[flat]
        self.hit_must += have[:, :self.must].mean()
        self.hit_all += have.mean()
        used = have.copy()
        used[:, :self.must] = True
        need = flat[:, :self.must][~have[:, :self.must]]
        self.fetched += len(need)
        self.owed[flat[~used]] = True
        self.t += 1
        if self.rule != "static":
            if self.rule == "lru":
                self.score[flat] = self.t
            else:
                self.score *= self.decay
                self.score[flat] += 1
            self.res[need] = True
            f = None
            if self.rule == "draft" and future is not None and len(future):
                f = np.zeros(self.res.size)
                f[(future.astype(np.int64) + self.offset)[:, :, :self.must]] = 1
            self._trim(f)
        return used

    def audit(self):
        """Read every owed expert that is still absent, once. Returns how many."""
        n = int((self.owed & ~self.res).sum())
        self.audited += n
        self.owed[:] = False
        return n
