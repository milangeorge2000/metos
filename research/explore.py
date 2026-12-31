"""Light follow-ups on the recorded routes at 20% RAM: must-fetch depth, bursts, audit window."""
import glob, numpy as np
from residency import Residency
L, E, MB, GBS = 48, 512, 1.38, 6.9
off = np.arange(L)[:, None] * E
runs = []
for f in sorted(glob.glob("../traces/batch_*.npz")):
    d = np.load(f)
    runs += [(int(n), d[f"top_{i}"], d[f"p_{i}"].astype(np.float32)) for i, n in zip(d["ids"], d["prompt_len"])]
def count(t): return np.bincount((t.astype(np.int64) + off).ravel(), minlength=L * E).reshape(L, E)
w = np.concatenate([p[n:] / p[n:].sum(-1, keepdims=True) for n, _, p in runs])
print("share of router weight in top 1..10:", np.round(w.mean((0, 1)).cumsum(), 3))
print(f"{'must':>4} {'window':>6} {'fetch':>6} {'audit':>6} {'total ms':>8} {'fetch p50/p90/p99':>18} {'weight kept':>11} {'worst layer':>11} {'<20ms tokens':>12}")
for must, win in [(2, 64), (3, 64), (4, 64), (5, 64), (6, 64), (8, 64), (10, 64), (4, 128), (6, 128)]:
    fetch, aud, kept, ok = [], 0, [], 0
    for n, top, p in runs:
        r = Residency(L, E, int(.2 * L * E), "ema", count(top[:n]), must=must)
        T = len(top) - n; prev = 0
        for t in range(T):
            used = r.step(top[n + t])
            q = p[n + t]; kept.append((q * used).sum(-1) / q.sum(-1))
            fetch.append(r.fetched - prev); prev = r.fetched
            if t % win == win - 1 or t == T - 1: r.audit()
        aud += r.audited
    fetch, kept = np.array(fetch), np.array(kept)
    a = aud / len(fetch)
    print(f"{must:4} {win:6} {fetch.mean():6.1f} {a:6.1f} {(fetch.mean()+a)*MB/GBS:8.2f} "
          f"{'/'.join(str(int(x)) for x in np.percentile(fetch,[50,90,99])):>18} {kept.mean():11.1%} {kept.min(1).mean():11.1%} {((fetch+a)*MB/GBS<20).mean():12.1%}")
