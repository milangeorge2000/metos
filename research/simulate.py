"""Replay recorded routes: hit rates and SSD reads per token for each residency rule."""
import argparse, glob
import numpy as np
from prompts import PROMPTS
from residency import Residency

a = argparse.ArgumentParser()
a.add_argument("--traces", default="../traces/batch_*.npz")
a.add_argument("--window", type=int, default=64)
a.add_argument("--draft", type=int, default=16)
a = a.parse_args()
E_, MB3 = 512, 1.38  # MB per 3-bit expert (3/4 of the 4-bit weights plus scales)

runs = {}
for f in sorted(glob.glob(a.traces)):
    d = np.load(f)
    for i, n in zip(d["ids"], d["prompt_len"]):
        runs[int(i)] = (int(n), d[f"top_{i}"])
L = next(iter(runs.values()))[1].shape[1]
off = np.arange(L)[:, None] * E_
def count(top): return np.bincount((top.astype(np.int64) + off).ravel(), minlength=L * E_).reshape(L, E_)
use = {i: count(t[n:]) for i, (n, t) in runs.items()}
total = sum(use.values())
print(f"{len(runs)} prompts, {sum(len(t) - n for n, t in runs.values())} generated tokens")

for w in (16, 64, 256):
    u = [(count(t[s:s + w]) > 0).mean() for n, t in runs.values() for s in range(n, len(t) - w + 1, w)]
    if u: print(f"distinct experts used in {w} tokens: {np.mean(u):.1%} of the model")

print(f"\n{'RAM share':>9} {'rule':>7} {'top-6 hit':>9} {'all-10 hit':>10} {'fetch/tok':>9} {'audit/tok':>9} {'SSD ms/tok':>10}  worst group top-6")
for share in (0.15, 0.20, 0.25, 0.30):
    for rule in ("static", "lru", "ema", "draft"):
        rows = []
        for i, (n, top) in runs.items():
            start = total - use[i] if rule == "static" else count(top[:n])
            r = Residency(L, E_, int(share * L * E_), rule, start)
            T = len(top) - n
            for t in range(T):
                r.step(top[n + t], top[n + t + 1:n + t + 1 + a.draft])
                if t % a.window == a.window - 1 or t == T - 1:
                    r.audit()
            rows.append((r.hit_must / T, r.hit_all / T, r.fetched / T, r.audited / T))
        m = np.mean(rows, 0)
        groups = {}
        for i, x in zip(runs, rows): groups.setdefault(PROMPTS[i][0], []).append(x[0])
        g = min(groups, key=lambda k: np.mean(groups[k]))
        print(f"{share:9.0%} {rule:>7} {m[0]:9.1%} {m[1]:10.1%} {m[2]:9.1f} {m[3]:9.1f} {(m[2]+m[3])*MB3/6.9:10.2f}  {np.mean(groups[g]):.1%} ({g})")
