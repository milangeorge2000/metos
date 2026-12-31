"""How often would skipping absent experts force a rewind?

Replays recorded text through the real model. Each variant skips picks that would not
be in RAM, and is compared with the exact model on the same tokens. Every `window`
tokens the variants restart from the exact state, as they would after an audit.

strict error: the variant's top token differs from the exact model's.
bad error:    ...and the exact model gives that token < 0.3x its own favourite's probability.
"""
import argparse, glob, json, time
import mlx.core as mx, numpy as np
import engine
from prompts import PROMPTS
from residency import Residency

a = argparse.ArgumentParser()
a.add_argument("--model", default="../models/Qwen3-Coder-Next-4bit")
a.add_argument("--traces", default="../traces/batch_*.npz")
a.add_argument("--prompts", type=int, default=8)
a.add_argument("--tokens", type=int, default=128)
a.add_argument("--window", type=int, default=64)
a.add_argument("--share", type=float, default=0.20, help="share of all experts in RAM")
a.add_argument("--rule", default="ema")
a.add_argument("--must", default="4,6,8,6n", help="top picks always fetched; n = keep the original weights")
a.add_argument("--skip", default="", help="JSON result whose prompts are left out")
a.add_argument("--cache-gb", type=float, default=2.5)
a.add_argument("--out", default="../traces/rewind.json")
a = a.parse_args()

mx.set_cache_limit(int(3e8))
model, store, cfg = engine.load(a.model, a.cache_gb)
L, E, K = cfg["num_hidden_layers"], cfg["num_experts"], cfg["num_experts_per_tok"]

data = {}
for f in sorted(glob.glob(a.traces)):
    d = np.load(f)
    for s, i in enumerate(d["ids"]):
        data[int(i)] = (d[f"prompt_{i}"], d["out"][s], d[f"top_{i}"][:d["prompt_len"][s]])
groups = {}
seen = set(json.load(open(a.skip))["prompts"]) if a.skip else set()
for i in sorted(set(data) - seen):
    groups.setdefault(PROMPTS[i][0], []).append(i)
pick = []
while len(pick) < min(a.prompts, len(set(data) - seen)):  # round-robin over topics
    for g in groups.values():
        if g and len(pick) < a.prompts:
            pick.append(g.pop(0))

variants = [("exact", None, True)] + [
    (f"top{m}", int(m.rstrip("n")), not m.endswith("n")) for m in a.must.split(",")]
V, S = len(variants), len(pick)


def clone(x):
    if isinstance(x, (list, tuple)):
        return type(x)(clone(y) for y in x)
    return mx.array(x) if isinstance(x, mx.array) else x  # offsets and empty slots pass through


def copy(caches):
    new = model.make_cache()
    for n, c in zip(new, caches):
        n.state = clone(c.state)
    mx.eval([n.state for n in new])
    return new


def start_counts(top):
    off = np.arange(L)[:, None] * E
    return np.bincount((top.astype(np.int64) + off).ravel(), minlength=L * E).reshape(L, E)


res = {(s, v): Residency(L, E, int(a.share * L * E), a.rule, start_counts(data[i][2]), must=variants[v][1])
       for s, i in enumerate(pick) for v in range(1, V)}
tops = np.zeros((S * V, L, K), np.int64)


def policy(layer, seq, p, top):
    s, v = divmod(seq, V)
    tops[seq, layer] = top[0]
    if v == 0:
        return None
    _, must, rescale = variants[v]
    keep = res[s, v].res[top + layer * E]
    keep[:, :must] = True
    w = np.take_along_axis(p, top, -1)
    full = w.sum(-1, keepdims=True)
    w = w * keep
    return top, w / (w.sum(-1, keepdims=True) if rescale else full)


plain = engine.Runner(model, store, cfg)
fast = engine.Runner(model, store, cfg, policy=policy)
exact = [model.make_cache() for _ in pick]
plain.forward([data[i][0] for i in pick], exact)
caches = [copy(exact[s]) for s in range(S) for _ in range(V)]

strict = np.zeros((S, V, a.tokens - 1), bool)
bad, kl = np.zeros_like(strict), np.zeros(strict.shape, np.float32)
c_strict, c_bad = np.zeros((S, a.tokens - 1), bool), np.zeros((S, a.tokens - 1), bool)


def judge(ref, other):
    """ref, other: (n, vocab) logits. Returns strict, bad, KL(ref||other) per row."""
    lr = ref.astype(mx.float32) - mx.logsumexp(ref.astype(mx.float32), -1, keepdims=True)
    lo = other.astype(mx.float32) - mx.logsumexp(other.astype(mx.float32), -1, keepdims=True)
    t, best = mx.argmax(lo, -1), mx.argmax(lr, -1)
    ratio = mx.exp(mx.take_along_axis(lr, t[:, None], -1)[:, 0] - lr.max(-1))
    out = (t != best, (t != best) & (ratio < 0.3), (mx.exp(lr) * (lr - lo)).sum(-1))
    return [np.array(x) for x in out]


def report(n):
    print(f"\nafter {n} tokens x {S} prompts ({a.share:.0%} of experts in RAM, rule {a.rule})")
    print(f"{'variant':>14} {'strict':>7} {'bad':>7} {'tokens/bad':>10} {'mean KL':>8} {'top hit':>8} {'fetch/tok':>9} {'audit/tok':>9}")
    rows = {"audit re-check": (c_strict[:, :n], c_bad[:, :n], None, None)}
    for v in range(1, V):
        rows[variants[v][0]] = (strict[:, v, :n], bad[:, v, :n], kl[:, v, :n], [res[s, v] for s in range(S)])
    for name, (st, b, k, r) in rows.items():
        line = f"{name:>14} {st.mean():7.1%} {b.mean():7.1%} {1 / b.mean() if b.any() else float('inf'):10.0f}"
        if r:
            line += (f" {k.mean():8.4f} {np.mean([x.hit_must for x in r]) / n:8.1%}"
                     f" {np.mean([x.fetched for x in r]) / n:9.1f} {np.mean([x.audited for x in r]) / n:9.1f}")
        print(line, flush=True)


t0, hist, begin, n = time.time(), [[] for _ in pick], [copy(c) for c in exact], a.tokens - 1
for t in range(n):
    logits = fast.forward([data[i][1][t:t + 1] for i in pick for _ in range(V)], caches)
    for s in range(S):
        ref = logits[s * V]
        got = judge(mx.broadcast_to(ref, (V, ref.shape[-1])), mx.concatenate(logits[s * V:s * V + V]))
        strict[s, :, t], bad[s, :, t], kl[s, :, t] = got
        hist[s].append(ref)
        for v in range(1, V):
            res[s, v].step(tops[s * V + v])
    mx.eval(hist)
    if (t + 1) % a.window == 0 or t == n - 1:
        lo = t + 1 - len(hist[0])
        again = plain.forward([data[i][1][lo:t + 1] for i in pick], begin)  # the audit's bulk pass
        for s in range(S):
            c_strict[s, lo:t + 1], c_bad[s, lo:t + 1], _ = judge(mx.concatenate(hist[s]), again[s])
            for v in range(1, V):
                res[s, v].audit()
                caches[s * V + v] = copy(caches[s * V])
            begin[s] = copy(caches[s * V])
        hist = [[] for _ in pick]
        report(t + 1)
    elif t in (2, 15):
        print(f"token {t + 1}: {(time.time() - t0) / (t + 1):.1f} s/token", flush=True)

print("\nbad errors by prompt:")
for s, i in enumerate(pick):
    print(f"  {PROMPTS[i][0]:>7} " + "  ".join(f"{variants[v][0]} {bad[s, v].mean():.1%}" for v in range(1, V)))
json.dump({"prompts": pick, "args": vars(a), "variants": [v[0] for v in variants], "strict": strict.tolist(),
           "bad": bad.tolist(), "kl": kl.tolist(), "recheck_strict": c_strict.tolist(), "recheck_bad": c_bad.tolist()},
          open(a.out, "w"))
