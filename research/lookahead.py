"""How well do later routers guess their experts from an earlier layer's state?"""
import sys, glob
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine
e = Engine("../models/Qwen3-Coder-Next-4bit", 5, packed="../models/Qwen3-Coder-Next-3bit.experts")
D = {}
for f in glob.glob("../traces/batch_*.npz"):
    d = np.load(f)
    for s, i in enumerate(d["ids"]): D[int(i)] = (d[f"prompt_{i}"], d["out"][s])
L = e.model.model.layers; keep = []
for l in L:  # remember the state in front of every MoE block
    n = l.post_attention_layernorm
    class W:
        def __init__(s, n): s.n = n
        def __call__(s, h): keep.append(h); return s.n(h)
    l["post_attention_layernorm"] = W(n) if False else n
norms = [l.post_attention_layernorm for l in L]
class Rec(type(norms[0])):
    def __call__(s, h): keep.append(h); return super().__call__(h)
for n in norms: n.__class__ = Rec
def top(li, h, k):
    g = L[li].mlp.gate(super(Rec, norms[li]).__call__(h)); return mx.argpartition(g, kth=-k, axis=-1)[..., -k:]
dist = (1, 2, 4, 6, 8, 12, 16)
hit = {(d, k): [] for d in dist for k in (6, 10, 16, 24)}; new = {(d, k): [] for d in dist for k in (6, 10, 16, 24)}; prev = []
for i in (1, 17, 30, 9):
    p, o = D[i]; c = e.model.make_cache(); e.exact(p, c); keep.clear(); mx.eval(e.exact(o[:128], c)); H = keep[:48]
    for li in range(16, 48, 3):
        true = np.array(top(li, H[li], 6)[0]); T = len(true)
        fresh = np.array([[x not in true[max(0, t-48):t] for x in true[t]] for t in range(T)]); fresh[:32] = False
        prev.append(np.mean([np.isin(true[t], true[t-1]).mean() for t in range(1, T)]))
        for d in dist:
            for k in (6, 10, 16, 24):
                g = np.array(top(li, H[li - d], k)[0]); ok = (true[:, :, None] == g[:, None, :]).any(-1)
                hit[d, k].append(ok.mean());
                if fresh.any(): new[d, k].append(ok[fresh].mean())
print("same as previous token:", f"{np.mean(prev):.0%}")
print("layers ahead | top-6 found in guess of 6, 10, 16, 24 | of those not used in the last 48 tokens")
for d in dist: print(f"{d:12} | " + " ".join(f"{np.mean(hit[d,k]):5.0%}" for k in (6,10,16,24)) + "   | " + " ".join(f"{np.mean(new[d,k]):5.0%}" for k in (6,10,16,24)))
