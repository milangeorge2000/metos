"""How far is the full 3-bit model from the recorded 4-bit answers? (No skipping at all.)"""
import sys, glob
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine
e = Engine("../models/Qwen3-Coder-Next-4bit", 4, packed="../models/Qwen3-Coder-Next-3bit.experts" if sys.argv[1] == "3" else None)
D = {}
for f in glob.glob("../traces/batch_*.npz"):
    d = np.load(f)
    for s, i in enumerate(d["ids"]): D[int(i)] = (d[f"prompt_{i}"], d["out"][s])
ok = bad = n = 0
for i in map(int, sys.argv[2].split(",")):
    p, o = D[i]; c = e.model.make_cache(); e.exact(p, c); lg = e.exact(o[:95], c).astype(mx.float32)
    q = np.array(mx.exp(mx.take_along_axis(lg, mx.array(o[1:96])[:, None], -1)[:, 0] - lg.max(-1))); ok += (q > .999).sum(); bad += (q < .3).sum(); n += len(q)
print(f"full {sys.argv[1]}-bit model: same {ok/n:.1%}, serious {bad/n:.1%} of {n}")
