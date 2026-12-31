"""How many tokens in a row does the DFlash draft model guess right on the engine's own answers?"""
import sys, json, time
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine
from metos.draft import Drafter
e = Engine("../models/Qwen3-Coder-Next-4bit", 5, packed="../models/Qwen3-Coder-Next-3bit.experts")
ANS = json.load(open("../traces/table.json"))["default"]; hidden = {}
D0 = Drafter("../models/Qwen3-Coder-Next-DFlash", bits=None); e.taps = D0.taps
embed, head = e.model.model.embed_tokens, e.model.lm_head
for i, (ids, out) in ANS.items():
    c = e.model.make_cache(); seq = ids + out[:-1]; parts = []
    for k in range(0, len(seq), 256): e.exact(seq[k:k+256], c); parts.append(mx.concatenate(e.tapped, -1)); mx.eval(parts)
    hidden[i] = mx.concatenate(parts)
for bits in (None, 8, 4):
    d = D0 if bits is None else Drafter("../models/Qwen3-Coder-Next-DFlash", bits=bits); runs, conf, t = [], [], 0
    for i, (ids, out) in ANS.items():
        d.reset(); d.read(hidden[i][:len(ids)])
        for t0 in range(0, len(out) - 1):
            s = time.perf_counter(); g, p = d.guess(out[t0], embed, head, 7); mx.eval(g, p, d._context); t += time.perf_counter() - s
            want = out[t0 + 1:t0 + 8]; ok = [x == y for x, y in zip(g.tolist(), want)]
            runs.append(next((k for k, x in enumerate(ok) if not x), len(ok))); conf.append((np.exp(np.array(p)[0]), bool(ok[0])))
            d.read(hidden[i][len(ids) + t0:len(ids) + t0 + 1])
    r = np.array(runs); cf = np.array(conf, float)
    print(bits, f"{1000*t/len(r):.1f} ms per guess |", "right in a row, at most n:", {n: round(float(np.minimum(r, n).mean()), 2) for n in (1, 2, 3, 5, 7)}, "| sure>0.8:", f"{np.mean(cf[:,0]>.8):.0%} of guesses, {cf[cf[:,0]>.8,1].mean():.0%} right", flush=True)
