"""GPU time and graph-building time of each block type, for blocks of 1, 4 and 8 tokens."""
import sys, time
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine
e = Engine("../models/Qwen3-Coder-Next-4bit", 5, packed="../models/Qwen3-Coder-Next-3bit.experts")
c = e.model.make_cache(); e.exact(list(range(100, 164)), c); L = e.model.model.layers
lin = [l for l in L if l.is_linear]; ful = [(i, l) for i, l in enumerate(L) if not l.is_linear]
rng = np.random.default_rng(0)
def slots(B, k=10): return [mx.array(rng.integers(1, 2000, (1, B, k)).astype(np.uint32)) for _ in range(48)]
def t(name, B, f):
    x = mx.random.normal((1, B, 2048)).astype(mx.bfloat16); mx.eval(x); b = g = 0
    for r in range(6):
        a = time.perf_counter(); y = f(x); m = time.perf_counter(); mx.eval(y); z = time.perf_counter()
        if r: b += m - a; g += z - m
    print(f"{name:<26} B={B}: build {1e3*b/5:5.1f}  encode+GPU {1e3*g/5:5.1f} ms", flush=True)
def chain(fs):
    def f(x):
        for h in fs: x = x + h(x)
        return x
    return f
for B in (1, 4, 8):
    S = slots(B)
    t("36 linear attention", B, chain([(lambda x, l=l: l.linear_attn(x, None, _c(l))) for l in lin])) if False else None
    ci = {id(l): c[i] for i, l in enumerate(L)}
    t("36 linear attention", B, chain([lambda x, l=l: l.linear_attn(l.input_layernorm(x), None, ci[id(l)]) for l in lin]))
    t("12 full attention", B, chain([lambda x, l=l: l.self_attn(l.input_layernorm(x), "causal" if B > 1 else None, ci[id(l)]) for _, l in ful]))
    t("48 routers", B, chain([lambda x, l=l: mx.take_along_axis(p := mx.softmax(l.mlp.gate(x), -1, precise=True), mx.argpartition(p, kth=-10, axis=-1)[..., -10:], -1).sum(-1, keepdims=True).astype(x.dtype) for l in L]))
    t("48 shared experts", B, chain([lambda x, l=l: mx.sigmoid(l.mlp.shared_expert_gate(x)) * l.mlp.shared_expert(x) for l in L]))
    t("48x10 experts", B, chain([lambda x, s=s: e.multiply(mx.expand_dims(x, (-2, -3)), e.slots, s).squeeze(-2).sum(-2) for s in S]))
