"""Does compiling each layer cut the time spent submitting work?"""
import sys, time
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine
from mlx_lm.models.cache import ArraysCache
e = Engine("../models/Qwen3-Coder-Next-4bit", 5, packed="../models/Qwen3-Coder-Next-3bit.experts")
c = e.model.make_cache(); e.exact(list(range(100, 164)), c); L = e.model.model.layers; table = mx.array(e.table)
def moe(layer, x, row):
    g = mx.softmax(layer.mlp.gate(x), axis=-1, precise=True); ids = mx.argpartition(g, kth=-10, axis=-1)[..., -10:]
    p = mx.take_along_axis(g, ids, axis=-1); slot = row[ids]; w = p * (slot > 0) / p.sum(-1, keepdims=True)
    y = e.multiply(mx.expand_dims(x, (-2, -3)), e.slots, slot).squeeze(-2)
    return (y * w[..., None].astype(x.dtype)).sum(-2) + mx.sigmoid(layer.mlp.shared_expert_gate(x)) * layer.mlp.shared_expert(x), ids[0], p[0].astype(mx.float32), slot[0]
def linear(layer, h, a, b, row):
    k = ArraysCache(2); k.cache = [a, b]; h = h + layer.linear_attn(layer.input_layernorm(h), None, k)
    y, *r = moe(layer, layer.post_attention_layernorm(h), row); return (h + y, *k.cache, *r)
def tail(layer, h, row):
    y, *r = moe(layer, layer.post_attention_layernorm(h), row); return (h + y, *r)
from functools import partial
def run(comp, B, n=25):
    wrap = mx.compile if comp else (lambda f: f)
    fs = [wrap(partial(linear if l.is_linear else tail, l)) for l in L]; cs = e.model.make_cache()
    for a, b in zip(cs, c): a.state = b.state
    h0 = mx.random.normal((1, B, 2048)).astype(mx.bfloat16); wall = cpu = sub = 0
    for r in range(n):
        t, u = time.perf_counter(), time.thread_time(); h = h0; outs = []
        for li, l in enumerate(L):
            if l.is_linear: h, cs[li].cache[0], cs[li].cache[1], *o = fs[li](h, *cs[li].cache, table[li])
            else:
                h = h + l.self_attn(l.input_layernorm(h), "causal" if B > 1 else None, cs[li]); h, *o = fs[li](h, table[li])
            outs += o
            if li % 4 == 3: mx.async_eval(h, cs[li].state)
        s = time.perf_counter(); mx.eval(h, outs, [x.state for x in cs]); z = time.perf_counter()
        if r > 4: wall += z - t; cpu += time.thread_time() - u; sub += s - t
        if r > 4 and B > 1: cs[3].offset = cs[3].offset
    k = n - 5; print(f"{'compiled' if comp else 'plain':<9} B={B}: {1e3*wall/k:5.1f} ms, submitting {1e3*sub/k:5.1f}, CPU busy {1e3*cpu/k:5.1f}", flush=True)
for B in (1, 2, 4): run(False, B); run(True, B)
run(False, 1); run(True, 1)
