"""Fast-path speed with a fixed set of experts in RAM, alone and while the SSD loads others.

Router, attention, shared experts and the resident experts are real; picks that are not
resident get weight 0 (the GPU still does their multiplication, so this is not flattered).
It measures the GPU ceiling of plain one-token-at-a-time decoding. No fetching of top
picks, no audit and no drafting yet, so the text is only a rough guide to quality.
"""
import argparse, glob, itertools, threading, time
from concurrent.futures import ThreadPoolExecutor
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx_lm.models.activations import swiglu
from transformers import AutoTokenizer
import engine

a = argparse.ArgumentParser()
a.add_argument("--model", default="../models/Qwen3-Coder-Next-4bit")
a.add_argument("--slots", type=int, default=72, help="resident experts per layer")
a.add_argument("--active", default="10,6")
a.add_argument("--prompt", type=int, default=0)
a.add_argument("--tokens", type=int, default=128)
a.add_argument("--loads", type=float, default=53, help="experts read per token in the paced test")
a.add_argument("--read-mb", type=float, default=1.38, help="MB per expert in the paced test (3-bit size)")
a = a.parse_args()

mx.set_cache_limit(int(3e8))
model, store, cfg = engine.load(a.model, 0.01)
L, E, K = cfg["num_hidden_layers"], cfg["num_experts"], cfg["num_experts_per_tok"]
bits, group = cfg["quantization"]["bits"], cfg["quantization"]["group_size"]
for f in glob.glob("../traces/batch_*.npz"):
    d = np.load(f)
    if a.prompt in d["ids"]:
        s = list(d["ids"]).index(a.prompt)
        ids, ref, top = d[f"prompt_{a.prompt}"], d["out"][s], d[f"top_{a.prompt}"]


class FastMoE(nn.Module):
    k = K

    def __init__(self, old, layer):
        super().__init__()
        self.gate, self.shared_expert, self.shared_expert_gate = old.gate, old.shared_expert, old.shared_expert_gate
        use = np.bincount(top[:, layer].astype(np.int64).ravel(), minlength=E)
        keep = np.sort(np.argsort(-use, kind="stable")[:a.slots])
        table, here = np.zeros(E, np.uint32), np.zeros(E, np.float32)
        table[keep], here[keep] = np.arange(a.slots), 1
        self._table, self._here = mx.array(table), mx.array(here)
        self._w = store.get(layer, keep)
        store.lru.clear()
        mx.eval(self._table, self._here, list(self._w.values()))

    def __call__(self, x):
        g = mx.softmax(self.gate(x), axis=-1, precise=True)
        top10 = mx.argpartition(g, kth=-K, axis=-1)[..., -K:]
        total = mx.take_along_axis(g, top10, -1).sum(-1, keepdims=True)
        inds = top10 if self.k == K else mx.argpartition(g, kth=-self.k, axis=-1)[..., -self.k:]
        w = mx.take_along_axis(g, inds, -1) * self._here[inds] / total
        idx = self._table[inds]

        def apply(v, p):
            return mx.gather_qmm(v, self._w[p, "weight"], self._w[p, "scales"], self._w[p, "biases"],
                                 rhs_indices=idx, transpose=True, group_size=group, bits=bits)
        v = mx.expand_dims(x, (-2, -3))
        y = apply(swiglu(apply(v, "gate_proj"), apply(v, "up_proj")), "down_proj").squeeze(-2)
        y = (y * w[..., None].astype(x.dtype)).sum(-2)
        return y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


for li, layer in enumerate(model.model.layers):
    layer.mlp = FastMoE(layer.mlp, li)
print(f"in GPU memory: {mx.get_active_memory()/1e9:.2f} GB, {a.slots} of {E} experts per layer", flush=True)


class Loader:
    """Reads random experts in the background; rate in experts/s, None = flat out."""
    def __init__(self, rate=None, workers=8):
        self.rate, self.n, self.on, self.late = rate, 0, True, 0.0
        self.rng, self.lock, self.t0 = np.random.default_rng(0), threading.Lock(), time.perf_counter()
        self.pool = [threading.Thread(target=self.work, daemon=True) for _ in range(workers)]
        self.ticket = itertools.count()
        for t in self.pool: t.start()

    def work(self):
        while self.on:
            with self.lock:
                i, key = next(self.ticket), (int(self.rng.integers(L)), int(self.rng.integers(E)))
            if self.rate:
                wait = self.t0 + i / self.rate - time.perf_counter()
                if wait > 0: time.sleep(wait)
            store._read(key)
            with self.lock: self.n += 1

    def stop(self):
        dt = time.perf_counter() - self.t0
        gbs = self.n * store.expert_bytes / dt / 1e9
        self.on = False
        for t in self.pool: t.join()
        return gbs


def generate(k):
    FastMoE.k = k
    caches = model.make_cache()
    y = mx.argmax(model(mx.array(ids)[None], cache=caches)[:, -1], -1)
    mx.eval(y)
    def step(y): return mx.argmax(model(y[None], cache=caches)[:, -1], -1)
    out = []
    for _ in range(8): y = step(y); mx.eval(y); out.append(y.item())  # warm-up
    nxt = step(y); mx.async_eval(nxt)
    times, t = [], time.perf_counter()
    for _ in range(a.tokens):
        y, nxt = nxt, step(nxt)
        mx.async_eval(nxt)
        out.append(y.item())
        now = time.perf_counter(); times.append(now - t); t = now
    return 1 / np.mean(times), np.percentile(times, 95) * 1e3, out


tok = AutoTokenizer.from_pretrained(a.model)
l = Loader(); time.sleep(4); print(f"SSD alone, flat out: {l.stop():.1f} GB/s", flush=True)
print(f"{'active':>6} {'SSD load':>22} {'tok/s':>7} {'p95 ms':>7} {'SSD GB/s':>8}")
for k in map(int, a.active.split(",")):
    base = generate(k)
    print(f"{k:6} {'none':>22} {base[0]:7.1f} {base[1]:7.1f}", flush=True)
    for name, mb in ((f"{a.loads:.0f} experts/token", a.loads * a.read_mb), ("flat out", None)):
        l = Loader(None if mb is None else mb * base[0] / (store.expert_bytes / 1e6))
        r = generate(k); gbs = l.stop()
        need = "" if mb is None else f"  needs {mb * base[0] / 1e3:.1f}"
        print(f"{k:6} {name:>22} {r[0]:7.1f} {r[1]:7.1f} {gbs:8.1f}{need}", flush=True)
    again = generate(k)
    print(f"{k:6} {'none (repeat)':>22} {again[0]:7.1f} {again[1]:7.1f}", flush=True)
    print("   text:", repr(tok.decode(base[2])[:220]), flush=True)
print(f"peak GPU memory {mx.get_peak_memory()/1e9:.2f} GB")
