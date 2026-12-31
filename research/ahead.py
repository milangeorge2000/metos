"""Speed and correctness of the look-ahead pass, using recorded answers as input."""
import sys, time, glob
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine, Stats
mem, bits, prompts = float(sys.argv[1]), sys.argv[2], [int(i) for i in sys.argv[3].split(",")]
e = Engine("../models/Qwen3-Coder-Next-4bit", mem, packed=f"../models/Qwen3-Coder-Next-{bits}bit.experts" if bits != "4" else None)
D = {}
for f in glob.glob("../traces/batch_*.npz"):
    d = np.load(f)
    for s, i in enumerate(d["ids"]): D[int(i)] = (d[f"prompt_{i}"], d["out"][s])
print(f"{e.resident_share:.1%} resident, {mx.get_active_memory()/1e9:.1f} GB", flush=True)
rest = float(sys.argv[4])
for spec in sys.argv[5:]:
    B, group, load, least = (f(x) for f, x in zip((int, int, int, float), spec.split(","))); time.sleep(rest)
    t = p = n = ok = bad = 0; miss = []; st = Stats()
    for i in prompts:
        prompt, out = D[i]; c = e.model.make_cache(); mx.eval(e.exact(prompt, c))
        for r, at in enumerate(range(0, min(len(out) - 1, 96) - B, B)):
            t0 = time.perf_counter(); lg, routes = e.forward(out[at:at + B], c, st, group, load, least); mx.eval(lg, routes, [x.state for x in c]); m = e.learn(routes, st)
            if r >= 4: t += time.perf_counter() - t0; p += 1
            miss.append(m.mean()); lg = lg.astype(mx.float32)
            q = np.array(mx.exp(mx.take_along_axis(lg, mx.array(out[at + 1:at + B + 1])[:, None], -1)[:, 0] - lg.max(-1))); ok += (q > .999).sum(); bad += (q < .3).sum(); n += B
    ms = 1e3 * t / p
    print(f"block {B}, groups of {group}, load {load} above {least}: {ms:6.1f} ms/pass ({ms/B:5.1f}/token), {st.loads/n:4.0f} loads/token, strong ready {st.hits/st.picks:.0%}, missed weight {np.mean(miss):.0%}, same {ok/n:.1%}, serious {bad/n:.1%} of {n}", flush=True)
