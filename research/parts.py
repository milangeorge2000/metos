"""Where a pass spends its time once drafts are on: waiting for the GPU, the SSD or Python."""
import sys, time, json
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
import metos.engine as E
from metos.engine import Engine, Settings
from collections import defaultdict
T, N = defaultdict(float), defaultdict(int)
def wrap(obj, name, label):
    f = getattr(obj, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[label] += time.perf_counter() - t; N[label] += 1; return r
    setattr(obj, name, g)
e = Engine("../models/Qwen3-Coder-Next-4bit", 7, packed="../models/Qwen3-Coder-Next-3bit.experts", drafter="../models/Qwen3-Coder-Next-DFlash")
for _ in e.generate([1, 2, 3, 4], 12): pass
for n, l in (("_place", "ssd (in load_guess)"), ("_load_guess", "load_guess"), ("learn", "learn"), ("forward", "forward"), ("_keep", "keep")): wrap(e, n, l)
wrap(mx, "async_eval", "async_eval"); wrap(e.drafter, "guess", "draft graph"); wrap(e.drafter, "read", "draft read")
ANS = json.load(open("../traces/table.json"))["default"]
time.sleep(12)
for i in ("41",):
    T.clear(); N.clear(); t1 = t0 = time.perf_counter(); k = 0
    for kind, v in e.generate(ANS[i][0], 192, settings=Settings(**(eval(sys.argv[1]) if len(sys.argv) > 1 else {}))):
        if kind == "token":
            k += 1
            if k == 18: t1 = time.perf_counter(); p1 = N["forward"]; T.clear()
        if kind == "done": s = v
    dt, p = time.perf_counter() - t1, N["forward"] - p1
    print(f"prompt {i}: all {s.tokens/s.seconds:.1f} tok/s; first 18 took {s.seconds-dt:.2f} s; after that {(k-18)/dt:.1f} tok/s, {1000*dt/p:.1f} ms per pass, {(k-18)/p:.2f} tokens per pass, loads/tok {s.loads/s.tokens:.0f}")
    print("   ms per pass:", {a: round(1000 * b / p, 1) for a, b in T.items()}, flush=True)
