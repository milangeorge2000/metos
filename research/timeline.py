import sys, time, json
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos import engine as E
e = E.Engine("../models/Qwen3-Coder-Next-4bit", 7, packed="../models/Qwen3-Coder-Next-3bit.experts")
ids, out = json.load(open("../traces/tune2.json"))["default"]["17"]
T = {}
def timed(obj, name, key):
    f = getattr(obj, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[key] = T.get(key, 0) + time.perf_counter() - t; return r
    setattr(obj, name, g)
timed(e, "_place", "place (SSD + choosing slots)"); timed(e, "_load_guess", "load_guess total"); timed(e, "learn", "learn")
class MX:
    def __getattr__(s, n): return getattr(mx, n)
    def eval(s, *a): t = time.perf_counter(); mx.eval(*a); T["waiting for GPU"] = T.get("waiting for GPU", 0) + time.perf_counter() - t
    def async_eval(s, *a): t = time.perf_counter(); mx.async_eval(*a); T["submitting work"] = T.get("submitting work", 0) + time.perf_counter() - t
E.mx = MX(); sub = e.file.submit; n = [0]
def submit(*a): n[0] += 1; return sub(*a)
e.file.submit = submit
for kind, v in e.generate(ids, 40, settings=E.Settings()): pass
T.clear(); n[0] = 0
for kind, v in e.generate(ids, 110, settings=E.Settings(careful=0, draft=0, warm=0)):
    if kind == "prompt": T.clear(); n[0] = 0
print(f"{1e3*v.seconds/v.tokens:.1f} ms/token, {n[0]/v.tokens:.0f} loads"); [print(f"  {k:<32}{1e3*x/v.tokens:6.1f} ms/token") for k, x in sorted(T.items(), key=lambda t: -t[1])]
