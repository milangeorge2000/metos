"""The full 4-bit model scores answers written by the fast engine."""
import sys, json
sys.path.insert(0, "..")
import mlx.core as mx, numpy as np
from metos.engine import Engine
from mlx_lm.utils import load_tokenizer
from pathlib import Path
M = "../models/Qwen3-Coder-Next-4bit"; tok = load_tokenizer(Path(M)); e = Engine(M, 5)
for name, answers in json.load(open(sys.argv[1])).items():
    r, worst, nll = [], [], []
    for i, (ids, out) in answers.items():
        c = e.model.make_cache(); seq = ids + out[:-1]; rows = []
        for k in range(0, len(seq), 256): rows.append(e.exact(seq[k:k+256], c).astype(mx.float32)); mx.eval(rows)
        lg = mx.concatenate(rows)[len(ids) - 1:]; lp = lg - mx.logsumexp(lg, -1, keepdims=True)
        mine = mx.take_along_axis(lp, mx.array(out)[:, None], -1)[:, 0]; q = np.array(mx.exp(mine - lp.max(-1))); r.append(q); nll.append(-np.array(mine))
        k = int(q.argmin()); worst.append((float(q[k]), tok.decode(out[max(0, k-8):k]), tok.decode([out[k]]), tok.decode([int(lp[k].argmax().item())])))
    q = np.concatenate(r); print(f"{name:<24} favourite {np.mean(q>.999):.1%}  implausible(<0.3) {np.mean(q<.3):.1%}  very(<0.01) {np.mean(q<.01):.1%}  mean surprise {np.concatenate(nll).mean():.3f}  of {len(q)}", flush=True)
    if len(sys.argv) > 2: [print("    ", w) for w in worst]
