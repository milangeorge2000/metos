"""The real engine writing its own answers: speed, and how often the full 4-bit model objects."""
import argparse, sys, time, json
sys.path.insert(0, "..")
import metos  # sets MLX limits, so it comes before MLX
import numpy as np, mlx.core as mx
from mlx_lm.utils import load_tokenizer
from pathlib import Path
from metos.engine import Engine, Settings
from prompts import PROMPTS
a = argparse.ArgumentParser()
a.add_argument("--model", default="../models/Qwen3-Coder-Next-4bit"); a.add_argument("--packed", default="../models/Qwen3-Coder-Next-3bit.experts")
a.add_argument("--drafter", default="../models/Qwen3-Coder-Next-DFlash"); a.add_argument("--memory", type=float, default=7.0); a.add_argument("--prompts", default="1,17,30")
a.add_argument("--tokens", type=int, default=128); a.add_argument("--set", action="append", default=[]); a.add_argument("--rest", type=float, default=15)
a.add_argument("--save", default=""); a.add_argument("--show", action="store_true")
a = a.parse_args()
tok = load_tokenizer(Path(a.model), eos_token_ids=[151645, 151643])
e = Engine(a.model, a.memory, packed=a.packed or None, drafter=a.drafter or None); saved = {}
print(f"{e.resident_share:.1%} resident, {mx.get_active_memory()/1e9:.1f} GB active", flush=True)
for w in e.generate([1, 2, 3, 4], 12): pass
print(f"{'settings':<26}{'tok/s':>7}{'passes':>8}{'2nd look':>9}{'drafts ok':>11}{'ready':>7}{'loads/tok':>10}{'prompt s':>9}  per prompt", flush=True)
for spec in a.set or [""]:
    kw = {k: eval(v, {}) for k, v in (x.split("=") for x in spec.split(",") if x)}; tot, each = {}, []; time.sleep(a.rest)
    for i in map(int, a.prompts.split(",")):
        ids = list(tok.apply_chat_template([{"role": "user", "content": PROMPTS[i][1]}], tokenize=True, add_generation_prompt=True, return_dict=False)); out = []
        for kind, v in e.generate(ids, a.tokens, stop=tok.eos_token_ids, settings=Settings(**kw)):
            if kind == "token": out.append(v)
            elif kind == "rewind": del out[v:]
            elif kind == "done":
                each.append(f"{v.tokens/v.seconds:.0f}")
                for k, x in v.__dict__.items(): tot[k] = tot.get(k, 0) + x
        saved.setdefault(spec or "default", {})[i] = [ids, out]
        if a.show: print(tok.decode(out)[:600], "\n---")
    t = tot; n = t["tokens"]
    print(f"{spec or 'default':<26}{n/t['seconds']:7.1f}{t['passes']/n:8.2f}{t['second_looks']/n:9.1%}{t['accepted']:>6}/{t['drafted']:<4}{t['hits']/max(t['picks'],1):7.0%}{t['loads']/n:10.1f}{t['prompt_seconds']/len(each):9.1f}  {' '.join(each)}", flush=True)
if a.save: json.dump(saved, open(a.save, "w"))
