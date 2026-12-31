"""Generate exactly (greedy) and save which experts the router chose, per token.

Output per batch: tokens, and for each generated token the 10 expert ids and
router probabilities in all 48 layers. Resumable: finished batches are skipped.
"""
import argparse, time
from pathlib import Path
import mlx.core as mx, numpy as np
from transformers import AutoTokenizer
import engine
from prompts import PROMPTS

a = argparse.ArgumentParser()
a.add_argument("--model", default="../models/Qwen3-Coder-Next-4bit")
a.add_argument("--out", default="../traces")
a.add_argument("--tokens", type=int, default=320)
a.add_argument("--batch", type=int, default=12)
a.add_argument("--limit", type=int, default=48)
a.add_argument("--cache-gb", type=float, default=5)
a = a.parse_args()

mx.set_cache_limit(int(3e8))
tok = AutoTokenizer.from_pretrained(a.model)
model, store, cfg = engine.load(a.model, a.cache_gb)
print(f"loaded: {mx.get_active_memory()/1e9:.2f} GB resident, {store.expert_bytes/1e6:.3f} MB/expert, "
      f"cache {store.capacity} experts", flush=True)
L, K = cfg["num_hidden_layers"], cfg["num_experts_per_tok"]
Path(a.out).mkdir(exist_ok=True)
order = [i for s in range(4) for i in range(s, 48, 4)][:a.limit]  # each batch mixes topics

for b in range(0, len(order), a.batch):
    ids = order[b:b + a.batch]
    path = Path(a.out, f"batch_{b:03d}_{a.tokens}.npz")
    if path.exists():
        continue
    prompts = [np.array(tok.encode(tok.apply_chat_template(
        [{"role": "user", "content": PROMPTS[i][1]}], tokenize=False, add_generation_prompt=True))) for i in ids]
    rows = [[[] for _ in range(L)] for _ in ids]
    run = engine.Runner(model, store, cfg, record=lambda l, s, top, p: rows[s][l].append((top, p)))
    caches = [model.make_cache() for _ in ids]
    cur, out = prompts, [[] for _ in ids]
    t0, r0 = time.time(), store.reads
    for step in range(a.tokens):
        logits = run.forward(cur, caches)
        nxt = np.array(mx.stack([mx.argmax(l[-1]) for l in logits]))
        cur = [nxt[s:s + 1] for s in range(len(ids))]
        for s in range(len(ids)):
            out[s].append(int(nxt[s]))
        if step in (0, 9) or step % 40 == 39:
            dt = time.time() - t0
            print(f"batch {b} step {step+1}: {dt:.0f}s, {(step+1)*len(ids)/dt:.1f} tok/s total, "
                  f"{(store.reads-r0)*store.expert_bytes/1e9:.0f} GB read", flush=True)
    data = {"ids": ids, "prompt_len": [len(p) for p in prompts], "out": np.array(out, np.int32)}
    for s, i in enumerate(ids):
        data[f"prompt_{i}"] = prompts[s]
        data[f"top_{i}"] = np.stack([np.concatenate([t for t, _ in rows[s][l]]) for l in range(L)], 1).astype(np.uint16)
        data[f"p_{i}"] = np.stack([np.concatenate([p for _, p in rows[s][l]]) for l in range(L)], 1).astype(np.float16)
    np.savez(path, **data)
    for s in range(min(2, len(ids))):
        print("---", PROMPTS[ids[s]][1][:60], "\n", tok.decode(out[s][:60]), flush=True)
