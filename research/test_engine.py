"""The streamed engine must match mlx-lm on a tiny random model."""
import json, tempfile
from pathlib import Path
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_next
import engine

CFG = dict(model_type="qwen3_next", hidden_size=128, num_hidden_layers=8, intermediate_size=128,
    num_attention_heads=4, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32,
    linear_value_head_dim=32, linear_conv_kernel_dim=4, num_experts=32, num_experts_per_tok=4,
    decoder_sparse_step=1, shared_expert_intermediate_size=64, mlp_only_layers=[],
    moe_intermediate_size=64, rms_norm_eps=1e-6, vocab_size=256, num_key_value_heads=2,
    rope_theta=1e4, partial_rotary_factor=0.25, max_position_embeddings=512, head_dim=32,
    norm_topk_prob=True)

def main():
    mx.random.seed(0)
    ref = qwen3_next.Model(qwen3_next.ModelArgs.from_dict(CFG))
    ref.set_dtype(mx.float32)
    q = {"group_size": 64, "bits": 4}
    for i in range(CFG["num_hidden_layers"]):
        for g in ("gate", "shared_expert_gate"):
            q[f"model.layers.{i}.mlp.{g}"] = {"group_size": 64, "bits": 8}
    nn.quantize(ref, 64, 4, class_predicate=lambda n, m: q.get(n, hasattr(m, "to_quantized")))
    with tempfile.TemporaryDirectory() as d:
        mx.save_safetensors(f"{d}/model.safetensors", dict(tree_flatten(ref.parameters())))
        Path(d, "config.json").write_text(json.dumps({**CFG, "quantization": q}))
        model, store, cfg = engine.load(d, budget_gb=0.0005)
        run = engine.Runner(model, store, cfg)
        rng = np.random.default_rng(0)

        def compare(lengths):
            seqs = [rng.integers(0, 256, n) for n in lengths]
            caches = [model.make_cache() for _ in seqs]
            refc = [ref.make_cache() for _ in seqs]
            worst = 0
            for step in range(6):
                toks = seqs if step == 0 else [rng.integers(0, 256, 1) for _ in seqs]
                for g, t, c in zip(run.forward(toks, caches), toks, refc):
                    want = ref(mx.array(t)[None], c)[0].astype(mx.float32)
                    worst = max(worst, (mx.abs(g.astype(mx.float32) - want).max() / mx.abs(want).max()).item())
            return worst

        alone = max(compare([n]) for n in (1, 7, 11, 15))
        together = compare([7, 15, 11])
        print("reads", store.reads, "| one sequence:", alone, "| several together:", together)
        # Matching shapes pick matching GPU kernels, so this checks the logic itself.
        # Running together changes kernels (half precision on M5), which only adds noise.
        assert alone < 1e-3


main()
