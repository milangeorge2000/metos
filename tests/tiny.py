"""A tiny random checkpoint with the same architecture as the 80B."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_next

CFG = dict(
    model_type="qwen3_next", hidden_size=128, num_hidden_layers=8, intermediate_size=128,
    num_attention_heads=4, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32,
    linear_value_head_dim=32, linear_conv_kernel_dim=4, num_experts=32, num_experts_per_tok=4,
    decoder_sparse_step=1, shared_expert_intermediate_size=64, mlp_only_layers=[],
    moe_intermediate_size=64, rms_norm_eps=1e-6, vocab_size=256, num_key_value_heads=2,
    rope_theta=1e4, partial_rotary_factor=0.25, max_position_embeddings=2048, head_dim=32,
    norm_topk_prob=True)


def write(folder):
    """Saves the checkpoint to `folder` and returns the reference mlx-lm model."""
    mx.random.seed(0)
    model = qwen3_next.Model(qwen3_next.ModelArgs.from_dict(CFG))
    model.set_dtype(mx.float32)
    q = {"group_size": 64, "bits": 4}
    for i in range(CFG["num_hidden_layers"]):
        for g in ("gate", "shared_expert_gate"):
            q[f"model.layers.{i}.mlp.{g}"] = {"group_size": 64, "bits": 8}
    nn.quantize(model, 64, 4, class_predicate=lambda n, m: q.get(n, hasattr(m, "to_quantized")))
    mx.eval(model.parameters())
    mx.save_safetensors(f"{folder}/model.safetensors", dict(tree_flatten(model.parameters())))
    Path(folder, "config.json").write_text(json.dumps({**CFG, "quantization": q}))
    return model
