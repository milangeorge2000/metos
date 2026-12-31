"""DFlash draft model for MLX: guesses a block of tokens in one pass.

Port of the reference code of https://huggingface.co/z-lab/Qwen3-Coder-Next-DFlash (MIT),
described in https://arxiv.org/abs/2602.06036. It reads the big model's hidden states from five
layers, so it needs no context of its own.
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.kv, self.dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        size = c["hidden_size"]
        self.q_proj = nn.Linear(size, self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(size, self.kv * self.dim, bias=False)
        self.v_proj = nn.Linear(size, self.kv * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, size, bias=False)
        self.q_norm = nn.RMSNorm(self.dim, eps=c["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(self.dim, eps=c["rms_norm_eps"])
        self.rope = nn.RoPE(self.dim, traditional=False, base=c["rope_theta"])

    def keys(self, x, offset):
        n = x.shape[1]
        k = self.k_norm(self.k_proj(x).reshape(1, n, self.kv, self.dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(1, n, self.kv, self.dim).transpose(0, 2, 1, 3)
        return self.rope(k, offset=offset), v

    def __call__(self, x, context, offset):
        n = x.shape[1]
        q = self.q_norm(self.q_proj(x).reshape(1, n, self.heads, self.dim)).transpose(0, 2, 1, 3)
        k, v = self.keys(x, offset)
        if context:
            k, v = mx.concatenate([context[0], k], axis=2), mx.concatenate([context[1], v], axis=2)
        y = mx.fast.scaled_dot_product_attention(self.rope(q, offset=offset), k, v, scale=self.dim ** -0.5)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(1, n, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn, self.mlp = Attention(c), MLP(c)
        self.input_layernorm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])


class Drafter(nn.Module):
    WINDOW = 1024  # tokens of context it looks back on

    def __init__(self, path, bits=4):
        super().__init__()
        path = Path(path)
        c = json.loads((path / "config.json").read_text())
        self.taps = c["dflash_config"]["target_layer_ids"]
        self.mask, self.block = c["dflash_config"]["mask_token_id"], c["block_size"]
        self.layers = [Layer(c) for _ in range(c["num_hidden_layers"])]
        self.norm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.fc = nn.Linear(len(self.taps) * c["hidden_size"], c["hidden_size"], bias=False)
        self.hidden_norm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        weights = {}
        for file in path.glob("*.safetensors"):
            weights.update(mx.load(str(file)))
        self.load_weights(list(weights.items()), strict=True)
        if bits:
            nn.quantize(self, group_size=64, bits=bits)
        mx.eval(self.parameters())
        self.reset()

    def reset(self):
        self._context, self._seen = [None] * len(self.layers), 0

    def read(self, hidden):
        """hidden: (tokens, taps x size) states of the big model for tokens it has accepted."""
        x = self.hidden_norm(self.fc(hidden[None]))
        for i, layer in enumerate(self.layers):
            # The context enters every layer as it is: only the draft tokens are transformed.
            k, v = layer.self_attn.keys(x, self._seen)
            if self._context[i] is not None:
                k = mx.concatenate([self._context[i][0], k], axis=2)[:, :, -self.WINDOW:]
                v = mx.concatenate([self._context[i][1], v], axis=2)[:, :, -self.WINDOW:]
            self._context[i] = (k, v)
        self._seen += hidden.shape[0]

    def guess(self, token, embed, head, n):
        """The `n` tokens likely to follow `token`, not evaluated yet, and their log probabilities."""
        x = embed(mx.array([[token] + [self.mask] * (self.block - 1)]))
        for i, layer in enumerate(self.layers):
            x = x + layer.self_attn(layer.input_layernorm(x), self._context[i], self._seen)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        lp = head(self.norm(x)[0, 1:n + 1]).astype(mx.float32)
        best = mx.argmax(lp, axis=-1)
        return best, mx.take_along_axis(lp, best[:, None], -1)[:, 0] - mx.logsumexp(lp, -1)
