"""Research engine: runs an MLX Qwen3-Next checkpoint with experts streamed from SSD.

Only the non-expert weights stay in RAM. Several sequences advance together,
layer by layer, so one SSD read of an expert serves every sequence that wants it.
Built for recording and simulation, not for speed.
"""
import fcntl
import json
import os
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3_next
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

PROJS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "scales", "biases")
NP_TYPES = {"U32": np.uint32, "F16": np.uint16, "BF16": np.uint16, "F32": np.float32}
MX_VIEW = {"F16": mx.float16, "BF16": mx.bfloat16}
F_NOCACHE = 48


class ExpertStore:
    """Reads single experts from safetensors with an LRU of recently used ones."""

    def __init__(self, path, budget_gb=4.0, workers=8):
        self.fds, self.where = {}, {}
        for file in sorted(Path(path).glob("*.safetensors")):
            fd = os.open(file, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            size = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header = json.loads(os.pread(fd, size, 8))
            for name, info in header.items():
                if ".switch_mlp." in name:
                    start, end = info["data_offsets"]
                    n = info["shape"][0]
                    self.where[name] = (
                        fd, 8 + size + start, (end - start) // n,
                        info["dtype"], tuple(info["shape"][1:]),
                    )
        self.expert_bytes = sum(
            self.where[self._name(0, p, q)][2] for p in PROJS for q in PARTS)
        self.capacity = int(budget_gb * 1e9 // self.expert_bytes)
        self.lru = OrderedDict()
        self.pool = ThreadPoolExecutor(workers)
        self.reads = 0

    @staticmethod
    def _name(layer, proj, part):
        return f"model.layers.{layer}.mlp.switch_mlp.{proj}.{part}"

    def _read(self, key):
        layer, expert = key
        out = []
        for proj in PROJS:
            for part in PARTS:
                fd, base, size, dtype, shape = self.where[self._name(layer, proj, part)]
                raw = os.pread(fd, size, base + expert * size)
                if len(raw) != size:
                    raise IOError(f"short read for expert {key}")
                out.append((np.frombuffer(raw, NP_TYPES[dtype]).reshape(shape), dtype))
        return key, out

    def get(self, layer, experts):
        """Returns {(proj, part): array stacked in the order of `experts`}."""
        keys = [(layer, int(e)) for e in experts]
        missing = [k for k in keys if k not in self.lru]
        for key, value in self.pool.map(self._read, missing):
            self.lru[key] = value
        self.reads += len(missing)
        for k in keys:
            self.lru.move_to_end(k)
        rows = [self.lru[k] for k in keys]
        stacked, i = {}, 0
        for proj in PROJS:
            for part in PARTS:
                dtype = rows[0][i][1]
                a = mx.array(np.stack([r[i][0] for r in rows]))
                stacked[proj, part] = a.view(MX_VIEW[dtype]) if dtype in MX_VIEW else a
                i += 1
        while len(self.lru) > self.capacity:
            self.lru.popitem(last=False)
        return stacked


def load(path, budget_gb=4.0):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    model = qwen3_next.Model(qwen3_next.ModelArgs.from_dict(config))
    for layer in model.model.layers:
        layer.mlp.switch_mlp = nn.Identity()  # experts never enter RAM as a whole
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        for name, value in mx.load(str(file)).items():  # lazy: skipped ones are not read
            if ".switch_mlp." not in name:
                weights[name] = value
    q = config["quantization"]

    def predicate(name, module):
        if name in q:
            return q[name]
        return f"{name}.scales" in weights

    nn.quantize(model, group_size=q["group_size"], bits=q["bits"], class_predicate=predicate)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model, ExpertStore(path, budget_gb), config


class Runner:
    """`policy(layer, seq, probs, top)` may return new weights for the chosen experts.

    probs: (tokens, experts) router probabilities; top: (tokens, k) expert ids,
    strongest first. Returning None keeps the model exact.
    """

    def __init__(self, model, store, config, policy=None, record=None):
        self.model, self.store = model, store
        self.k = config["num_experts_per_tok"]
        self.bits = config["quantization"]["bits"]
        self.group = config["quantization"]["group_size"]
        self.policy, self.record = policy, record

    def _experts(self, x, layer, ids, weights):
        # Tokens may use fewer than k experts: weight 0 marks an unused slot.
        used = np.unique(ids[weights > 0])
        lookup = np.zeros(int(ids.max()) + 1, np.uint32)
        lookup[used] = np.arange(len(used))
        idx = mx.array(lookup[np.where(weights > 0, ids, used[0])])
        w = self.store.get(layer, used)

        def apply(v, proj):
            return mx.gather_qmm(
                v, w[proj, "weight"], w[proj, "scales"], w[proj, "biases"],
                rhs_indices=idx, transpose=True, group_size=self.group, bits=self.bits)

        v = mx.expand_dims(x, (-2, -3))
        y = apply(swiglu(apply(v, "gate_proj"), apply(v, "up_proj")), "down_proj")
        return (y.squeeze(-2) * mx.array(weights)[..., None].astype(x.dtype)).sum(axis=-2)

    def forward(self, tokens, caches):
        """tokens: list of 1-D arrays, one per sequence. Returns their logits."""
        m = self.model.model
        hs = [m.embed_tokens(mx.array(t)[None]) for t in tokens]
        masks = [(create_ssm_mask(h, c[m.ssm_idx]), create_attention_mask(h, c[m.fa_idx]))
                 for h, c in zip(hs, caches)]
        for li, layer in enumerate(m.layers):
            attn = layer.linear_attn if layer.is_linear else layer.self_attn
            mid, xs, gates = [], [], []
            for h, c, mask in zip(hs, caches, masks):
                h = h + attn(layer.input_layernorm(h), mask[0 if layer.is_linear else 1], c[li])
                x = layer.post_attention_layernorm(h)
                mid.append(h)
                xs.append(x[0])
                gates.append(mx.softmax(layer.mlp.gate(x[0]), axis=-1, precise=True))
            mx.eval(mid, xs, gates)
            all_ids, all_w = [], []
            for si, g in enumerate(gates):
                p = np.array(g.astype(mx.float32))
                top = np.argpartition(p, -self.k, axis=-1)[:, -self.k:]
                tp = np.take_along_axis(p, top, -1)
                order = np.argsort(-tp, axis=-1)
                top, tp = np.take_along_axis(top, order, -1), np.take_along_axis(tp, order, -1)
                w = tp / tp.sum(-1, keepdims=True)
                if self.record:
                    self.record(li, si, top, tp)
                if self.policy:
                    new = self.policy(li, si, p, top)
                    if new is not None:
                        top, w = new
                all_ids.append(top)
                all_w.append(w)
            x = mx.concatenate(xs)
            y = self._experts(x, li, np.concatenate(all_ids), np.concatenate(all_w))
            y = y + mx.sigmoid(layer.mlp.shared_expert_gate(x)) * layer.mlp.shared_expert(x)
            out, at = [], 0
            for h in mid:
                n = h.shape[1]
                out.append(h + y[at:at + n][None])
                at += n
            hs = out
            mx.eval(hs, [c[li].state for c in caches])
        return [self.model.lm_head(m.norm(h))[0] for h in hs]
