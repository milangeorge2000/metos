"""Repacks a checkpoint's experts for streaming: fewer bits, and one read per expert.

A normal checkpoint keeps an expert's nine arrays far apart. Here they sit side by side,
so a single request brings in the whole expert.
"""
import json
import os
import queue
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np

from .store import PARTS, PROJS, ExpertFile, Slots

ALIGN = 16384
CHUNK = 32
NAMES = {mx.uint32: "U32", mx.bfloat16: "BF16", mx.float16: "F16", mx.float32: "F32"}


def pack(path, out, bits=3, progress=None):
    """Writes `out` (a .experts file and its .json description)."""
    path, out = Path(path), Path(out)
    config = json.loads((path / "config.json").read_text())
    old = config["quantization"]
    layers, experts = config["num_hidden_layers"], config["num_experts"]
    source = ExpertFile(path)
    slots = Slots(source, CHUNK)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial, meta = out.with_suffix(".partial"), None
    todo, failed = queue.Queue(4), []

    def write(f):
        while (block := todo.get()) is not None:
            try:
                if not failed:
                    f.write(block)
            except OSError as e:
                failed.append(e)

    with open(partial, "wb", buffering=0) as f:
        writer = threading.Thread(target=write, args=(f,))
        writer.start()
        try:
            for layer in range(layers):
                for first in range(0, experts, CHUNK):
                    n = min(CHUNK, experts - first)
                    for i in range(n):
                        source.read_into(layer, first + i, slots, i)
                    arrays = []
                    for proj in PROJS:
                        w, s, b = (slots.w[proj, part][:n] for part in PARTS)
                        if bits != old["bits"]:
                            full = mx.dequantize(w, s, b, group_size=old["group_size"], bits=old["bits"]).astype(mx.float32)
                            w, s, b = mx.quantize(full, group_size=old["group_size"], bits=bits)
                            s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
                        arrays += [w, s, b]
                    raw = [a.view(mx.uint8).reshape(n, -1) for a in arrays]
                    mx.eval(raw)
                    if meta is None:
                        size = sum(r.shape[1] for r in raw)
                        stride = -(-size // ALIGN) * ALIGN
                        meta = dict(version=1, bits=bits, group_size=old["group_size"], layers=layers, experts=experts,
                                    stride=stride, arrays=[dict(proj=p, part=q, shape=list(a.shape[1:]),
                                                                dtype=NAMES[a.dtype], bytes=r.shape[1])
                                                           for (p, q), a, r in zip(((p, q) for p in PROJS for q in PARTS), arrays, raw)])
                    block = np.zeros((n, stride), np.uint8)
                    block[:, :size] = np.concatenate([np.array(r) for r in raw], axis=1)
                    todo.put(block)
                    if failed:
                        raise failed[0]
                if progress:
                    progress((layer + 1) / layers)
        finally:
            todo.put(None)
            writer.join()
        if failed:
            raise failed[0]
        os.fsync(f.fileno())
    source.close()
    out.with_suffix(".json").write_text(json.dumps(meta))
    partial.rename(out)
    return out
