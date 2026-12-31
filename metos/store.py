"""Expert weights: a fixed pool of GPU-visible slots, filled straight from the SSD.

Apple Silicon shares one memory between CPU and GPU, so a file read can land directly
in the array the GPU multiplies with. No copy, and no second buffer.
"""
import fcntl
import json
import os
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

PROJS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "scales", "biases")
KEYS = [(p, q) for p in PROJS for q in PARTS]
STORAGE = {"U32": mx.uint32, "F16": mx.uint16, "BF16": mx.uint16, "F32": mx.float32}
VIEW = {"F16": mx.float16, "BF16": mx.bfloat16}
F_NOCACHE = 48  # macOS: keep streamed experts out of the file cache


def _open(path):
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


class ExpertFile:
    """Experts inside ordinary safetensors files: nine separate reads per expert."""

    def __init__(self, path):
        self.fds, self.where = [], {}
        for file in sorted(Path(path).glob("*.safetensors")):
            fd = _open(file)
            self.fds.append(fd)
            size = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            for name, info in json.loads(os.pread(fd, size, 8)).items():
                if ".switch_mlp." not in name:
                    continue
                part = name.split(".")
                layer = int(part[part.index("layers") + 1])
                start, end = info["data_offsets"]
                n = info["shape"][0]
                self.where[layer, part[-2], part[-1]] = (
                    fd, 8 + size + start, (end - start) // n, info["dtype"], tuple(info["shape"][1:]))
        if not self.where:
            raise ValueError(f"no stacked expert weights found in {path}")
        first = min(k[0] for k in self.where)
        self.layout = {k: self.where[(first, *k)][3:] for k in KEYS}
        self.expert_bytes = sum(self.where[(first, *k)][2] for k in KEYS)
        self.bits = self.group = None  # as the checkpoint's config says

    def _read(self, layer, expert, slots, slot, keys):
        for key in keys:
            fd, base, size, _, _ = self.where[(layer, *key)]
            if os.preadv(fd, [slots.views[key][slot]], base + expert * size) != size:
                raise IOError(f"short read: layer {layer} expert {expert}")

    def read_into(self, layer, expert, slots, slot):
        self._read(layer, expert, slots, slot, KEYS)

    def submit(self, pool, layer, expert, slots, slot):
        """Reads one expert as parallel parts."""
        return [pool.submit(self._read, layer, expert, slots, slot, KEYS[i:i + 3]) for i in (0, 3, 6)]

    def close(self):
        for fd in self.fds:
            os.close(fd)
        self.fds = []


class PackedFile:
    """Experts repacked by pack.py: one read per expert."""

    def __init__(self, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        self.fds = [_open(path)]
        self.bits, self.group = meta["bits"], meta["group_size"]
        self.stride, self.experts = meta["stride"], meta["experts"]
        self.layout = {(a["proj"], a["part"]): (a["dtype"], tuple(a["shape"])) for a in meta["arrays"]}
        self.expert_bytes = sum(a["bytes"] for a in meta["arrays"])
        if path.stat().st_size != self.stride * self.experts * meta["layers"]:
            raise ValueError(f"{path} is incomplete")

    def read_into(self, layer, expert, slots, slot):
        at = (layer * self.experts + expert) * self.stride
        if os.preadv(self.fds[0], [slots.views[k][slot] for k in self.layout], at) != self.expert_bytes:
            raise IOError(f"short read: layer {layer} expert {expert}")

    def submit(self, pool, layer, expert, slots, slot):
        return [pool.submit(self.read_into, layer, expert, slots, slot)]

    close = ExpertFile.close


class Slots:
    """`count` expert-sized places in memory, writable by the CPU and readable by the GPU."""

    def __init__(self, file, count):
        self.count, self.views, self.w = count, {}, {}
        for key, (dtype, shape) in file.layout.items():
            raw = mx.zeros((count, *shape), dtype=STORAGE[dtype])
            mx.eval(raw)
            self.views[key] = np.array(raw, copy=False)  # raises if it would have to copy
            self.w[key] = raw.view(VIEW[dtype]) if dtype in VIEW else raw
        mx.eval(list(self.w.values()))
