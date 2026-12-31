"""Loads one model at a time and turns requests into a stream of events.

All GPU work happens on one thread, because MLX ties its streams to threads.
"""
import gc
import json
import queue
import threading
import time
from dataclasses import dataclass, field

from . import library
from .library import ModelError

IDLE = object()


@dataclass
class Request:
    messages: list
    max_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    audit: bool = False
    careful: bool = True
    exact: bool = False
    out: queue.Queue = field(default_factory=queue.Queue)
    cancelled: bool = False


def default_memory_gb():
    """What the resident experts may use: leaves room for the system and other apps."""
    return round(max(3.0, min(0.41 * library.memory_gb(), 64.0)), 1)


class Runtime:
    def __init__(self, memory_gb=None):
        self.memory_gb = memory_gb or default_memory_gb()
        self.model = None       # description of the loaded model
        self.state = "empty"    # empty, preparing, loading, ready, busy
        self.progress = 0.0     # of preparing
        self.last = None        # stats of the last answer
        self._backend = None
        self._jobs = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="metos-gpu").start()

    def _loop(self):
        while True:
            job, done = self._jobs.get()
            try:
                done.put((True, job()))
            except Exception as e:
                done.put((False, e))
            job = None

    def _on_gpu(self, job, wait=True):
        done = queue.Queue()
        self._jobs.put((job, done))
        if wait:
            ok, value = done.get()
            if not ok:
                raise value
            return value

    def load(self, name):
        info = library.find(name)
        if info["fit"] == "no":
            raise ModelError(f"{info['name']} needs {info['size_gb']} GB and its design is not supported by the "
                             "Metos engine yet, so it cannot run on this Mac.")
        self._on_gpu(lambda: self._load(info))
        return info

    def _load(self, info):
        if self.model and self.model["repo"] == info["repo"]:
            return
        self._unload()
        self.state = "loading"
        try:
            if info["fit"] == "streamed":
                self._backend = Streamed(info["path"], self.memory_gb, self._prepare(info), library.drafter(info["repo"]))
            else:
                self._backend = Whole(info["path"], self.memory_gb)
            self.model, self.state = info, "ready"
        except Exception:
            self._unload()
            raise

    def _prepare(self, info):
        """Repacks the experts for streaming the first time a model is used."""
        from .pack import pack
        out = library.packed(info["repo"])
        if not (out.exists() and out.with_suffix(".json").exists()):
            library.need_space(out.parent, 0.8 * info["size_gb"] * 1e9)
            self.state = "preparing"
            pack(info["path"], out, progress=lambda p: setattr(self, "progress", p))
            self.state = "loading"
        return out

    def unload(self):
        self._on_gpu(self._unload)

    def _unload(self):
        import mlx.core as mx
        if self._backend:
            self._backend.close()
        self._backend, self.model, self.state = None, None, "empty"
        gc.collect()
        mx.clear_cache()

    def chat(self, name, request):
        """Yields dicts. `text` adds text, `rewind` keeps the first n characters, `verified`
        says how many characters passed the audit, `done` carries the stats."""
        info = library.find(name)
        if info["fit"] == "no":
            self.load(name)  # raises the explanation

        def job():
            try:
                if request.cancelled:
                    return
                self._load(info)
                self.state = "busy"
                for event in self._backend.chat(request):
                    if request.cancelled:
                        break
                    if event["type"] == "done":
                        self.last = event["stats"]
                    request.out.put(event)
            except Exception as e:
                request.out.put({"type": "error", "message": f"{e}" or type(e).__name__})
            finally:
                self.state = "ready" if self._backend else "empty"
                request.out.put(IDLE)
        self._on_gpu(job, wait=False)
        try:
            while (event := request.out.get()) is not IDLE:
                yield event
        finally:
            request.cancelled = True

    def status(self):
        extra = self._backend.about() if self._backend and self.state in ("ready", "busy") else {}
        return dict(state=self.state, progress=self.progress, model=self.model, memory_gb=self.memory_gb,
                    machine_gb=round(library.memory_gb(), 1), last=self.last, **extra)


def encode(tokenizer, messages):
    if getattr(tokenizer, "chat_template", None):
        return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False))
    return tokenizer.encode("\n\n".join(m["content"] for m in messages))


def stop_tokens(path):
    for name in ("generation_config.json", "config.json"):
        file = path / name
        ids = json.loads(file.read_text()).get("eos_token_id") if file.exists() else None
        if ids is not None:
            return ids if isinstance(ids, list) else [ids]
    return None


class Whole:
    """A model that fits in memory: plain mlx-lm."""

    def __init__(self, path, memory_gb):
        from mlx_lm import load
        self.model, self.tokenizer = load(path)

    def chat(self, r):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        start, last = time.perf_counter(), None
        for last in stream_generate(self.model, self.tokenizer, encode(self.tokenizer, r.messages),
                                    max_tokens=r.max_tokens, sampler=make_sampler(r.temperature, r.top_p)):
            if last.text:
                yield {"type": "text", "text": last.text}
        if last:
            yield {"type": "done", "reason": last.finish_reason or "stop", "stats": dict(
                tokens=last.generation_tokens, tokens_per_second=last.generation_tps,
                prompt_tokens=last.prompt_tokens, seconds=time.perf_counter() - start)}

    def about(self):
        return {"engine": "mlx-lm"}

    def close(self):
        self.model = None


class Streamed:
    """A model bigger than memory: the Metos engine."""

    def __init__(self, path, memory_gb, packed, drafter=None):
        from pathlib import Path

        from mlx_lm.utils import load_tokenizer

        from .engine import Engine
        self.tokenizer = load_tokenizer(Path(path), eos_token_ids=stop_tokens(Path(path)))
        self.engine = Engine(path, memory_gb, packed=packed, drafter=drafter)

    def chat(self, r):
        from .engine import Settings
        stop = set(self.tokenizer.eos_token_ids)
        text = Text(self.tokenizer, stop)
        audited = r.audit and not r.exact
        settings = Settings(audit=r.audit, exact=r.exact, **({} if r.careful else {"careful": 0}))
        for kind, value in self.engine.generate(
                encode(self.tokenizer, r.messages), r.max_tokens, r.temperature, r.top_p, stop,
                settings):
            if r.cancelled:
                return
            if kind == "token":
                if new := text.add(value):
                    yield {"type": "text", "text": new}
            elif kind == "rewind":
                yield {"type": "rewind", "keep": text.cut(value)}
            elif kind == "verified":
                yield {"type": "verified", "chars": text.length(value)}
            elif kind == "prompt":
                yield {"type": "prompt", "seconds": value, "audited": audited}
            else:
                if tail := text.finish():
                    yield {"type": "text", "text": tail}
                if audited:
                    yield {"type": "verified", "chars": len(text.shown)}
                yield {"type": "done", "reason": "stop" if text.stopped else "length", "stats": value.summary()}

    def about(self):
        e = self.engine
        return {"engine": "metos", "drafts": bool(e.drafter), "resident_share": round(e.resident_share, 4), "experts": e.experts,
                "resident_by_layer": (e.table > 0).sum(1).tolist()}

    def close(self):
        self.engine.close()
        self.engine = None


class Text:
    """Detokenizes a stream that can be cut back."""

    def __init__(self, tokenizer, stop):
        self.tokenizer, self.stop = tokenizer, stop
        self.tokens, self.lengths, self.shown = [], [], ""
        self.decoder = tokenizer.detokenizer
        self.decoder.reset()

    @property
    def stopped(self):
        return bool(self.tokens) and self.tokens[-1] in self.stop

    def add(self, token):
        self.tokens.append(token)
        new = ""
        if token not in self.stop:
            self.decoder.add_token(token)
            new = self.decoder.last_segment
            self.shown += new
        self.lengths.append(len(self.shown))
        return new

    def cut(self, n):
        keep = self.tokens[:n]
        self.tokens, self.lengths, self.shown = [], [], ""
        self.decoder = self.tokenizer.detokenizer
        self.decoder.reset()
        for t in keep:
            self.add(t)
        return len(self.shown)

    def length(self, n):
        return self.lengths[n - 1] if n else 0

    def finish(self):
        self.decoder.finalize()
        new = self.decoder.last_segment
        self.shown += new
        return new
