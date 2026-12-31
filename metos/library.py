"""Models on this Mac: a short catalogue, downloads from Hugging Face, and what fits."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi

HOME = Path(os.environ.get("METOS_HOME", Path.home() / ".metos"))
MODELS = HOME / "models"
MANIFEST = "metos.json"
FILES = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "LICENSE*", "README.md"]  # never code
REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")

# Short names. `streamed` models are bigger than memory and run on the Metos engine.
CATALOG = {
    "qwen3-coder-next": dict(repo="mlx-community/Qwen3-Coder-Next-4bit", gb=45.8, params="80B", streamed=True,
                             draft=("z-lab/Qwen3-Coder-Next-DFlash", "6d741db11b89d7ea80a423b109f0424817ce8f1b"),
                             about="Coding model. 80B in total, about 3B at work per token."),
    "qwen3-next": dict(repo="mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit", gb=44.9, params="80B", streamed=True,
                       about="General assistant with the same 80B design."),
    "qwen3-next-thinking": dict(repo="mlx-community/Qwen3-Next-80B-A3B-Thinking-4bit", gb=44.9, params="80B",
                                streamed=True, about="Thinks before it answers. Slower, better at hard problems."),
    "qwen3:8b": dict(repo="mlx-community/Qwen3-8B-4bit", gb=4.6, params="8B", streamed=False,
                     about="Solid all-rounder that fits in memory."),
    "qwen2.5-coder:7b": dict(repo="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit", gb=4.3, params="7B",
                             streamed=False, about="Smaller coding model."),
    "gemma3:4b": dict(repo="mlx-community/gemma-3-4b-it-4bit", gb=3.4, params="4B", streamed=False,
                      about="Google's small general model."),
    "qwen3:4b": dict(repo="mlx-community/Qwen3-4B-4bit", gb=2.3, params="4B", streamed=False,
                     about="Fast, for everyday questions."),
    "llama3.2:3b": dict(repo="mlx-community/Llama-3.2-3B-Instruct-4bit", gb=1.8, params="3B", streamed=False,
                        about="Meta's small general model."),
    "qwen3:0.6b": dict(repo="mlx-community/Qwen3-0.6B-4bit", gb=0.4, params="0.6B", streamed=False,
                       about="Tiny. Good for checking that everything works."),
}


class ModelError(Exception):
    """A problem worth showing to the user as it is."""


def memory_gb():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def repo_of(name):
    if name in CATALOG:
        return CATALOG[name]["repo"]
    name = name.removeprefix("https://huggingface.co/").removeprefix("hf.co/").rstrip("/")
    if not REPO.fullmatch(name) or ".." in name:
        raise ModelError(f"Unknown model '{name}'. Use a name from `metos search` or a Hugging Face id like org/model.")
    return name


def short_name(repo):
    return next((n for n, m in CATALOG.items() if m["repo"] == repo), repo)


def folder(name):
    return MODELS / repo_of(name)


def packed(name):
    """Where the Metos engine keeps a model's experts, repacked for streaming."""
    return HOME / "packed" / f"{repo_of(name)}-3bit.experts"


def draft_of(name):
    """(repo, revision, folder) of the small model that guesses ahead for this one, or None."""
    repo = repo_of(name)
    for m in CATALOG.values():
        if m["repo"] == repo and "draft" in m:
            return (*m["draft"], HOME / "drafts" / m["draft"][0])
    return None


def drafter(name):
    """The draft model's folder, if it has been downloaded."""
    draft = draft_of(name)
    return draft[2] if draft and (draft[2] / MANIFEST).exists() else None


def need_space(folder, size):
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if size > free - 5e9:
        raise ModelError(f"Not enough disk space: {size/1e9:.1f} GB needed, {free/1e9:.1f} GB free.")


def _describe(path, repo):
    config = json.loads((path / "config.json").read_text())
    size = sum(f.stat().st_size for f in path.glob("*.safetensors"))
    streamable = config.get("model_type") == "qwen3_next" and "quantization" in config
    return dict(name=short_name(repo), repo=repo, path=str(path.resolve()), size_gb=round(size / 1e9, 2),
                architecture=config.get("model_type", "unknown"), linked=path.is_symlink(),
                bits=(config.get("quantization") or {}).get("bits"),
                fit=fit(size / 1e9, streamable), modified=path.stat().st_mtime)


def fit(gb, streamable):
    """'memory' = runs whole, 'streamed' = runs on the Metos engine, 'no' = too big."""
    if gb < 0.6 * memory_gb():
        return "memory"
    return "streamed" if streamable else "no"


def installed():
    found = []
    for config in sorted(MODELS.glob("*/*/config.json")):
        path = config.parent
        if path.is_symlink() or (path / MANIFEST).exists():
            found.append(_describe(path, f"{path.parent.name}/{path.name}"))
    return found


def find(name):
    repo = repo_of(name)
    for m in installed():
        if m["repo"] == repo:
            return m
    raise ModelError(f"'{name}' is not on this Mac yet. Get it with: metos pull {name}")


def link(path, name=None):
    """Registers a model folder that is already on disk, without copying it."""
    path = Path(path).expanduser().resolve()
    if not (path / "config.json").exists() or not list(path.glob("*.safetensors")):
        raise ModelError(f"{path} does not look like an MLX model folder (config.json and .safetensors needed).")
    repo = repo_of(name) if name else f"local/{path.name}"
    target = MODELS / repo
    if target.exists() or target.is_symlink():
        raise ModelError(f"'{repo}' is already registered.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(path)
    return _describe(target, repo)


def remove(name):
    target = MODELS / repo_of(name)
    if target.is_symlink():
        target.unlink()  # the linked files belong to the user and stay
    elif target.exists():
        shutil.rmtree(target)
    else:
        raise ModelError(f"'{name}' is not on this Mac.")
    for file in (packed(name), packed(name).with_suffix(".json"), packed(name).with_suffix(".partial")):
        file.unlink(missing_ok=True)
    if draft := draft_of(name):
        shutil.rmtree(draft[2], ignore_errors=True)


def search(text, limit=24):
    """MLX models on Hugging Face, most downloaded first."""
    models = HfApi().list_models(search=text or None, filter="mlx", sort="downloads", limit=limit,
                                 expand=["downloads", "safetensors", "gated", "config"])
    out = []
    for m in models:
        kind = (m.config or {}).get("model_type")
        out.append(dict(repo=m.id, downloads=m.downloads or 0, architecture=kind, gated=bool(m.gated)))
    return out


class Pull:
    """One download, in its own process so it can be cancelled. Starting it again resumes."""

    def __init__(self, name):
        self.repo = repo_of(name)
        self.name, self.dir = short_name(self.repo), MODELS / self.repo
        self.state, self.error = "starting", None
        self.done = self.total = 0
        self.speed = 0.0
        self._process, self._cancelled, self.dirs = None, False, []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _on_disk(self):
        return sum(f.stat().st_blocks * 512 for d in self.dirs if d.exists() for f in d.rglob("*") if f.is_file())

    def _run(self):
        try:
            parts = []  # (repo, revision, folder, files)
            if not any(m["repo"] == self.repo for m in installed()):
                parts.append((self.repo, None, self.dir))
            if (draft := draft_of(self.repo)) and not drafter(self.repo):
                parts.append(draft)
            parts = [self._plan(*p) for p in parts]
            self.dirs = [p[2] for p in parts]
            self.total = sum(f.size or 0 for p in parts for f in p[3])
            need_space(MODELS, self.total - self._on_disk())
            self.state = "downloading"
            for part in parts:
                self._fetch(*part)
                if self._cancelled:
                    self.state = "cancelled"
                    return
            self.done, self.state = self.total, "done"
        except Exception as e:
            self.state, self.error = "failed", str(e).splitlines()[0] if str(e) else type(e).__name__

    @staticmethod
    def _plan(repo, revision, folder):
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        want = [f for f in info.siblings if any(Path(f.rfilename).match(p) for p in FILES)]
        if not any(f.rfilename.endswith(".safetensors") for f in want):
            raise ModelError(f"{repo} has no safetensors weights.")
        return repo, info.sha, folder, want

    def _fetch(self, repo, revision, folder, want):
        if self._cancelled:
            return
        self._process = subprocess.Popen(
            [sys.executable, "-m", "metos.fetch", repo, revision, str(folder)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if self._cancelled:  # cancelled while it was starting
            self._process.terminate()
        seen, at = self._on_disk(), time.time()
        while self._process.poll() is None:
            time.sleep(0.5)
            now, t = self._on_disk(), time.time()
            self.speed = 0.8 * self.speed + 0.2 * max(now - seen, 0) / (t - at)
            self.done, seen, at = min(now, self.total), now, t
        if self._cancelled:
            return
        if self._process.returncode:
            lines = self._process.stderr.read().strip().splitlines()
            raise ModelError(lines[-1] if lines else "The download stopped unexpectedly.")
        for f in want:
            if f.size is not None and (folder / f.rfilename).stat().st_size != f.size:
                raise ModelError(f"{f.rfilename} is incomplete. Run the download again to resume it.")
        (folder / MANIFEST).write_text(json.dumps({"repo": repo, "revision": revision}))

    def cancel(self):
        self._cancelled = True
        if self._process and self._process.poll() is None:
            self._process.terminate()

    @property
    def active(self):
        return self.state in ("starting", "downloading")

    def status(self):
        return dict(name=self.name, repo=self.repo, state=self.state, done=self.done, total=self.total,
                    speed=self.speed, error=self.error)
