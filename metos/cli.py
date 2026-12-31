"""metos: run models bigger than your Mac's memory."""
import argparse
import sys
import time

from . import __version__, library
from .library import ModelError

FIT = {"memory": "fits in memory", "streamed": "streamed by Metos", "no": "too big for this Mac"}


def gb(n):
    return f"{n / 1e9:.1f} GB"


def cmd_pull(a):
    p = library.Pull(a.model)
    try:
        while p.active:
            if p.total and sys.stdout.isatty():
                part = p.done / p.total
                left = (p.total - p.done) / p.speed if p.speed > 1e5 else 0
                eta = f"{left / 60:.0f} min left" if left > 90 else f"{left:.0f} s left" if left else ""
                bar = "█" * int(part * 28) + "░" * (28 - int(part * 28))
                print(f"\r{p.name} {bar} {part:4.0%}  {gb(p.done)} of {gb(p.total)}  "
                      f"{p.speed / 1e6:.1f} MB/s  {eta}\033[K", end="", flush=True)
            time.sleep(0.3)
    except KeyboardInterrupt:
        p.cancel()
        print("\nStopped. Run the same command again to resume.")
        return 130
    if sys.stdout.isatty():
        print()
    if p.state != "done":
        raise ModelError(p.error or "The download was cancelled.")
    print(f"{p.name} is ready. Try: metos run {p.name}")


def cmd_list(a):
    models = library.installed()
    if not models:
        print("No models yet. See what is available with: metos search")
    for m in models:
        print(f"{m['name']:<34} {m['size_gb']:>6.1f} GB   {FIT[m['fit']]}{'   (linked)' if m['linked'] else ''}")


def cmd_search(a):
    if a.text:
        for m in library.search(a.text):
            print(f"{m['repo']:<64} {m['downloads']:>10,} downloads   {m['architecture'] or ''}")
        return
    for name, m in library.CATALOG.items():
        print(f"{name:<22} {m['params']:>5} {m['gb']:>6.1f} GB   {FIT[library.fit(m['gb'], m['streamed'])]:<22} {m['about']}")


def cmd_rm(a):
    library.remove(a.model)
    print(f"Removed {a.model}.")


def cmd_link(a):
    m = library.link(a.path, a.name)
    print(f"Linked {m['name']} ({m['size_gb']} GB). The files stay where they are.")


def show(stats):
    line = f"{stats['tokens']} tokens, {stats['tokens_per_second']:.1f} tokens/s"
    if stats.get("audits"):
        line += f", {stats['rewinds']} mistakes repaired in {stats['audits']} audits"
    print(f"\033[2m{line}\033[0m" if sys.stderr.isatty() else line, file=sys.stderr)


def cmd_run(a):
    from .runtime import Request, Runtime
    from .server import released
    rt = Runtime(a.memory)
    if library.find(a.model)["fit"] == "streamed" and not library.packed(a.model).exists():
        print("First run: repacking the experts for streaming. This takes a few minutes.", file=sys.stderr)
    if library.draft_of(a.model) and not library.drafter(a.model):
        print(f"Tip: `metos pull {a.model}` adds a small draft model that makes this one faster.", file=sys.stderr)
    print(f"Loading {a.model}...", file=sys.stderr)
    rt.load(a.model)
    history = [{"role": "system", "content": a.system}] if a.system else []

    def ask(text):
        history.append({"role": "user", "content": text})
        r = Request(list(history), a.max_tokens, a.temperature, a.top_p, audit=a.audit, careful=not a.fast, exact=a.exact)
        answer = ""
        for e in released(rt.chat(a.model, r)):
            if e["type"] == "text":
                answer += e["text"]
                print(e["text"], end="", flush=True)
            elif e["type"] == "error":
                raise ModelError(e["message"])
            else:
                print()
                show(e["stats"])
        history.append({"role": "assistant", "content": answer})

    if a.prompt:
        return ask(" ".join(a.prompt))
    if not sys.stdin.isatty():
        return ask(sys.stdin.read())
    print("Type a message, or /bye to leave.", file=sys.stderr)
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text in ("/bye", "/exit"):
            return
        if text == "/clear":
            history[:] = history[:1] if a.system else []
        elif text:
            try:
                ask(text)
            except KeyboardInterrupt:
                history.pop()
                print("\n(stopped)")


def cmd_serve(a, open_app=False):
    import uvicorn

    from .runtime import Runtime
    from .server import LOCAL, create_app
    url = f"http://localhost:{a.port}"
    if open_app:
        import threading
        import webbrowser
        threading.Timer(1.0, webbrowser.open, [url]).start()
    print(f"Metos {__version__}\n  App     {url}\n  OpenAI  {url}/v1\n  Ollama  {url}/api\nPress Ctrl+C to stop.")
    uvicorn.run(create_app(Runtime(a.memory), LOCAL), host="127.0.0.1", port=a.port, log_level="warning",
                timeout_graceful_shutdown=2)


def cmd_bench(a):
    """Same prompts through each mode, so the numbers can be compared."""
    from .runtime import Request, Runtime
    prompts = ["Write a Python function that merges overlapping intervals, with tests.",
               "Explain how a refrigerator moves heat, step by step.",
               "Write a short story about a lighthouse keeper who finds a map."]
    rt = Runtime(a.memory)
    rt.load(a.model)
    about = rt.status()
    print(f"{a.model} on {library.memory_gb():.0f} GB, {about['engine']} engine"
          + (f", {about['resident_share']:.1%} of experts in memory" if "resident_share" in about else ""))
    modes = [("metos", {}), ("fast", {"careful": False})] if about["engine"] == "metos" else [("mlx-lm", {})]
    if a.exact and about["engine"] == "metos":
        modes.append(("every expert", {"exact": True}))
    print(f"{'mode':<14}{'tokens/s':>10}{'second looks':>14}{'ready in time':>15}{'prompt s':>10}")
    for name, options in modes:
        rows = []
        for p in prompts:
            for e in rt.chat(a.model, Request([{"role": "user", "content": p}], a.tokens, **options)):
                if e["type"] == "error":
                    raise ModelError(e["message"])
                if e["type"] == "done":
                    rows.append(e["stats"])
        def total(key):
            return sum(r.get(key, 0) for r in rows)
        speed = total("tokens") / total("seconds")
        hits = total("hits") / total("picks") if total("picks") else 1
        print(f"{name:<14}{speed:>10.1f}{total('second_looks'):>14}{hits:>15.0%}{total('prompt_seconds') / len(rows):>10.1f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="metos", description=__doc__)
    p.add_argument("--version", action="version", version=f"metos {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, fn, text, *args):
        c = sub.add_parser(name, help=text, description=text)
        for flags, options in args:
            c.add_argument(*flags, **options)
        c.set_defaults(fn=fn)
        return c

    model = (["model"], dict(help="short name, or a Hugging Face id like org/model"))
    memory = (["--memory"], dict(type=float, metavar="GB", help="memory for resident experts"))
    port = (["--port"], dict(type=int, default=7117))
    add("app", lambda a: cmd_serve(a, True), "open the app in your browser", port, memory)
    add("pull", cmd_pull, "download a model", model)
    add("run", cmd_run, "chat with a model in the terminal", model, (["prompt"], dict(nargs="*")), memory,
        (["--system"], dict()), (["--max-tokens"], dict(type=int, default=2048)),
        (["--temperature"], dict(type=float, default=0.0)), (["--top-p"], dict(type=float, default=1.0)),
        (["--fast"], dict(action="store_true", help="no second looks: faster, more mistakes")),
        (["--audit"], dict(action="store_true", help="check the answer against every expert (slow)")),
        (["--exact"], dict(action="store_true", help="use every expert for every token (slow)")))
    add("serve", cmd_serve, "start the server for other apps", port, memory)
    add("list", cmd_list, "show the models on this Mac")
    add("search", cmd_search, "show the catalogue, or search Hugging Face", (["text"], dict(nargs="?")))
    add("link", cmd_link, "use a model folder you already have", (["path"], dict()), (["--name"], dict()))
    add("rm", cmd_rm, "remove a model", model)
    add("bench", cmd_bench, "measure speed on this Mac", model, memory, (["--tokens"], dict(type=int, default=256)),
        (["--exact"], dict(action="store_true", help="also measure the full model")))
    a = p.parse_args(argv)
    try:
        return a.fn(a) or 0
    except ModelError as e:
        print(f"metos: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
