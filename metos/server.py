"""Local server: the app, an OpenAI-style API, and the Ollama calls most tools use."""
import contextlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import __version__, library
from .library import ModelError
from .runtime import Request, Runtime

PORT = 7117
LOCAL = {"localhost", "127.0.0.1", "::1"}
UI = Path(__file__).parent / "ui"


class LocalOnly:
    """Stops web pages on other sites from driving this server through the browser."""

    def __init__(self, app, hosts):
        self.app, self.hosts = app, hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode("latin-1") for k, v in scope["headers"]}
            host = urlparse("//" + headers.get("host", "")).hostname
            origin = headers.get("origin")
            if host not in self.hosts or (origin and urlparse(origin).hostname not in self.hosts):
                return await JSONResponse({"error": "Only local requests are allowed."}, 403)(scope, receive, send)
        await self.app(scope, receive, send)


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def released(events):
    """For clients that cannot take text back: hold text until it has passed the audit."""
    text, sent, audits = "", 0, False
    for e in events:
        kind = e["type"]
        if kind == "prompt":
            audits = e.get("audited", False)
        elif kind == "text":
            text += e["text"]
            if not audits:
                yield {"type": "text", "text": e["text"]}
                sent = len(text)
        elif kind == "rewind":
            text = text[:e["keep"]]
        elif kind == "verified" and e["chars"] > sent:
            yield {"type": "text", "text": text[sent:e["chars"]]}
            sent = e["chars"]
        elif kind == "done":
            if len(text) > sent:
                yield {"type": "text", "text": text[sent:]}
            yield e
        elif kind == "error":
            yield e


def messages_of(body):
    out = []
    for m in body.get("messages") or []:
        content = m.get("content") or ""
        if isinstance(content, list):  # OpenAI content parts
            if any(p.get("type") != "text" for p in content):
                raise ModelError("Only text input is supported.")
            content = "".join(p["text"] for p in content)
        out.append({"role": m.get("role", "user"), "content": content})
    if not out:
        raise ModelError("messages is empty.")
    return out


def request_of(body, messages, options=None):
    o = {**body, **(options or {})}
    def number(key, default, low, high):
        v = o.get(key)
        if v is None:
            return default
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not low <= v <= high:
            raise ModelError(f"{key} must be a number from {low} to {high}.")
        return v
    limit = next((o[k] for k in ("max_completion_tokens", "max_tokens", "num_predict") if o.get(k)), None)
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool)):
        raise ModelError("The token limit must be a whole number.")
    return Request(messages, max_tokens=limit if limit and limit > 0 else 2048,
                   temperature=number("temperature", 0.0, 0, 5), top_p=number("top_p", 1.0, 0, 1),
                   audit=bool(o.get("audit", False)), careful=bool(o.get("careful", True)), exact=bool(o.get("exact", False)))


def create_app(runtime=None, hosts=LOCAL):
    rt, pulls = runtime or Runtime(), {}

    def lines(events):
        """NDJSON body that stops the generation when the client leaves."""
        async def body():
            async with contextlib.aclosing(iterate_in_threadpool(events)) as it:
                async for e in it:
                    yield json.dumps(e) + "\n"
        return StreamingResponse(body(), media_type="application/x-ndjson")

    def handler(fn):
        async def run(request):
            try:
                body = {}
                if request.method in ("POST", "DELETE"):
                    raw = await request.body()
                    body = json.loads(raw) if raw else {}
                    if not isinstance(body, dict):
                        raise ModelError("The request body must be a JSON object.")
                result = await run_in_threadpool(fn, request, body)
                return result if hasattr(result, "status_code") else JSONResponse(result)
            except json.JSONDecodeError:
                return JSONResponse({"error": "The request body is not valid JSON."}, 400)
            except KeyError as e:
                return JSONResponse({"error": f"Missing field: {e.args[0]}"}, 400)
            except ModelError as e:
                missing = "not on this Mac" in str(e)
                return JSONResponse({"error": str(e)}, 404 if missing else 400)
        return run

    def text_of(events):
        text, end = "", {}
        for e in released(events):
            if e["type"] == "text":
                text += e["text"]
            elif e["type"] == "error":
                raise ModelError(e["message"])
            else:
                end = e
        return text, end

    # ---- the app ----------------------------------------------------------

    def status(request, body):
        return {**rt.status(), "version": __version__, "pulls": [p.status() for p in pulls.values()]}

    def models(request, body):
        have = {m["repo"] for m in library.installed()}
        catalog = [dict(name=n, installed=m["repo"] in have, fit=library.fit(m["gb"], m["streamed"]), **m)
                   for n, m in library.CATALOG.items()]
        return {"installed": library.installed(), "catalog": catalog}

    def search(request, body):
        try:
            return {"models": library.search(request.query_params.get("q", "")[:100])}
        except Exception:
            raise ModelError("Could not reach Hugging Face. Check your internet connection.")

    def start_pull(name):
        repo = library.repo_of(name)
        if repo not in pulls or not pulls[repo].active:
            pulls[repo] = library.Pull(name)
        return pulls[repo]

    def pull(request, body):
        return start_pull(body["model"]).status()

    def cancel(request, body):
        repo = library.repo_of(body["model"])
        if repo in pulls:
            pulls[repo].cancel()
        return {"ok": True}

    def load(request, body):
        return rt.load(body["model"])

    def unload(request, body):
        rt.unload()
        return {"ok": True}

    def remove(request, body):
        repo = library.repo_of(body.get("model") or body["name"])
        if rt.model and rt.model["repo"] == repo:
            rt.unload()
        library.remove(repo)
        pulls.pop(repo, None)
        return {"ok": True}

    def chat(request, body):
        library.find(body["model"])
        return lines(rt.chat(body["model"], request_of(body, messages_of(body))))

    # ---- OpenAI -----------------------------------------------------------

    def v1_models(request, body):
        return {"object": "list", "data": [dict(id=m["name"], object="model", created=int(m["modified"]),
                                                owned_by=m["repo"].split("/")[0]) for m in library.installed()]}

    def v1_chat(request, body):
        library.find(body["model"])
        events = rt.chat(body["model"], request_of(body, messages_of(body)))
        base = dict(id=f"chatcmpl-{uuid.uuid4().hex}", created=int(time.time()), model=body["model"])

        def usage(end):
            s = end.get("stats", {})
            p, c = s.get("prompt_tokens", 0), s.get("tokens", 0)
            return dict(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)

        if not body.get("stream"):
            text, end = text_of(events)
            return {**base, "object": "chat.completion", "usage": usage(end), "choices": [dict(
                index=0, message=dict(role="assistant", content=text), finish_reason=end.get("reason", "stop"))]}

        def sse():
            def chunk(delta, reason=None, **more):
                return "data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [dict(
                    index=0, delta=delta, finish_reason=reason)], **more}) + "\n\n"
            yield chunk({"role": "assistant", "content": ""})
            for e in released(events):
                if e["type"] == "text":
                    yield chunk({"content": e["text"]})
                elif e["type"] == "error":
                    yield "data: " + json.dumps({"error": {"message": e["message"]}}) + "\n\n"
                else:
                    yield chunk({}, e["reason"], usage=usage(e))
            yield "data: [DONE]\n\n"
        return StreamingResponse(iterate_in_threadpool(sse()), media_type="text/event-stream")

    # ---- Ollama -----------------------------------------------------------

    def tags(request, body):
        return {"models": [dict(
            name=m["name"], model=m["name"], size=int(m["size_gb"] * 1e9), digest="",
            modified_at=datetime.fromtimestamp(m["modified"], timezone.utc).isoformat(),
            details=dict(format="mlx", family=m["architecture"], quantization_level=f"{m['bits']}-bit"))
            for m in library.installed()]}

    def ollama(kind):
        def run(request, body):
            library.find(body["model"])
            messages = messages_of(body) if kind == "chat" else [
                *([{"role": "system", "content": body["system"]}] if body.get("system") else []),
                {"role": "user", "content": body.get("prompt", "")}]
            events = rt.chat(body["model"], request_of({}, messages, body.get("options")))

            def shape(text, **more):
                part = {"message": {"role": "assistant", "content": text}} if kind == "chat" else {"response": text}
                return {"model": body["model"], "created_at": now(), **part, "done": False, **more}

            def last(text, end):
                s = end.get("stats", {})
                return shape(text, done=True, done_reason=end.get("reason", "stop"),
                             prompt_eval_count=s.get("prompt_tokens", 0), eval_count=s.get("tokens", 0),
                             eval_duration=int(s.get("seconds", 0) * 1e9))
            if body.get("stream", True) is False:
                text, end = text_of(events)
                return last(text, end)
            return lines(shape(e["text"]) if e["type"] == "text" else {"error": e["message"]}
                         if e["type"] == "error" else last("", e) for e in released(events))
        return run

    def ollama_pull(request, body):
        p = start_pull(body.get("model") or body["name"])

        def progress():
            while p.active:
                yield {"status": "pulling", "total": p.total, "completed": p.done}
                time.sleep(0.5)
            yield {"status": "success"} if p.state == "done" else {"error": p.error or p.state}
        if body.get("stream", True) is False:
            return list(progress())[-1]
        return lines(progress())

    def running(request, body):
        return {"models": [dict(name=rt.model["name"], model=rt.model["name"])] if rt.model else []}

    @contextlib.asynccontextmanager
    async def life(app):
        yield
        for p in pulls.values():
            p.cancel()  # partial files stay, so the next pull resumes

    def route(path, fn, *methods):
        return Route(path, handler(fn), methods=methods or ["GET"])

    return Starlette(lifespan=life, middleware=[Middleware(LocalOnly, hosts=hosts)], routes=[
        route("/metos/status", status), route("/metos/models", models), route("/metos/search", search),
        route("/metos/pull", pull, "POST"), route("/metos/cancel", cancel, "POST"),
        route("/metos/load", load, "POST"), route("/metos/unload", unload, "POST"),
        route("/metos/delete", remove, "POST"), route("/metos/chat", chat, "POST"),
        route("/v1/models", v1_models), route("/v1/chat/completions", v1_chat, "POST"),
        route("/api/version", lambda r, b: {"version": __version__}), route("/api/tags", tags),
        route("/api/ps", running), route("/api/chat", ollama("chat"), "POST"),
        route("/api/generate", ollama("generate"), "POST"), route("/api/pull", ollama_pull, "POST"),
        route("/api/delete", remove, "DELETE"),
        Mount("/", StaticFiles(directory=UI, html=True)),
    ])
