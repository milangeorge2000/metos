"""Server, runtime and library, driven by the tiny checkpoint."""
import json

import pytest
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

import tiny
from metos import library, runtime, server
from metos.library import ModelError


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    source, home = tmp_path_factory.mktemp("ckpt"), tmp_path_factory.mktemp("home")
    tiny.write(source)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    old = library.MODELS, library.fit, library.HOME
    library.HOME = tmp_path_factory.mktemp("cache")
    library.MODELS, library.fit = home, lambda gb, streamable: "streamed"
    library.link(source, "test/tiny")
    rt = runtime.Runtime(memory_gb=0.0015)
    with TestClient(server.create_app(rt, {"testserver"})) as c:
        c.rt = rt
        yield c
    library.MODELS, library.fit, library.HOME = old


BODY = {"model": "test/tiny", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 70, "audit": True}


def replay(events):
    text = ""
    for e in events:
        if e["type"] == "text":
            text += e["text"]
        elif e["type"] == "rewind":
            text = text[:e["keep"]]
    return text


def test_chat_and_apis_agree(client):
    raw = client.post("/metos/chat", json=BODY)
    events = [json.loads(x) for x in raw.text.splitlines()]
    assert events[-1]["type"] == "done", events[-1]
    text = replay(events)
    assert text and events[-1]["stats"]["audits"] > 0
    whole = client.post("/v1/chat/completions", json=BODY).json()
    assert whole["object"] == "chat.completion" and whole["usage"]["completion_tokens"] == 70
    streamed = client.post("/v1/chat/completions", json={**BODY, "stream": True}).text
    assert streamed.strip().endswith("data: [DONE]")
    parts = [json.loads(x[6:]) for x in streamed.splitlines() if x.startswith("data: {")]
    assert "".join(p["choices"][0]["delta"].get("content", "") for p in parts)
    ollama = client.post("/api/chat", json={"model": "test/tiny", "messages": BODY["messages"], "options": {"num_predict": 20}})
    last = json.loads(ollama.text.splitlines()[-1])
    assert last["done"] and last["eval_count"] == 20
    assert client.get("/metos/status").json()["model"]["repo"] == "test/tiny"


def test_released_text_is_never_taken_back():
    events = [{"type": "prompt", "seconds": 0, "audited": True}, {"type": "text", "text": "good bad"}, {"type": "rewind", "keep": 5},
              {"type": "text", "text": "fix"}, {"type": "verified", "chars": 8}, {"type": "text", "text": "!"},
              {"type": "done", "reason": "stop", "stats": {}}]
    assert "".join(e.get("text", "") for e in server.released(events)) == "good fix!"


def test_bad_requests_get_clear_answers(client):
    assert client.post("/metos/chat", json={"model": "org/none", "messages": BODY["messages"]}).status_code == 404
    assert client.post("/metos/chat", json={"model": "test/tiny", "messages": []}).status_code == 400
    assert client.post("/metos/chat", json={**BODY, "temperature": "hot"}).status_code == 400
    assert client.post("/metos/chat", content="{oops").status_code == 400
    assert client.post("/metos/chat", json={"messages": []}).status_code == 400
    assert client.post("/metos/pull", json={"model": "../../etc"}).status_code == 400


def test_other_websites_are_refused(client):
    assert client.get("/metos/status", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/metos/status", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/").status_code == 200


def test_removing_a_linked_model_keeps_its_files(tmp_path, monkeypatch):
    source, home = tmp_path / "mine", tmp_path / "home"
    source.mkdir()
    tiny.write(source)
    monkeypatch.setattr(library, "MODELS", home)
    monkeypatch.setattr(library, "HOME", tmp_path)
    library.link(source)
    assert [m["repo"] for m in library.installed()] == ["local/mine"]
    library.remove("local/mine")
    assert library.installed() == [] and (source / "model.safetensors").exists()
    with pytest.raises(ModelError):
        library.remove("local/mine")
    for bad in ("..", "a/../b", "/etc/passwd", "a/b/c", ""):
        with pytest.raises(ModelError):
            library.repo_of(bad)


def test_a_failed_download_is_not_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "MODELS", tmp_path)
    partial = tmp_path / "org" / "half"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}")
    assert library.installed() == []


def test_draft_model_belongs_to_its_model(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "HOME", tmp_path)
    monkeypatch.setattr(library, "MODELS", tmp_path / "models")
    assert library.draft_of("qwen3:4b") is None
    folder = library.draft_of("qwen3-coder-next")[2]
    folder.mkdir(parents=True)
    assert library.drafter("qwen3-coder-next") is None  # not finished yet
    (folder / library.MANIFEST).write_text("{}")
    assert library.drafter("qwen3-coder-next") == folder
    model = library.folder("qwen3-coder-next")
    model.mkdir(parents=True)
    library.remove("qwen3-coder-next")
    assert not folder.exists() and not model.exists()
