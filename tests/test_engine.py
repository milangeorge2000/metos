import mlx.core as mx
import numpy as np
import pytest

import tiny
from metos.engine import Engine, Settings



@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny")
    return folder, tiny.write(folder)


def engine(folder, share):
    probe = Engine(folder, memory_gb=1)
    size = probe.file.expert_bytes
    probe.close()
    return Engine(folder, memory_gb=share * 8 * 32 * size / 1e9 + 1e-9)


def greedy(model, prompt, n):
    cache, out = model.make_cache(), []
    logits = model(mx.array(prompt)[None], cache=cache)
    for _ in range(n):
        out.append(int(mx.argmax(logits[0, -1]).item()))
        logits = model(mx.array([[out[-1]]]), cache=cache)
    return out


def run(e, prompt, n, **settings):
    text, stats = [], None
    for kind, value in e.generate(prompt, n, settings=Settings(**settings)):
        if kind == "token":
            text.append(value)
        elif kind == "rewind":
            del text[value:]
        elif kind == "done":
            stats = value
    return text, stats


PROMPT = [int(i) for i in np.random.default_rng(1).integers(0, 256, 12)]


@pytest.mark.parametrize("share", [1.0, 0.3])
def test_full_pass_matches_mlx_lm(checkpoint, share):
    folder, ref = checkpoint
    e = engine(folder, share)
    ours, theirs = e.model.make_cache(), ref.make_cache()
    for tokens in (PROMPT, [5], [9], PROMPT[:7]):
        got = e.exact(tokens, ours)
        want = ref(mx.array(tokens)[None], cache=theirs)[0]
        assert (mx.abs(got - want).max() / mx.abs(want).max()).item() < 2e-3
    e.close()


def test_everything_resident_changes_nothing(checkpoint):
    folder, ref = checkpoint
    e = engine(folder, 1.0)
    for li in range(e.layers):  # load every expert
        e.exact(list(range(256)), e.model.make_cache())
    text, stats = run(e, PROMPT, 60)
    assert stats.hits == stats.picks
    assert text == greedy(ref, PROMPT, 60)
    e.close()


def test_audit_repairs_missing_experts(checkpoint):
    """With zero tolerance the audited text must equal the full model's own text."""
    folder, ref = checkpoint
    want = greedy(ref, PROMPT, 80)
    e = engine(folder, 0.3)
    unaudited, _ = run(e, PROMPT, 80)
    e.close()
    e = engine(folder, 0.3)
    text, stats = run(e, PROMPT, 80, audit=True, window=16, tolerance=0.9999)
    e.close()
    assert unaudited != want, "the test needs skipping to actually cause errors"
    assert stats.rewinds > 0
    assert text == want


def test_slots_hold_what_the_table_says(checkpoint):
    folder, _ = checkpoint
    e = engine(folder, 0.3)
    run(e, PROMPT, 100, audit=True, window=16)
    run(e, PROMPT, 60)
    from metos.store import Slots
    check = Slots(e.file, 1)
    seen = 0
    for flat in np.flatnonzero(e.table):
        layer, expert = divmod(int(flat), e.experts)
        slot = e.table[layer, expert]
        assert e.owner[slot] == flat
        e.file.read_into(layer, expert, check, 0)
        for key in check.views:
            assert np.array_equal(e.slots.views[key][slot], check.views[key][0])
        seen += 1
    assert seen + len(e.free) == len(e.owner) - 1
    assert len(set(e.table[e.table > 0].tolist())) == seen
    e.close()


def test_sampling_and_stop(checkpoint):
    folder, ref = checkpoint
    e = engine(folder, 0.3)
    first = greedy(ref, PROMPT, 10)
    text, _ = run(e, PROMPT, 10, exact=True)
    assert text == first
    out = [v for k, v in e.generate(PROMPT, 50, temperature=0.8, top_p=0.9) if k == "token"]
    assert out and all(0 <= t < 256 for t in out)
    stop = first[3]
    out = [v for k, v in e.generate(PROMPT, 50, stop=[stop], settings=Settings(exact=True)) if k == "token"]
    assert out == first[:first.index(stop) + 1]
    e.close()


def test_packed_experts_match(checkpoint, tmp_path):
    """Same bits, so repacking must change nothing."""
    from metos.pack import pack
    folder, ref = checkpoint
    packed = pack(folder, tmp_path / "tiny.experts", bits=4)
    probe = Engine(folder, memory_gb=1)
    size = probe.file.expert_bytes
    probe.close()
    e = Engine(folder, memory_gb=0.4 * 8 * 32 * size / 1e9, packed=packed)
    ours, theirs = e.model.make_cache(), ref.make_cache()
    for tokens in (PROMPT[:3], [5], [9, 4]):
        got = e.exact(tokens, ours)
        want = ref(mx.array(tokens)[None], cache=theirs)[0]
        assert (mx.abs(got - want).max() / mx.abs(want).max()).item() < 2e-3
    for flat in np.flatnonzero(e.table):
        assert e.owner[e.table.flat[flat]] == flat
    e.close()


def test_drafts_never_change_the_text(checkpoint):
    """Repeated text invites drafts. Right or wrong, they may only change the speed."""
    folder, _ = checkpoint
    e = engine(folder, 1.0)
    e.exact(list(range(256)), e.model.make_cache())
    prompt = (PROMPT[:6] * 5)[:-1]
    plain, _ = run(e, prompt, 60, draft=0, careful=0)
    # The tiny model's own text rarely repeats, so feed it guesses that are right half the time.
    from metos import engine as module
    class Planted(module.Lookup):
        def guess(self, n):
            at = len(self.history) - len(prompt)
            right = plain[at:at + n]
            return [t if (at + i) % 5 else (t + 1) % 256 for i, t in enumerate(right)]
    old, module.Lookup = module.Lookup, Planted
    try:
        drafted, stats = run(e, prompt, 60, draft=3, careful=0)
        looked, stats2 = run(e, prompt, 60, draft=3, careful=0.99)
    finally:
        module.Lookup = old
    assert drafted == plain and looked == plain
    assert 0 < stats.accepted < stats.drafted
    assert stats2.second_looks > 0
    e.close()


def test_state_can_go_back_to_any_token(checkpoint):
    folder, _ = checkpoint
    e = engine(folder, 1.0)
    e.exact(list(range(256)), e.model.make_cache())
    block = [7, 3, 9, 4]
    for kept in range(5):
        a, b = e.model.make_cache(), e.model.make_cache()
        for c in (a, b):
            e.exact(PROMPT, c)
        mx.eval(e.forward(block, a)[0])
        e._keep(a, 4, kept)
        for token in block[:kept]:
            mx.eval(e.forward([token], b)[0])
        x, y = e.forward([5], a)[0], e.forward([5], b)[0]
        assert (mx.abs(x - y).max() / mx.abs(y).max()).item() < 2e-3, kept
    e.close()
