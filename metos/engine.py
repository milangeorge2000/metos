"""Metos engine: load ahead, look twice.

Look ahead    A token's path through the model cannot be known in advance, but it can be
              guessed: before the GPU starts a few layers, the routers of the next few are run
              on the state so far, and the experts they are confident about are read from the
              SSD while the GPU works. Picks that still are not in memory are skipped.
Second look   When the model is unsure about a token, that one token is computed again with
              everything the routers ask for loaded first.
Drafts        A small draft model guesses the next few tokens and one pass checks them all. If
              there is no draft model, text that repeats earlier text is guessed from it.
Audit         Optional. Every stretch is recomputed with every expert, and the text is cut back
              to the first token the full model finds implausible.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3_next
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

from .draft import Drafter
from .store import ExpertFile, PackedFile, Slots

ARCHITECTURES = {"qwen3_next": qwen3_next}
SCRATCH = 32  # experts per transient batch while auditing


def supports(path):
    config = json.loads((Path(path) / "config.json").read_text())
    return config.get("model_type") in ARCHITECTURES and "quantization" in config


@dataclass
class Settings:
    careful: float = 0.5      # tokens less certain than this get a second look; 0 = never
    warm: int = 16            # first tokens of an answer load everything the routers ask for
    draft: int = 3            # most tokens to guess ahead; 0 = never
    hope: float = 0.5         # guess on while the whole guess is at least this likely to hold
    least: float = 0.03       # router weight that makes a guess worth loading
    audit: bool = False
    window: int = 64          # tokens between audits
    tolerance: float = 0.3    # an audit rejects tokens less than this x as likely as the favourite
    exact: bool = False       # every expert for every token (slow, reference quality)


@dataclass
class Stats:
    prompt_tokens: int = 0
    prompt_seconds: float = 0.0
    tokens: int = 0           # tokens that stayed in the answer
    seconds: float = 0.0      # everything after the prompt
    passes: int = 0
    second_looks: int = 0
    drafted: int = 0
    accepted: int = 0
    loads: int = 0
    hits: int = 0             # strong picks that were in memory in time
    picks: int = 0
    audits: int = 0
    rewinds: int = 0
    audit_seconds: float = 0.0
    audit_loads: int = 0

    def summary(self):
        d = dict(self.__dict__)
        d["tokens_per_second"] = self.tokens / self.seconds if self.seconds else 0.0
        d["prompt_tokens_per_second"] = self.prompt_tokens / self.prompt_seconds if self.prompt_seconds else 0.0
        d["hit_rate"] = self.hits / self.picks if self.picks else 1.0
        return d


class Engine:
    def __init__(self, path, memory_gb=6.0, workers=16, packed=None, drafter=None):
        path = Path(path)
        self.config = json.loads((path / "config.json").read_text())
        arch = ARCHITECTURES[self.config["model_type"]]
        q = self.config["quantization"]
        self.bits, self.group = q["bits"], q["group_size"]
        self.layers, self.experts = self.config["num_hidden_layers"], self.config["num_experts"]
        self.k = self.config["num_experts_per_tok"]
        self.file = PackedFile(packed) if packed else ExpertFile(path)
        self.expert_bits, self.expert_group = self.file.bits or self.bits, self.file.group or self.group
        self.model = self._load_model(arch, path, q)
        everything = self.layers * self.experts
        count = min(int(memory_gb * 1e9 // self.file.expert_bytes), everything)
        least = 2 * self.layers * self.k
        if count < least:
            raise ValueError(f"This model needs at least {least * self.file.expert_bytes / 1e9:.1f} GB "
                             f"for its experts, and it was given {memory_gb} GB.")
        self.slots = Slots(self.file, count + 1)  # slot 0 stays empty: it means "absent"
        self.scratch = [Slots(self.file, SCRATCH) for _ in range(2)]
        self.table = np.zeros((self.layers, self.experts), np.uint32)
        self.owner = np.full(count + 1, -1, np.int64)
        self.free = list(range(count, 0, -1))
        self.score = np.zeros(everything)
        self.decay = 0.5 ** (1 / 32)
        self.missed = np.zeros(everything, bool)  # strong picks the last pass had to do without
        self.pool = ThreadPoolExecutor(workers)
        self.drafter = Drafter(drafter) if drafter else None
        self.taps = self.drafter.taps if drafter else ()  # layers whose output it reads
        self.tapped = []
        self.trace = {}  # what the recurrent layers saw in the last pass

    def _load_model(self, arch, path, q):
        model = arch.Model(arch.ModelArgs.from_dict(self.config))
        for layer in model.model.layers:
            layer.mlp.switch_mlp = nn.Identity()
        weights = {}
        for file in sorted(path.glob("*.safetensors")):
            weights.update({k: v for k, v in mx.load(str(file)).items() if ".switch_mlp." not in k})
        nn.quantize(model, group_size=self.group, bits=self.bits,
                    class_predicate=lambda name, m: q[name] if name in q else f"{name}.scales" in weights)
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model

    @property
    def resident_share(self):
        return (len(self.owner) - 1) / (self.layers * self.experts)

    # ---- expert arithmetic -------------------------------------------------

    def multiply(self, x, slots, idx):
        def apply(v, proj):
            return mx.gather_qmm(
                v, slots.w[proj, "weight"], slots.w[proj, "scales"], slots.w[proj, "biases"],
                rhs_indices=idx, transpose=True, group_size=self.expert_group, bits=self.expert_bits)
        return apply(swiglu(apply(x, "gate_proj"), apply(x, "up_proj")), "down_proj")

    # ---- one pass with look-ahead loading ----------------------------------

    def forward(self, tokens, caches, stats=None, group=4, load=6, least=0.0, meanwhile=None):
        """One pass over `tokens` that hardly ever waits for the SSD.

        Before the GPU starts a group of layers, the routers of the *next* group are run on
        the state so far. Their guesses are loaded while the GPU works through this group.
        Returns the logits of every position, not evaluated yet, and the true routes.
        """
        m, n = self.model.model, len(tokens)
        h = m.embed_tokens((tokens if isinstance(tokens, mx.array) else mx.array(tokens))[None])
        full = create_attention_mask(h, caches[m.fa_idx])
        self.score *= self.decay ** n
        self.tapped = []
        routes, groups = [], [range(i, min(i + group, self.layers)) for i in range(0, self.layers, group)]
        ahead = self._guess(h, groups[0], load)
        mx.async_eval(ahead)
        if meanwhile:
            meanwhile()
        for g, layers in enumerate(groups):
            # Waiting for this guess also means every group before the previous one is done.
            self._load_guess(layers, ahead, least, groups[g - 1] if g else (), stats)
            table = mx.array(self.table[layers.start:layers.stop])
            if g + 1 < len(groups):
                ahead = self._guess(h, groups[g + 1], load)
                mx.async_eval(ahead)
            for li in layers:
                layer = m.layers[li]
                y = layer.input_layernorm(h)
                h = h + (self._recurrent(li, y, caches[li]) if layer.is_linear else layer.self_attn(y, full, caches[li]))
                x = layer.post_attention_layernorm(h)
                gates = mx.softmax(layer.mlp.gate(x), axis=-1, precise=True)
                ids = mx.argpartition(gates, kth=-self.k, axis=-1)[..., -self.k:]
                p = mx.take_along_axis(gates, ids, axis=-1)
                slot = table[li - layers.start][ids]
                w = p * (slot > 0) / p.sum(-1, keepdims=True)
                routes += [ids[0], p[0].astype(mx.float32), slot[0]]
                y = self.multiply(mx.expand_dims(x, (-2, -3)), self.slots, slot).squeeze(-2)
                y = (y * w[..., None].astype(x.dtype)).sum(-2)
                h = h + y + mx.sigmoid(layer.mlp.shared_expert_gate(x)) * layer.mlp.shared_expert(x)
                if li in self.taps:
                    self.tapped.append(h[0])
            mx.async_eval(h, [caches[li].state for li in layers])
        logits = self.model.lm_head(m.norm(h))[0]
        mx.async_eval(logits, routes)
        return logits, routes

    def _recurrent(self, li, x, cache):
        """A gated delta layer that remembers its inputs, so its state after any token of the
        pass can be worked out later. Same arithmetic as mlx-lm's Qwen3NextGatedDeltaNet."""
        net, (_, n, _) = self.model.model.layers[li].linear_attn, x.shape
        q, k, v, z, b, a = net.fix_query_key_value_ordering(net.in_proj_qkvz(x), net.in_proj_ba(x))
        past, state = cache[0], cache[1]
        if past is None:
            past = mx.zeros((1, net.conv_kernel_size - 1, net.conv_dim), dtype=x.dtype)
        seen = mx.concatenate([past, mx.concatenate([t.reshape(1, n, -1) for t in (q, k, v)], axis=-1)], axis=1)
        out = mx.split(nn.silu(net.conv1d(seen)), [net.key_dim, 2 * net.key_dim], -1)
        q, k = (t.reshape(1, n, net.num_k_heads, net.head_k_dim) for t in out[:2])
        v = out[2].reshape(1, n, net.num_v_heads, net.head_v_dim)
        q, k = qwen3_next.normalize_qk(q, k, inv_scale=net.head_k_dim ** -0.5, eps=1e-6)
        self.trace[li] = seen, (q, k, v, a, b), state
        y, cache[1] = qwen3_next.gated_delta_update(q, k, v, a, b, net.A_log, net.dt_bias, state, None)
        cache[0] = mx.contiguous(seen[:, n:])
        return net.out_proj(net.norm(y, z).reshape(1, n, -1))

    def _keep(self, caches, n, kept):
        """Takes the state back to just after the first `kept` of the `n` tokens of the last pass."""
        if kept == n:
            return
        for li, c in enumerate(caches):
            if hasattr(c, "offset"):
                c.offset -= n - kept  # later entries are overwritten
                continue
            seen, inputs, state = self.trace[li]
            net = self.model.model.layers[li].linear_attn
            c[0] = mx.contiguous(seen[:, kept:kept + net.conv_kernel_size - 1])
            c[1] = qwen3_next.gated_delta_update(*(t[:, :kept] for t in inputs), net.A_log, net.dt_bias,
                                                 state, None)[1] if kept else state

    def _guess(self, h, layers, load):
        """(expert ids, router weights) the coming layers would pick from the state so far."""
        ids, ps = [], []
        for li in layers:
            layer = self.model.model.layers[li]
            gates = mx.softmax(layer.mlp.gate(layer.post_attention_layernorm(h))[0].astype(mx.float32), axis=-1)
            top = mx.argpartition(gates, kth=-load, axis=-1)[..., -load:]
            ids.append(top)
            ps.append(mx.take_along_axis(gates, top, axis=-1))
        return mx.stack(ids), mx.stack(ps)

    def _load_guess(self, layers, ahead, least, running, stats):
        mx.eval(ahead)
        flat = np.array(ahead[0]).astype(np.int64)
        flat += np.arange(layers.start, layers.stop)[:, None, None] * self.experts
        if least:
            flat = flat[np.array(ahead[1]) >= least]
        lo, hi = layers.start * self.experts, layers.stop * self.experts
        # An expert that was missed is likely to be picked again soon, so it is fetched as well.
        wanted = np.union1d(flat, np.flatnonzero(self.missed[lo:hi]) + lo)
        self.missed[lo:hi] = False
        need = wanted[self.table.flat[wanted] == 0]
        if not len(need):
            return
        self._place(need, (*running, *layers))
        if stats is not None:
            stats.loads += len(need)

    def _place(self, need, busy_layers):
        """Reads experts into slots, replacing the least used ones of layers that are idle."""
        places = [self.free.pop() for _ in range(min(len(need), len(self.free)))]
        short = len(need) - len(places)
        if short:
            held = self.owner[1:]
            values = np.where(held >= 0, self.score[held], np.inf)
            values[np.isin(held // self.experts, busy_layers)] = np.inf
            out = np.argpartition(values, short - 1)[:short] + 1
            self.table.flat[self.owner[out]] = 0
            self.owner[out] = -1
            places += out.tolist()
        jobs = [j for f, s in zip(need, places)
                for j in self.file.submit(self.pool, *map(int, divmod(f, self.experts)), self.slots, s)]
        for job in jobs:
            job.result()
        self.table.flat[need] = places
        self.owner[places] = need

    def learn(self, routes, stats=None, strong=6, least=0.03):
        """Counts the experts that were really picked. Returns the weight missed per token."""
        ids = np.stack([np.array(r) for r in routes[0::3]]).astype(np.int64)
        p = np.stack([np.array(r) for r in routes[1::3]])
        have = np.stack([np.array(r) for r in routes[2::3]]) > 0
        flat = ids + np.arange(self.layers)[:, None, None] * self.experts
        np.add.at(self.score, flat, 1.0)
        self.missed[flat[~have & (p >= least)]] = True
        if stats is not None:
            rank = np.argsort(np.argsort(-p, axis=-1), axis=-1) < strong
            stats.hits += int(have[rank].sum())
            stats.picks += int(rank.sum())
        return ((p * ~have).sum(-1) / p.sum(-1)).mean(0)

    # ---- the full model, many tokens at once -------------------------------

    def exact(self, tokens, caches, stats=None):
        """Runs `tokens` with every expert the router asks for. Returns their logits."""
        m = self.model.model
        h = m.embed_tokens(mx.array(tokens)[None])
        ssm = create_ssm_mask(h, caches[m.ssm_idx])
        full = create_attention_mask(h, caches[m.fa_idx])
        n = len(tokens)
        fade = self.decay ** np.arange(n - 1, -1, -1)
        self.score *= self.decay ** n
        self.tapped = []
        for li, layer in enumerate(m.layers):
            attn = layer.linear_attn if layer.is_linear else layer.self_attn
            h = h + attn(layer.input_layernorm(h), ssm if layer.is_linear else full, caches[li])
            x = layer.post_attention_layernorm(h)[0]
            gates = mx.softmax(layer.mlp.gate(x), axis=-1, precise=True)
            ids = mx.argpartition(gates, kth=-self.k, axis=-1)[..., -self.k:]
            p = mx.take_along_axis(gates, ids, axis=-1)
            w = (p / p.sum(-1, keepdims=True)).astype(x.dtype)
            mx.eval(h, x, ids, w)
            picks = np.array(ids).astype(np.int64)
            np.add.at(self.score, picks + li * self.experts, np.broadcast_to(fade[:, None], picks.shape))
            y = self._all_experts(x, li, picks, w, stats)
            h = h + (y + mx.sigmoid(layer.mlp.shared_expert_gate(x)) * layer.mlp.shared_expert(x))[None]
            mx.eval(h, caches[li].state)
            if li in self.taps:
                self.tapped.append(h[0])
        return self.model.lm_head(m.norm(h))[0]

    def _all_experts(self, x, li, picks, w, stats):
        rows = np.broadcast_to(np.arange(len(picks))[:, None], picks.shape).ravel()
        flat, w = picks.ravel(), w.reshape(-1)
        out = mx.zeros_like(x)

        def add(out, chosen, slots, slot_of):
            sel = np.flatnonzero(chosen)
            if not len(sel):
                return out
            r = mx.array(rows[sel])
            y = self.multiply(x[r][:, None], slots, mx.array(slot_of[flat[sel]].astype(np.uint32)))[:, 0]
            return out.at[r].add(y * w[mx.array(sel)][:, None])

        need = np.unique(flat)
        absent = need[self.table[li][need] == 0]
        if stats is not None:
            stats.audit_loads += len(absent)
        # Free slots are filled first, so reading the prompt also warms the memory up.
        keep = min(len(absent), len(self.free))
        if keep:
            jobs = []
            for e in absent[:keep]:
                slot = self.free.pop()
                jobs.append((int(e), slot, self.pool.submit(self.file.read_into, li, int(e), self.slots, slot)))
            for e, slot, job in jobs:
                job.result()
                self.table[li, e], self.owner[slot] = slot, li * self.experts + e
            absent = absent[keep:]
        out = add(out, self.table[li][flat] > 0, self.slots, self.table[li])

        batches = [absent[i:i + SCRATCH] for i in range(0, len(absent), SCRATCH)]
        def fetch(i):
            return [self.pool.submit(self.file.read_into, li, int(e), self.scratch[i % 2], s)
                    for s, e in enumerate(batches[i])]
        jobs = fetch(0) if batches else []
        for i, batch in enumerate(batches):
            for job in jobs:
                job.result()
            where = np.zeros(self.experts, np.int64)
            where[batch] = np.arange(len(batch))
            out = add(out, np.isin(flat, batch), self.scratch[i % 2], where)
            mx.async_eval(out)
            # The other scratch half is idle: its batch was evaluated one round ago.
            jobs = fetch(i + 1) if i + 1 < len(batches) else []
            mx.eval(out)
        return out

    # ---- generation --------------------------------------------------------

    def _snapshot(self, caches):
        def clone(v):
            if isinstance(v, (list, tuple)):
                return type(v)(clone(i) for i in v)
            return mx.array(v) if isinstance(v, mx.array) else v
        new = self.model.make_cache()
        for a, b in zip(new, caches):
            a.state = clone(b.state)
        mx.eval([c.state for c in new])
        return new

    def _fast(self, history, caches, limit, stop, sample, s, stats):
        """Yields up to `limit` new tokens and their probabilities. `history` ends with the last
        token, which `caches` has not seen, and is extended here."""
        def run(tokens, keep, **more):
            stats.passes += 1
            logits, routes = self.forward(tokens, caches, stats, **more)
            lp = logits[-keep:].astype(mx.float32)
            lp = lp - mx.logsumexp(lp, -1, keepdims=True)
            nxt = sample(lp)
            sure = mx.take_along_axis(lp, nxt[:, None], -1)[:, 0]
            mx.eval(nxt, sure)
            return nxt.tolist(), sure.tolist(), routes

        lookup, made, last, routes, trust, wait = Lookup(history), 0, history[-1], None, 0.7, 0
        drafter = self.drafter if not s.audit else None  # it cannot follow a rewind
        while made < limit:
            draft, most, previous = [], min(s.draft, limit - made - 1), routes
            learn = previous and (lambda: self.learn(previous, stats, least=s.least))
            if drafter and most > 0:
                m = self.model
                guess = drafter.guess(last, m.model.embed_tokens, m.lm_head, most)
                mx.async_eval(guess)
                if learn:
                    learn()  # while the draft model runs
                    learn = None
                holds = np.exp(np.cumsum(np.array(guess[1])))
                draft = guess[0].tolist()[:int((holds >= s.hope).sum())]
            elif most > 0 and made >= wait:  # guesses from repeated text pause after bad ones
                draft = lookup.guess(most)
            warm = made < s.warm and self.resident_share < 1
            effort = dict(group=2, load=self.k) if warm else dict(least=s.least)
            tokens = [last, *draft]
            nxt, sure, routes = run(tokens, len(tokens), meanwhile=learn, **effort)
            states = self.tapped
            good = 0
            while good < len(draft) and nxt[good] == draft[good]:
                good += 1
            unsure = next((i for i in range(good + 1) if s.careful and not warm and sure[i] < np.log(s.careful)), None)
            new, lps = nxt[:good + 1], sure[:good + 1]
            if unsure is None:
                self._keep(caches, len(tokens), good + 1)
                if drafter:
                    drafter.read(mx.concatenate(states, -1)[:good + 1])
            else:
                stats.second_looks += 1
                self._keep(caches, len(tokens), unsure)
                self.learn(routes, stats)
                again, lp, routes = run(tokens[unsure:unsure + 1], 1, group=2, load=self.k)
                new, lps = new[:unsure] + again, lps[:unsure] + lp
                if drafter:
                    if unsure:
                        drafter.read(mx.concatenate(states, -1)[:unsure])
                    drafter.read(mx.concatenate(self.tapped, -1))
            last = new[-1]
            if draft:
                stats.drafted += len(draft)
                stats.accepted += min(good, len(new) - 1)
                trust = 0.7 * trust + 0.3 * good / len(draft)
                if trust < 0.45:
                    trust, wait = 0.6, made + 24
            for token, p in zip(new, lps):
                made += 1
                history.append(token)
                lookup.add()
                yield token, p
                if token in stop:
                    return

    def _first_problem(self, logits, tokens, lps, greedy, tolerance):
        """Index of the first token the full model finds implausible, or None."""
        lp = logits.astype(mx.float32)
        lp = lp - mx.logsumexp(lp, -1, keepdims=True)
        mine = mx.take_along_axis(lp, mx.array(tokens)[:, None], -1)[:, 0]
        # Greedy text is judged against the full model's favourite; sampled text against
        # the probability the fast path believed it was sampling with.
        aim = lp.max(-1) if greedy else mx.array(lps)
        bad = np.flatnonzero(np.array(mine - aim) < np.log(tolerance))
        return int(bad[0]) if len(bad) else None

    def generate(self, prompt, max_tokens=512, temperature=0.0, top_p=1.0, stop=(), settings=None):
        """Yields events:
        ("prompt", seconds)   the prompt has been read
        ("token", id)         a new token, not audited yet
        ("verified", n)       the first n tokens of the answer passed the audit
        ("rewind", n)         keep the first n tokens, drop the rest
        ("done", stats)
        """
        s, stats, stop = settings or Settings(), Stats(), set(stop)
        sample = make_sampler(temperature, top_p)
        greedy = temperature <= 0
        caches, t0 = self.model.make_cache(), time.perf_counter()
        if self.drafter:
            self.drafter.reset()
        for i in range(0, len(prompt), 256):
            logits = self.exact(prompt[i:i + 256], caches)
            if self.drafter:
                self.drafter.read(mx.concatenate(self.tapped, -1))
        def pick(row):
            lp = row.astype(mx.float32)[None]
            return int(sample(lp - mx.logsumexp(lp, -1, keepdims=True)).item())
        last = pick(logits[-1])
        stats.prompt_tokens, stats.prompt_seconds = len(prompt), time.perf_counter() - t0
        yield "prompt", stats.prompt_seconds
        answer, history, t0 = [last], [*map(int, prompt), last], time.perf_counter()
        yield "token", last

        while answer[-1] not in stop and len(answer) < max_tokens:
            if s.exact:
                answer.append(pick(self.exact([answer[-1]], caches)[-1]))
                yield "token", answer[-1]
                continue
            start = len(answer)
            before = self._snapshot(caches) if s.audit else None
            limit = min(s.window if s.audit else max_tokens, max_tokens - start)
            tokens, lps = [], []
            for token, lp in self._fast(history, caches, limit, stop, sample, s, stats):
                tokens.append(token)
                lps.append(lp)
                answer.append(token)
                yield "token", token
            if not s.audit:
                break

            t1 = time.perf_counter()
            inputs = [answer[start - 1], *tokens[:-1]]
            # The audited state replaces the fast one, so small errors never pile up.
            caches = self._snapshot(before)
            logits = self.exact(inputs, caches, stats)
            stats.audits += 1
            bad = self._first_problem(logits, tokens, lps, greedy, s.tolerance)
            if bad is not None:
                stats.rewinds += 1
                del answer[start + bad:]
                yield "rewind", len(answer)
                caches = before
                answer.append(pick(self.exact(inputs[:bad + 1], caches, stats)[-1]))
                history[len(prompt):] = answer
                yield "token", answer[-1]
            stats.audit_seconds += time.perf_counter() - t1
            yield "verified", len(answer)

        mx.synchronize()
        stats.tokens, stats.seconds = len(answer), time.perf_counter() - t0
        yield "done", stats

    def close(self):
        mx.synchronize()
        self.pool.shutdown()
        self.file.close()


class Lookup:
    """Guesses the next tokens from the last time the same three tokens appeared."""

    def __init__(self, history):
        self.history, self.seen, self.upto = history, {}, 3
        self.add()

    def add(self):
        while self.upto < len(self.history):
            self.seen[tuple(self.history[self.upto - 3:self.upto])] = self.upto
            self.upto += 1

    def guess(self, n):
        at = self.seen.get(tuple(self.history[-3:]))
        return self.history[at:at + n] if at and n > 0 else []


def make_sampler(temperature, top_p):
    if temperature <= 0:
        return lambda lp: mx.argmax(lp, axis=-1)

    def sample(lp):
        lp = lp / temperature
        if top_p < 1:
            order = mx.argsort(-lp, axis=-1)
            ranked = mx.take_along_axis(mx.softmax(lp, -1), order, -1)
            keep = mx.cumsum(ranked, -1) - ranked < top_p  # always keeps the favourite
            choice = mx.random.categorical(mx.where(keep, mx.log(ranked), -mx.inf))
            return mx.take_along_axis(order, choice[:, None], -1)[:, 0]
        return mx.random.categorical(lp)
    return sample
