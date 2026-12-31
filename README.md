# Metos

**Run an 80B model on a 16 GB Mac, at about 40 tokens per second.**

Metos runs language models that are bigger than your Mac's memory. It keeps the busy parts of the
model in memory, guesses which other parts are needed next, and reads them from the SSD while the
GPU is still working. You get an app, a command line and a local server that works with tools
made for OpenAI or Ollama.

![The Metos app answering with an 80B model in the browser](docs/app.jpg)

## Install

You need a Mac with Apple Silicon, and [uv](https://docs.astral.sh/uv/).

```bash
uv tool install git+https://github.com/milangeorge2000/metos
```

```bash
metos app
```

That opens the app in your browser. Pick a model under Discover, download it, and chat.

## Command line

```bash
metos search                      # what is available, and what fits this Mac
metos pull qwen3-coder-next       # download the 80B coding model (46 GB)
metos run qwen3-coder-next        # chat in the terminal
metos serve                       # start the server for other apps
metos bench qwen3-coder-next      # measure your own Mac
```

The first use of a streamed model repacks it, which took under two minutes on the Mac below. An
80B model needs about 80 GB of disk in total. `metos link <folder>` uses an MLX model you already have.

## Use it from other apps

`metos serve` listens on `http://localhost:7117`, for this Mac only.

| For apps made for | Address |
|---|---|
| OpenAI | `http://localhost:7117/v1` |
| Ollama | `http://localhost:7117` |

```bash
curl http://localhost:7117/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen3-coder-next", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Results

Qwen3-Coder-Next (80B in total, about 3B at work per token) on a MacBook Air M5 with 16 GB of
memory and default settings: 7 GB given to experts (21% of them).

| Mode | Tokens per second | Implausible tokens | Badly wrong tokens |
|---|---|---|---|
| **Balanced** (default), rested Mac | **44.6** | 3.3% | 0.9% |
| Balanced, after several minutes of constant work | 28.8 | | |
| Balanced without the draft model, version 0.1 | 31.0 | 3.9% | 1.2% |
| Every expert loaded, 3-bit | 5.1 | 2.1% | 0.1% |

Six prompts, 192 tokens each. Single answers ran between 37 and 53 tokens per second. In a
separate run of `metos bench`, with three answers of 256 tokens, the average was 40.0. Reading a
short prompt took about a second.

The full 4-bit model scored every answer. "Implausible" means it gives the token less than 0.3
times the probability of its own favourite, "badly wrong" less than 0.01 times. So the default
mode is almost nine times faster than loading every expert, and makes about 1.6 times as many slips.

What to keep in mind:

- **Heat.** A MacBook Air has no fan. Speed falls by about a third after several minutes of
  constant work, as the table shows. A Mac with a fan should hold up better, but we have not tested one.
- **It is not lossless.** Experts are stored at 3 bits, and weaker picks are skipped when they
  are not in memory. Answers differ from the original model's,
  and some contain mistakes the original would not make. Check code before you use it.
- **You will see slips.** The screenshot above has one: "e.e." where the model meant "e.g.".
- **Small sample.** Quality was measured on a handful of prompts, not on standard benchmarks yet.

## How it works

An 80B mixture-of-experts model has 24,576 experts, and each token uses 480 of them. Five things
make streaming them fast:

1. **Look ahead.** Before the GPU starts a few layers, the routers of the next few layers run
   early, on the state so far. At four layers' distance, their ten best guesses contain 86% of the
   experts that matter. Confident guesses are loaded while the GPU works.
2. **Second look.** When the model is unsure about a token, only that token is redone, with far
   more experts loaded.
3. **One read per expert.** Experts are repacked at 3 bits so each one is a single read,
   straight into memory the GPU uses.
4. **Guess several tokens at once.** A small draft model,
   [DFlash](https://huggingface.co/z-lab/Qwen3-Coder-Next-DFlash), guesses up to three tokens and
   one pass checks them. About four in five guesses held. The big model's recurrent layers can be
   taken back to any token of a pass, so a wrong guess does not have to be replayed.
5. **Keep the GPU fed.** MLX ends a batch of work early when it touches a large array. All experts
   sit in a few very large arrays, so we raise that limit and loading starts sooner.

An optional audit mode checks every stretch against the full model and rewinds on mistakes.
[The design](docs/HLD.md) and [the details](docs/LLD.md) are written down, and the experiments
behind them, including the ones that failed, are in [research](research/README.md).

## Models

| Runs on | Models |
|---|---|
| The Metos engine, bigger than memory | Qwen3-Coder-Next 80B; Qwen3-Next 80B Instruct and Thinking have the same design but are untested |
| [mlx-lm](https://github.com/ml-explore/mlx-lm), if they fit in memory | Text models in MLX format |

Not supported yet: other mixture-of-experts designs, images, tool calling, and more than one
request at a time.

## Related work

The parts of Metos build on known ideas. [HOBBIT](https://arxiv.org/abs/2411.01433),
[LayerScope](https://arxiv.org/abs/2509.23638) and [MoE-CORE](https://arxiv.org/abs/2610.01950)
predict experts early. [MoBiLE](https://arxiv.org/abs/2510.12357) gives important tokens more
experts. [CECAR](https://arxiv.org/abs/2611.20119) skips weak experts that are not cached.
What Metos adds is the combination, and an engine that makes it work from the SSD of an ordinary
laptop. If you know of closer work, please open an issue.

The draft model is by the authors of [DFlash](https://arxiv.org/abs/2602.06036).

Metos is built on [MLX](https://github.com/ml-explore/mlx). The models are by the Qwen team, in
MLX format from [mlx-community](https://huggingface.co/mlx-community).

## License

MIT. Models have their own licenses.
