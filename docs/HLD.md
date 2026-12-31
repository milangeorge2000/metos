# High-level design

## Goal

Run mixture-of-experts models that are several times bigger than a Mac's memory, at a usable
speed, behind the kind of commands, API and app people already know from Ollama and LM Studio.

## Why it can work

A model such as Qwen3-Coder-Next has 80B weights, but each token uses only 10 of the 512
experts in each layer, about 3B weights. The other experts can stay on the SSD. The problem is
the missing ones: a layer cannot finish until its experts arrive, and a token passes through
48 layers.

## Method: load ahead, look twice

1. **Look ahead.** The model is run in groups of four layers. Before the GPU starts a group, the
   routers of the next group are run on the state so far. The experts they are confident about
   are read from the SSD while the GPU works. The true picks are used if they are in memory and
   skipped if not. An expert that was missed is loaded for the next token.
2. **Second look.** If the model gives its chosen token less than 50% probability, that token is
   computed again with smaller groups and with all ten guesses per layer loaded. The first tokens
   of an answer, when memory still holds the wrong experts, are always computed this way.
3. **Repacked experts.** Before first use the experts are written to one file at 3 bits, each in
   one continuous piece. An expert then needs one read instead of nine.
4. **Drafts.** A small draft model (DFlash) guesses up to three tokens, and one pass checks them.
   It is downloaded with the model. Without it, text that repeats earlier text is guessed from it.
5. **Audit (optional).** Every 64 tokens the stretch is recomputed with every expert. If the full
   model finds a token implausible, the text is cut there and generation continues from the full
   model's token. This was the first design. It works, but costs more time than it saves.

The result is not a word-for-word copy of what the full model would have written.

## Parts

```
 app (metos/ui)   terminal (metos/cli.py)   other tools (OpenAI or Ollama calls)
        \                  |                        /
         +--------- metos/server.py ---------------+
                           |
                  metos/runtime.py        one model at a time, one GPU thread
                    /           \
       mlx-lm (fits in memory)   metos/engine.py (bigger than memory)
                                      |
                                 metos/store.py   SSD to GPU-visible slots
 metos/library.py + fetch.py   catalogue, downloads, linked folders
```

## Decisions

| Decision | Reason |
|---|---|
| Build on MLX and mlx-lm | Attention, routing, tokenizers and small models are already right there |
| Read files straight into GPU-visible memory | Apple Silicon shares memory, so no copy is needed |
| Guess routes in groups | Asking the GPU at every layer cost about 28 ms per token, more than its real work |
| Second looks instead of audits | Doubt points at most mistakes, and redoing one token is cheap |
| In audit mode, other apps get audited text only | They cannot take text back; the Metos app can |
| Listen on this Mac only, refuse other websites' requests | The server can download and delete models |
| Download weights, settings and tokenizer files only | No code from a model repository is ever fetched or run |

## Limits

- Only the `qwen3_next` design runs on the Metos engine so far. Other models run through mlx-lm
  if they fit in memory.
- Apple Silicon only.
- One request at a time.
- Text only, and no tool calling yet.
