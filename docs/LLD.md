# Low-level design

## store.py and pack.py

- `Slots` is a pool of expert-sized places. Each array is an MLX array with a NumPy view on the
  same memory. `preadv` writes into the view, and the GPU sees the new expert.
- `PackedFile` reads the repacked file: one `preadv` fills an expert's nine arrays. `ExpertFile`
  reads ordinary safetensors, and is used for repacking and tests.
- `F_NOCACHE` keeps streamed experts out of the system's file cache.
- `pack()` writes to a `.partial` file and renames it at the end.

## engine.py

**State.** `table[layer, expert]` holds a slot number, 0 meaning absent. Slot 0 is never filled.
`owner[slot]` is the reverse map. `score` is a use count per expert that halves every 32 tokens.
`missed` marks strong picks the last pass had to do without.

**`forward()`, for each group of layers.**
1. Wait for the guesses for this group. They were the first thing submitted with the previous
   group, so the GPU is usually still busy with the rest of it.
2. Load guessed experts with router weight of at least 0.03, plus missed ones. They replace the
   lowest-scoring experts.
3. Submit the guesses for the next group, then this group's layers. Absent picks get weight 0,
   and the other weights are not rescaled.

**Safe overwriting.** When step 1 returns, every group before the previous one has finished. So
slots are taken only from layers outside the previous and the current group.

**Going back.** After a wrong draft the state must return to the last right token. Key-value caches
are cut by length. A recurrent layer keeps the inputs of its last pass and its state before it, and
`_keep()` runs only its small recurrence again over the tokens that stay. No token is replayed.

**Drafts.** `draft.py` is an MLX port of DFlash at 4 bits. It reads the output of five layers of
the big model for every accepted token, and guesses while Python does its bookkeeping. Guesses are
used as long as all of them together are at least 50% likely to hold.

**MLX limits.** `metos/__init__.py` raises `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER`
before MLX is imported. With the defaults, `async_eval` blocked for about 19 ms per pass, now 7.

**`exact()`** runs many tokens with every expert: for the prompt, audits and full-model mode.
Absent experts pass through two scratch pools of 32: while the GPU uses one, the SSD fills the
other. It also fills free slots, so reading the prompt warms the memory up.

## runtime.py

One thread does all GPU work. Requests queue for it. Events reach the caller as dicts: `text`,
`rewind` (keep the first n characters), `verified`, `done`, `error`. When a client disconnects,
its request stops at the next event.

## server.py

| Path | Use |
|---|---|
| `/metos/*` | the app, including live text with rewinds |
| `/v1/models`, `/v1/chat/completions` | OpenAI style |
| `/api/tags`, `chat`, `generate`, `pull`, `delete`, `ps`, `version` | Ollama style |

`released()` turns events that can rewind into text that is only ever added to.

## library.py

Models live in `~/.metos/models/<org>/<name>` (`METOS_HOME` changes the root). A download runs in
its own process, so it can be stopped and resumed. A model is listed only after every file has
its expected size. Repacked experts are kept in `~/.metos/packed`. Linked models are symbolic links, and removing one leaves the files alone.
