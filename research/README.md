# Research log

Scripts behind the numbers in the main README, in the order they were used. They expect the
model in `../models` and write to `../traces`. Neither is in the repository.

| Script | Question | What we found |
|---|---|---|
| `record.py`, `engine.py` | Which experts does the 80B use? | 48 prompts recorded, 192 tokens each |
| `simulate.py`, `explore.py` | How many strong picks are already in memory? | 88% with 20% of experts resident, if recent ones are kept. A fixed set reaches 41% |
| `rewind.py` | How often does skipping change the answer? | With the top 6 always loaded and no rescaling, 1 serious error in 1,016 tokens |
| `lookahead.py` | Can later routers be run early? | One layer ahead, ten guesses contain 96% of the top 6. Four ahead 86%, eight ahead 78% |
| `comps.py`, `compiled.py` | Where does GPU time go? | About 22 ms per token in all. Compiling the layers did not help |
| `ahead.py` | How much should be loaded early? | Leaving guesses under 0.03 on the SSD cut loads from 71 to 13 per token |
| `tune.py`, `judge.py` | How fast and how good are the engine's own answers? | See the main README |
| `drafts.py` | How good is the DFlash draft model? | First guess right 81% of the time, 1.9 of 3 right in a row, 5 ms per guess at 4 bits |
| `parts.py` | Where does a drafted pass spend its time? | `async_eval` was blocking. Raising two MLX limits fixed most of it |

## What failed

- **Answer now, audit later.** Skipping every absent expert and checking every 64 tokens gave 4.3
  tokens per second. Checking cost more than writing, and errors were frequent. It is still
  there as the audit mode.
- **Asking at every layer.** Loading exactly what each layer picked was accurate but slow: about
  28 ms per token went on stopping the GPU 48 times.
- **Never looking twice.** Early versions without second looks were faster and wrote visibly
  broken text.
