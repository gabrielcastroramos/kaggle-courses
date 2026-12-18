# Casagrande 2026B: NanoGPT Night Search

**Result: 1st place of 17, score 92.24462** (2nd place: 87.88379). This notebook produced both final submissions.

A character-level GPT trained on *A la Costa* (Luis A. Martínez): 2 layers, width 320, RoPE, QK-norm, ReLU², RMSNorm, bigram embedding, Muon + AdamW and about 1M training tokens.

## What is in each version

| Part | Where | What it does |
|---|---|---|
| Overnight search | **Version 1** (committed run) | 357 training runs. Produced the v20 submission (seed 61406, score 92.22884). |
| Final cell | Latest version | Repeats the best seeds and tries new ones for 12 minutes. Produced the v21 submission (seed 62213, score **92.24462**). |

## Notes for re-running

- Use a GPU T4 and turn the internet on (the book is downloaded from archive.org).
- The search deadline (`END_UTC`) is a fixed date that has passed, so the big cell only defines the code and skips the search. The final cell still runs after it.
- The latest version uses `FORCE_MODE = "noite"` (night mode) and `SEED0 = 2026`. Version 1 uses the original `SEED0 = 1337`.
- Log messages are in Portuguese: `nota` = predicted score, `ppl` = perplexity, `semente` = another seed, `nova` = new configuration.
- Every submitted row is a real measurement from one run. The final one is the best of many seeds.
- The latest version was saved without printed outputs. The logs of the overnight run are in **Version 1**.

---

# Casagrande 2026B: NanoGPT Efficiency Sweep

The earlier part of my 1st place solution: the first broad searches, the calibration of the leaderboard from my own submissions and the move from AdamW (score about 89.85) to Muon + RoPE (score about 92.14). The final submissions come from the **Casagrande 2026B - NanoGPT Night Search** notebook.

The cells were run interactively, one stage at a time, so this notebook is a record of the process rather than a "Run All" pipeline. Log messages are in Portuguese.
