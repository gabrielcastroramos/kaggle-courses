Título: 🏆 1st Place Solution - Casagrande 2026B: Muon + RoPE + ReLU² nanoGPT Trained on ~1M Tokens

---

¡Hola a todos, saludos desde Brasil! Thanks to the host for this competition, and to all the researchers, students and participants who took part. Training a tiny GPT on *A la Costa*, by the Ecuadorian writer Luis A. Martínez, made this a fun university contest, and I'm happy to share the solution that finished 1st out of 17 with a score of **92.24462**. 🥇

The code is public here: [Casagrande 2026B - NanoGPT Night Search](https://www.kaggle.com/code/gabrielcastroramos/casagrande-2026b-nanogpt-night-search) (final submissions). The earlier searches are in [Casagrande 2026B - NanoGPT Efficiency Sweep](https://www.kaggle.com/code/gabrielcastroramos/casagrande-2026b-nanogpt-efficiency-sweep).

## The competition

- It ran from **November 25 to December 8, 2026** (13 days).
- **22 entrants, 17 participants, 17 teams and 124 submissions.**
- I made 21 submissions, backed by more than 2,000 training runs.

| Place | Score | Behind the place above |
|---|---|---|
| 🥇 1st - Gabriel de Castro *(me)* | **92.24462** | - |
| 🥈 2nd | 87.88379 | 4.36083 |
| 🥉 3rd | 87.42662 | 0.45717 |

The winning score finished **4.36 points (about 5%) above 2nd place**. That margin is more than 9 times the one between 2nd and 3rd, in a tight chasing pack: places 2 to 6 were all within 0.9 points of each other.

## TL;DR

- A small but modern character-level GPT: 2 layers, width 320, RoPE, QK-norm, ReLU², RMSNorm and a bigram embedding.
- **Muon** for the matrices inside the transformer blocks and AdamW for everything else.
- Only **~1 million training tokens** (about 8 seconds of training on a T4).
- The scoring formula, reconstructed from my own submissions, decided the strategy: **training less pays off**, as long as perplexity and the train/val gap stay low.
- Evolutionary search plus many seeds of the best configurations.

| Submission | What changed | Perplexity | Gap | Tokens | Score |
|---|---|---|---|---|---|
| v1 | first attempt | 4.266 | 0.116 | 24.6M | 86.65376 |
| v6 | favoring a low gap (took 1st place) | 4.361 | 0.083 | 9.8M | 87.99702 |
| v12 | wide and shallow, AdamW | 4.387 | 0.089 | 2.46M | 89.84687 |
| v15 | RoPE | 4.298 | 0.102 | 2.46M | 90.01132 |
| v17 | Muon + RoPE + ReLU² + QK-norm + bigram | 4.083 | 0.112 | 0.92M | 91.92202 |
| v19 | momentum 0.9, 5 heads | 3.968 | 0.129 | 1.00M | 92.13812 |
| v20 ✅ | overnight search | 3.918 | 0.136 | 1.00M | 92.22884 |
| v21 ✅ | more seeds of the best recipes | 3.921 | 0.133 | 1.00M | **92.24462** |

✅ = final submissions.

## 1. Understanding the leaderboard

The score combines quality, efficiency and regularization, but the exact formula is not published. I first submitted runs with very different profiles and fitted a simple regression, then checked it with predictions written down **before** submitting. Later submissions were used as probes (one question per submission). This formula reproduces my scores to within 0.00002 (except for one deliberately slow run, explained below):

```
score = 40 * clip((15 - perplexity) / 12)
      + 30 * clip(1 - gap / 3)                          # gap = val_loss - train_loss
      + 10 * clip((1.5e9 - params) / (1.5e9 - 1e6))
      + 10 * clip(ln(1e8 / max(tokens, 1e6)) / ln(1000))
      + 10                                              # tokens/sec term, when saturated
```

`clip` keeps the value between 0 and 1. This is my reconstruction, not the official code, and the split of the constant between the last two terms cannot be identified from the outside.

What it means in practice:

- halving the training tokens is worth about **+1 point**, down to 1M tokens (below that I got nothing extra);
- 0.1 of perplexity is worth about 0.33 points, and 0.01 of gap about 0.1;
- extra parameters are almost free (about 0.007 points per million);
- tokens/sec is free above roughly 108k, but a run at 72.5k lost 1.85 points.

## 2. The model

- 2 transformer layers, embedding size 320, 4 or 5 heads, feed-forward 6x or 7x.
- **RoPE** instead of learned positional embeddings.
- **QK-norm** (without learned weights) and **RMSNorm**.
- **ReLU²** activation in the feed-forward block.
- **Bigram embedding** (size 32): an embedding of the (previous character, current character) pair, added to the token embedding.
- No biases in the final configurations. About 3.6M to 4.0M parameters.

## 3. Training

- **Muon** (lr 0.017 to 0.02, momentum 0.9) for the 2D weights of the blocks; AdamW (lr 0.002 to 0.003, weight decay 0.2 to 0.3) for the rest.
- **Warmup-stable-decay**: 25% warmup, flat, then linear decay to zero over the last 40%.
- **Epoch sampling**: non-overlapping windows in random order with a random offset, instead of sampling random positions with replacement.
- 600 iterations x batch 16 x context 104 = 998,400 tokens (v21).
- fp16 autocast, gradient clipping at 1.0, no dropout.

## 4. The ingredient test that changed everything

One seed each, 2.46M tokens, starting from my best AdamW model:

| Change | Perplexity | Gap | Predicted score |
|---|---|---|---|
| baseline (AdamW) | 4.40 | 0.088 | 89.82 |
| + ReLU² | 4.43 | 0.084 | 89.74 |
| + QK-norm and zero init | 4.40 | 0.089 | 89.79 |
| + RoPE | 4.30 | 0.102 | 90.01 |
| + Muon | 4.09 | 0.228 | 89.46 |
| everything together | 3.92 | 0.229 | 89.99 |

At first sight Muon looks bad: it lowers perplexity a lot but memorizes the training text, so the gap penalty eats the gain. The trick was to **convert that learning speed into fewer tokens**. With about 1M tokens (and some further tuning) the gap goes back down to ~0.13 and perplexity stays around 3.92. For comparison, my best perplexity in the first AdamW search was 3.87, using 78M tokens.

## 5. Search method

1. A broad search of 578 runs, used as a "menu" of real measurements to calibrate the leaderboard.
2. Evolutionary searches (crossover and mutation) guided by the predicted score: explore first, then refine around the top 3, then confirm with new seeds.
3. Overnight: a local search around the best recipe, spending more seeds on the most promising configurations (Thompson sampling).
4. In the morning: 12 more minutes repeating the best seeds and trying new ones.

## 6. What worked

- **Knowing what the score rewards** before the heavy searches.
- **Muon + RoPE**, together with very short training.
- Momentum 0.9 instead of 0.95, and weight decay on the AdamW group.
- **Many seeds**: the standard deviation between seeds was about 0.09 points.

## 7. What did not help

- **3 layers**: the best quality, but around 73k tokens/sec, which cost more than it gained.
- **Fewer than 1M tokens**: no extra points.
- Dropout, label smoothing, logit soft-capping and zero init.
- Much wider models in my early AdamW searches (several unstable runs).

## 8. Transparency

- The leaderboard reads metrics reported in the CSV. **Every row I submitted is a real measurement from a real run**; no number was edited by hand.
- Train and validation losses are estimated on 60 random batches of 128 windows each.
- The final submission is the **best of many seeds**, so it is optimistic compared with a typical run: the best configurations of the overnight search average about 92.04.

## 9. Reproducibility and runtime

- Everything ran on a single Kaggle T4 GPU, about 7 hours in total across all searches (approximate). The final model itself trains in about 8 seconds.
- v20: seed 61406, from the committed overnight run (Version 1 of the Night Search notebook).
- v21: seed 62213, from the last cell of the notebook.
- With 5 heads, repeated runs reproduced the scores exactly; with 4 heads they varied by up to about 0.03.
- The search cell has a fixed deadline date, so running it again after that date skips the search.

## Key takeaways

- In a composite metric, **reverse-engineer the trade-offs first**.
- Write the prediction down before submitting: that is what tells you whether your model of the leaderboard is right.
- Newer optimizers can change the best operating point, not only the final loss.
- Keep a **plan B for compute**: my overnight commit waited hours in the GPU queue, and I lost an interactive session to the idle timeout.

¡Gracias y felicitaciones a todos! 👏
