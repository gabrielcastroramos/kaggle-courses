# Closet Classifier: ensemble of from-scratch WideResNets and ResNets

**Result: 1st place, private accuracy 0.96460** (2nd place: 0.96400). Everything was trained from scratch on `train.csv` only: no pretrained weights, no external data, no pseudo-labels, and no use of the official Fashion-MNIST test labels.

## How the solution is split across notebook versions

| Part | Where | What it does |
|---|---|---|
| **ens7** (7 models) | **Version 2** of this notebook | Trains 3 WRN-28-10, 2 WRN-16-8 and 2 ResNet-18 and saves the test probabilities (`probs_test_ens7_flip.npy`, `probs_test_ens7_flip+8.npy`). |
| **ens11** (11 models) | **This version** (round 3) | Reads the ens7 probabilities from the output of Version 2 (see *Input*), trains 4 more WRN-28-10 (folds 6, 8, 9, 10; about 150 min each, one per GPU, two in sequence) and averages everything. |

Final submissions selected: `ens11` with flip+8 TTA (private **0.96460**) and `ens7` with flip TTA (private 0.96440). The `ens7` with flip+8 TTA, which I left unselected, scored 0.96520 on the private leaderboard.

## Recipe (same for every model)

- Data: 60,000 training images; each model trains on 55,000 and keeps 5,000 as a holdout (`StratifiedKFold(12)`, a different fold per model).
- Optimizer: SGD with Nesterov momentum, lr 0.1, weight decay 5e-4, batch size 128, `OneCycleLR` (`pct_start=0.15`), label smoothing 0.1, 100 epochs in this round, mixed precision (AMP fp16), channels-last.
- GPU augmentation: horizontal flip, random crop (padding 2, filled with the background value) and random erasing (p=0.5).
- Test-time augmentation: "flip" (image + mirror), "flip+4" (5 one-pixel shifts, each mirrored) and "flip+8" (3x3 grid of one-pixel shifts, each mirrored).
- Ensemble: plain average of the models' softmax probabilities, then `argmax`.

## Important notes for re-running

- **Do not click "Update" on the input.** This version expects the output of **Version 2** of this notebook, which holds the ens7 probabilities. A newer output does not contain them.
- The training deadline in the code (`TRAIN_DEADLINE`) is a fixed date (06/12/2026 01:20, Brasília time). Re-running after that date makes the script skip every model. The logs shown below are from the real run.
- Training was done in an interactive session on 2x T4 GPUs (one process per GPU), 314 minutes in total.
