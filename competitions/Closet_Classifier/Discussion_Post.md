Título: 🏆 1st Place Solution: From-Scratch WRN-28-10 / WRN-16-8 / ResNet-18 Ensemble + Flip & Shift TTA

---

Hi everyone! First of all, thanks to the host for creating this competition and to all participants. It was a fun one, and I'm happy to share the solution that finished 1st on the private leaderboard (0.96460). 🥇

The notebook with the code is public here: [Closet Classifier - Ensemble](https://www.kaggle.com/code/gabrielcastroramos/closet-classifier-ensemble). The 7-model ensemble is in **Version 2** of the notebook, and the last version (the 11-model ensemble) adds 4 more WRN-28-10 on top of it.

## TL;DR

- Ensemble of convolutional networks trained **from scratch**: WideResNet-28-10, WideResNet-16-8 and ResNet-18.
- Only `train.csv` was used: no pretrained weights, no external data, no pseudo-labels, and nothing that touches the official Fashion-MNIST test labels.
- Strong regularization (flip, random crop, random erasing, label smoothing, weight decay) and a one-cycle learning rate schedule.
- Test-time augmentation (TTA): horizontal flip plus 1-pixel shifts.
- Plain average of the models' probabilities over different architectures, folds and seeds.

| Submission | Models | Public | Private |
|---|---|---|---|
| v1 | ResNet-18 + random erasing, flip TTA | 0.95240 | 0.95820 |
| Version 1 | 5 models (1 WRN-28-10 + 2 WRN-16-8 + 2 ResNet-18), flip TTA | 0.96040 | 0.96320 |
| Version 2 | 7 models (3 WRN-28-10 + 2 WRN-16-8 + 2 ResNet-18), flip TTA ✅ | 0.96200 | 0.96440 |
| Version 2 | 7 models, flip+8 TTA | 0.96180 | **0.96520** |
| ens11 | 11 models (the 7 + 4 more WRN-28-10), flip TTA | 0.96180 | 0.96400 |
| ens11 | 11 models, flip+8 TTA ✅ | 0.96180 | 0.96460 |

✅ = the two submissions I selected as final. The best private score of all my submissions (0.96520) was a submission I left unselected (more on that at the end). For the record, the 2nd place has 0.96400, so both selected submissions would have won.

## 1. The rules shaped the solution

The Honor Code says that Fashion-MNIST is a public dataset, including its official test labels, and that using them (or matching test images back to them) is cheating. So I kept everything simple and clean:

- training only on `train.csv` (60,000 images);
- no pretrained models and no external data;
- no pseudo-labeling: it would train on the test images, and the rules say to train only on `train.csv`.

## 2. Validation

- Each model is trained on 55,000 images and evaluated on a 5,000-image holdout (`StratifiedKFold(12, shuffle=True)`; each model uses a different fold and a different seed).
- I used this holdout to compare architectures, recipes and TTA variants, and never the public leaderboard.
- The public leaderboard is calculated on only about 5,000 images, so **1 image = 0.0002**. The differences between my last candidates on public (0.96180 vs 0.96200) were literally a single image.
- The holdout accuracy of a single WRN-28-10 was between 0.9554 and 0.9626 (without TTA), and with TTA between 0.9580 and 0.9654. The ensemble is better than any single member.

## 3. Models

All trained from scratch, in PyTorch (the WideResNets use pre-activation residual blocks):

- **WideResNet-28-10** (36.5M parameters): the biggest model, about 150 minutes of training on one T4 GPU each.
- **WideResNet-16-8** and **ResNet-18**: smaller and faster, and different enough to diversify the ensemble.

## 4. Training recipe (the same for all of them)

- SGD with Nesterov momentum 0.9, learning rate 0.1, weight decay 5e-4, batch size 128.
- `OneCycleLR` with `pct_start=0.15` (warm-up to the peak and then a long decay).
- Label smoothing 0.1, mixed precision (fp16) and channels-last memory format.
- 100 epochs for the last round (the four extra WRN-28-10).
- Augmentation, done on the GPU on each batch:
  - random horizontal flip;
  - random crop (2 pixels of padding filled with the background value, then a random 28x28 window);
  - random erasing with probability 0.5 (a rectangle covering 2% to 40% of the image, filled with Gaussian noise).
- Pixels are scaled and normalized before training.

## 5. Test-time augmentation

For each test image I average the softmax of several views:

- **flip**: the image and its mirror (2 views);
- **flip+4**: the image shifted by 1 pixel in 5 ways (center, up, down, left, right), each also mirrored (10 views);
- **flip+8**: all 9 one-pixel shifts (3x3 grid), each also mirrored (18 views).

TTA gave about +0.002 to +0.003 on the holdout of each of the four last WRN-28-10, and flip+8 was at least as good as plain flip on all four. On the private leaderboard flip+8 beat plain flip for both ensembles (0.96520 vs 0.96440 for 7 models, 0.96460 vs 0.96400 for 11), but the public leaderboard could not tell them apart.

## 6. Ensemble

A plain average of the models' probabilities, then `argmax`. No per-model weights: with a different holdout for each model, there is no common validation set to fit weights on, and tuning them on the public leaderboard would just be fitting noise. The 11-model ensemble disagrees with the 7-model one on only about 0.3% to 0.5% of the 10,000 test images (33 to 47 images), which is why they score so closely.

How the solution grew:

- ResNet-18 + random erasing alone: 0.95820 private.
- 5 models: 0.96320 (+0.0050).
- 7 models: 0.96440 (+0.0012).
- 11 models: 0.96460 (but see below: the gain from 7 to 11 is not clear).

## 7. What worked

- **Ensembling different architectures and folds**: by far the biggest gain.
- **A single, stable recipe** reused for every model (SGD + one-cycle + label smoothing + random erasing), changing only the architecture, fold and seed.
- **TTA with shifts**: cheap and consistently positive on the holdout.
- **Choosing by a holdout and not by the public leaderboard.**

## 8. What did not help (or I did not try)

- **More models of the same kind**: going from 7 to 11 models did not clearly help on private (0.96460 for 11 vs 0.96520 for 7, with flip+8 TTA). That is a difference of 3 images, which is within the noise, so I would not claim that more members always help.
- **Public leaderboard tuning**: I avoided it on purpose. With ~5,000 images, it mostly rewards luck.
- Not tried: pretrained models, external data, longer schedules (200 epochs instead of more models) and weighted ensembles.

## 9. My mistake with the final selection

I selected `ens11 flip+8` and `ens7 flip` as finals: I wanted two different bets, and the public score slightly favored `ens7 flip`. The submission I left unselected, `ens7 flip+8`, ended up as the best on private (0.96520). My own holdout already favored flip+8, so, between two variants of the same ensemble that were one image apart on public, I should have followed the holdout. Luckily both selected submissions beat the rest of the field.

## 10. Reproducibility and runtime

- Version 2 of the notebook trains the 7 models of the first ensemble and saves their test probabilities.
- The last version reads those probabilities, trains 4 more WRN-28-10 (folds 6, 8, 9 and 10; 2 per GPU, one process per GPU on a T4 x2, about 150 minutes per model, 314 minutes in total) and averages everything.
- The training deadline in the code is a fixed date (06/12/2026 01:20, Brasília time), so re-running it after that makes the script skip all models. The logs shown in the notebook are from the real run.
- Same recipe in every round, only the architectures, folds and seeds change, which makes it easy to extend.

## Key takeaways

- With a clean, small dataset like this one, a **stable recipe + ensembling** beats looking for a new architecture at the last minute.
- **Do not chase the public leaderboard** when it has only ~5,000 images: 1 image = 0.0002.
- When two variants are tied on public, **follow your own validation**.
- **Read the rules early**: ideas such as pseudo-labeling, pretrained models or external data may be disallowed or need to be declared.
- Keep a **plan B for compute**: my last commit stayed in the GPU queue for hours, and I had to run the final training in an interactive session.
- Diversity (architecture, fold, seed) is cheap to add; more members of the same kind showed no clear gain here.

Thanks again, and congrats to everyone who participated! 👏
