# Experiment log (Stage 7)

One change at a time. Every run is judged on the same **54 validation images**
(data v2, with amy-34 recropped) and the same **59 OOD validation images**.
Test sets are untouched until Stage 8.

- **Classification:** mean validation log-loss and accuracy, plus a paired
  comparison with the reference run (`python -m src.evaluate compare/calibrate`).
- **Rejection:** AUROC and FPR@95 on `data/ood/validation`, overall and for
  look-alikes (`python -m src.ood evaluate`). Look-alikes are the hard case.

## Runs

| # | Run | Change vs. reference | Val loss | Val acc | Best OOD AUROC (score) | FPR@95 (that score) | Look-alike AUROC (that score) |
|---|---|---|---|---|---|---|---|
| ref | `finetune-v2` | ConvNeXt-Tiny, stage 3 + head fine-tuned, original crops | 0.376 | 46/54 | 0.71 (energy) | 0.63 | 0.53 |
| ref | `frozen-v2` | frozen backbone, linear head | 0.510 | 44/54 | 0.67 (kNN) | 0.53 | 0.31 |
| 1 | `finetune-faces` | crop to the largest face (tight, 30% margin) | 0.426 | 45/54 | 0.70 (kNN) | 0.53 | 0.41 |
| 1 | `frozen-faces` | same, frozen backbone | 0.531 | 42/54 | 0.72 (kNN) | 0.54 | 0.40 |

## Notes per experiment

### 1. Crop to faces (`--data faces`)
- **Preprocessing:** YuNet, largest face (score ≥ 0.7), square crop with a 30% margin,
  whole image when no face is found (the "no-face path"). Built with
  `python -m src.faces build`.
- **Part of the same change:**
  - minimum random-crop area raised from 60% to 80%;
  - evaluation without the 0.875 edge trim (crop_pct 1.0).
- **Coverage:** 198/200 friend images got a face crop; 1 of 21 graboids
  (graboid-09's mouth); 4/12 OOD animals and 4/12 OOD scenes.
- **Classification: a tie.** `finetune-faces` vs. `finetune-v2`, paired difference
  +0.050, 95% CI [−0.048, +0.173]. 33/54 images improved, median difference −0.003.
  amy's recall dropped 0.9 → 0.7 (to barnyard) and barnyard's rose 0.6 → 0.7:
  without hair and context, ImageNet features don't separate amy from barnyard.
  amy-34 is still wrong.
- **Rejection: not fixed.** Look-alike AUROC for the distance scores moved toward
  0.5 (kNN 0.33 → 0.41, Mahalanobis 0.21 → 0.27), so part of the Stage 6 result
  was the framing confound. But no score exceeds 0.5 on look-alikes, and FPR@95
  stays ≥ 0.5. Monsters now all go to graboid (6/6).
- **Conclusion:** cropping removes a confound but adds no identity information;
  the backbone is the bottleneck. This motivates experiment 2 (face-recognition
  embeddings).
