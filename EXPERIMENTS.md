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
| 2 | `facenet-frozen` | **face path only:** FaceNet (VGGFace2), frozen, + linear head, 5 friends, aligned 160px crops | 0.0026* | 50/50* | 0.998 (kNN)† | 0.03† | 0.997† |

\* On the 50 friend photos; the reference `finetune-v2` scores 0.406 and 42/50 on the same photos.
† On the face path: 50 friend faces vs. the 37 OOD validation images that contain a face (bystanders, look-alikes,
4 dog faces, 4 scene faces). Monsters and other faceless images go to the no-face path, which isn't evaluated yet.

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

### 2. FaceNet face embeddings (`python -m src.face_id`)
- **Model:** InceptionResnetV1 pretrained on VGGFace2, vendored from facenet-pytorch (MIT), frozen.
  The backbone is pinned to `eval()` so BatchNorm statistics can't drift.
- **Input:** 160px crops aligned by YuNet's eye landmarks.
- **Head:** `Linear(512 → 5)`, 2,565 parameters.
- **Identity signal before any training:** same-friend vs. different-friend cosine AUROC is 0.97
  (ConvNeXt on the same crops: 0.61).
- **Classification:** 50/50 from epoch 2 (Wilson 95% CI for accuracy 0.93–1.00).
  - vs. `finetune-v2` on the same 50 photos: log-loss difference −0.403, CI [−0.668, −0.209];
    45/50 photos improved (sign test p = 4e-9); McNemar p = 0.008. This is the first accuracy
    difference that's significant.
  - amy/barnyard confusion is gone; amy-34 is fixed.
- **Face-path rejection:** every score works now.
  - kNN cosine AUROC 0.998; look-alikes 0.997.
  - At the threshold keeping 95% of friends (0.630), **1 of 37** unknown faces passes:
    a look-alike just above it, at 0.638.
  - Friends below that threshold: brett-21, -25, -26 (sunglasses or blur).
  - The max softmax probability (MSP) works too (0.992), but it confidently accepts a bystander
    (the man behind amy-38, p = 0.996 for "amy") whom kNN rejects. That's the classic weakness of
    a softmax head: it extrapolates confidently far from the training data.
- **Caveat:** the FPR@95 threshold is chosen and scored on the same validation data (optimistic);
  Stage 8 gives the honest number. There are only 4 bystanders.
