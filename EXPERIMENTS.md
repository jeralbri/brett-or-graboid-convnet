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
