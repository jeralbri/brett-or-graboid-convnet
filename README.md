# brett-or-graboid-convnet

The motivation for this repo was to get experience vibe coding and fine-tuning an image
recognition model. Specifically, the model was constructed to tell you if an image is a
picture of my friend Brett or a picture of a Graboid from Brett's favorite movie *Tremors*.

<table>
  <tr>
    <td align="center">
      <img src="docs/images/brett.jpeg" height="300"
           alt="Brett, a man with a shaved head and a reddish beard, sitting on a couch in a gray T-shirt and holding a green mug that reads 'Why yes, I am a fine golfer.'">
      <br><b>Brett</b>
    </td>
    <td align="center">
      <img src="docs/images/graboid.jpeg" height="300"
           alt="A Graboid from the movie Tremors: a huge brown worm-like creature with a hooked, beak-shaped head and long tentacle-like tongues, against a hazy purple sky.">
      <br><b>Graboid</b>
    </td>
  </tr>
</table>

The model can also tell if a picture is of one of my other friends: Adam, Amy, Barnyard, and
Rachel, or none of the above.

## How it works

Every image first goes to a face detector (YuNet), and that decides which of two paths it takes.
If the detector finds a face, the largest face is rotated so the eyes are level, cropped, and
passed to **FaceNet**, a convolutional network pretrained to recognize people's faces. FaceNet
turns the face into a 512-number embedding. A small classification head trained on my friends'
photos picks which friend it most resembles. A verification step then checks whether the face
is actually close to that friend's training photos: if it isn't similar enough, the answer is
"unknown" instead of a name. If no face is found, the image goes to **ConvNeXt**, an image
network pretrained on ImageNet and fine-tuned on this project's photos, whose embedding is
compared with the Graboid training images. Close enough means "graboid"; otherwise the answer
is "unknown". The two similarity thresholds were chosen on validation data so that no genuine
photo of a friend or Graboid was turned away, accepting that a few strangers may get through.

```
image ─► YuNet finds a face?
           ├─ yes ─► FaceNet embedding ─► head: which friend?  + distance check: a friend at all, or "unknown"?
           └─ no  ─► ConvNeXt embedding ─► graboid, or "unknown"? (the kNN score already does this well)
```

## Accuracy

The final system was tested once on held-out data it had never seen: 30 photos of the five
friends and Graboids, and 57 "none of the above" images (people who resemble my friends,
other movie monsters including a creature from *Tremors*, animals, and scenes). It named every
known photo correctly and rejected every unknown image. With test sets this small, the honest
reading is the lower end of each 95% interval: the system is at least about 89% accurate on
friends and Graboids and rejects at least about 94% of strangers. On the validation data, it
accepted 5 of 59 unknown images, including the hardest cases: two look-alikes and three
"shriekers", another creature from *Tremors* that it mistakes for a Graboid.

Results, with intervals

| | Test result | Wilson 95% interval | Validation (for comparison) |
|---|---|---|---|
| Known: correct | **30/30** | [88.6%, 100%] | 54/54 |
| Known: wrong name | 0/30 | [0%, 11.4%] | 0/54 |
| Unknowns rejected | **57/57** | [93.7%, 100%] | 54/59 (91.5%) |
| look-alikes | 25/25 | [86.7%, 100%] | 23/25 |
| monsters | 6/6 | [61.0%, 100%] | 3/6 |
| animals and scenes | 24/24 | [86.2%, 100%] | 24/24 |

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # create .venv from the exact versions in uv.lock
uv run python -m src.check_env            # confirm PyTorch sees the Apple GPU (mps)
git config core.hooksPath scripts/hooks   # enable the private-data pre-commit guard
```

The pre-commit hook (`scripts/hooks/pre-commit`) blocks commits containing images,
embeddings, model weights, notebooks with saved outputs, anything under `data/` or
`outputs/`, or files over 2 MB, even if `.gitignore` is bypassed.

## Usage: classify new photos

```bash
uv run python -m src.predict photo.jpg                # one photo
uv run python -m src.predict photo1.jpg some_folder/  # several photos and/or folders
```

Each line gives a label (`adam`, `amy`, `barnyard`, `brett`, `rachel`, `graboid` or `unknown`)
plus the evidence for it:

```
brett-20.jpeg   brett      (face path: similarity 0.756 >= threshold 0.510; head probability 0.998)
dog.jpg         unknown    (face found, but similarity to the nearest friend's photos 0.319 < threshold 0.510; ...)
graboid.jpeg    graboid    (no face found; similarity to the training graboids 0.419 >= threshold 0.325)
group.jpeg      adam       (...; 8 faces found, classified the largest)
```

**Requirements:**
- the trained runs `outputs/runs/facenet-frozen` and `outputs/runs/finetune-v2`;
- `outputs/system/thresholds.json`;
- the training photos in `data/`, since verification compares against them.

All of these are local and never committed.

**Group photos:** only the largest face is classified, and the output says how many were found.

## Data

Images are **not** in this repository (they're photos of real people). Expected layout:

```
data/
  train/ validation/ test/   # each with adam/ amy/ barnyard/ brett/ graboid/ rachel/
  ood/validation/ ood/test/  # "none of the above" images for evaluating rejection
```

## Stage 1 findings (data exploration)

Reproduce with `uv run python -m src.explore {inventory,grid,leakage,shortcut,faces}`;
all outputs go to `outputs/explore/`. Filenames in this section are the original
(v1) names; files were renumbered when data v2 was added.

- **Counts:** 146 images: 95 train / 33 validation / 18 test, with 12–17 train
  images per class and 3 test images per class. Validation and test metrics are
  very imprecise: one validation error can move a class's recall by 17–25 points.
- **Format:** all images are readable RGB, none has an EXIF rotation tag, and
  6 graboid files are MPO (a camera multi-image JPEG variant).
- **Leakage (DINOv2 embedding similarity, calibrated against augmented self-copies):**
  - One exact duplicate across splits: `validation/brett-27` duplicated
    `train/brett-14`, so it was **deleted**.
  - Otherwise the splits are clean, so they were **kept as is**.
  - High-similarity pairs between different people come from shared scenes
    (one trip, sunglasses), not duplicates.
- **Shortcut baseline:** multinomial logistic regression on metadata only reaches
  about 0.32 cross-validated accuracy, against 0.19 for always predicting the
  majority class. Almost all of the signal is aspect ratio (graboid is mostly
  landscape; brett and rachel are mostly portrait). Adding global color
  statistics doesn't help. Consequences:
  - Use center crop for evaluation and random resized crops for training.
  - Any class whose image-model recall barely beats this baseline is suspect.
- **Faces (YuNet detector):**
  - Every friend image has a detected face.
  - 23 of 24 graboids have none; `graboid-09`'s mouth was detected as a face.
  - Extra detections are strangers in the background, double detections of
    tilted faces, or texture.
  - `train/adam-08` contained part of another friend's face and was **recropped**.
  - Main-face size is similar across friends (median 16–22% of the image area).
- **For Stage 7 (cropping to faces):**
  - Use the largest detected face, but only on hand-cropped one-person images.
    In data v2, an uncropped photo labeled `amy` had another friend as its
    largest face, so "largest face" can silently mislabel multi-person photos.
  - Graboids have no face. A "whole image" fallback would make "no face found"
    a graboid shortcut, so it needs care.

## Stages 3–5 on data v1 (historical)

| Run | Trainable params | Val loss | Val accuracy |
|---|---|---|---|
| `frozen-baseline` (linear head on frozen ConvNeXt-Tiny) | 4,614 | 0.473 | 28/33 |
| `finetune-last-stage` (ConvNeXt stage 3 + head, from the above) | 15.5M | 0.411 | 29/33 |

- Paired bootstrap on per-image log-loss: difference −0.062, 95% CI [−0.128, +0.017].
- After leave-one-out temperature scaling the gain vanished: 20 of 33 images
  improved, median difference −0.002. The raw gain was mostly the frozen model's
  **underconfidence** (T = 0.73) being corrected, not better ranking.
- Temperature fitted on 33 images didn't transfer (leave-one-out loss was worse
  than raw), so **T = 1** is used.
- Amy was the weak class (recall 1–2 of 4, the fewest training photos), which
  motivated collecting more data.

## Data v2

- **Added 72 photos:** adam 4, amy 27, barnyard 14, brett 8, rachel 19.
  Totals: **134 train / 54 validation / 30 test**, with 10 validation images per
  friend. Graboid is unchanged (17 / 4 / 3).
- **Existing photos kept their splits.** This was verified by matching DINOv2
  embeddings before and after renumbering. The test set is still unused.
- **Leakage:** one same-trip pair crossed train/validation. The validation photo
  moved to train, and a randomly chosen unrelated training photo moved to
  validation. After the swap, no same-class pair across splits is above the threshold.
- **Faces:** two new photos contained another friend and were recropped
  (`test/amy-44`, `validation/brett-27`). The other extra faces are strangers.
- **Shortcut baseline:** metadata-only accuracy is 0.33 (cross-validated) against
  0.21 for the majority class, so the new, larger, often-MPO photos did not
  strengthen the shortcut. MPO now leans toward amy and rachel.

## Results on data v2 (validation; test still unused)

| Run | Val loss | Val accuracy | Friends only | T |
|---|---|---|---|---|
| `frozen-v2` | 0.522 | 44/54 (0.815) | 40/50 | 0.75 (underconfident) |
| **`finetune-v2`** | **0.377** | **46/54 (0.852)** | **42/50** | 0.97 (calibrated) |

- **Raw paired difference:** −0.145, 95% CI [−0.231, −0.036]; 50 of 54 images improved.
- **After leave-one-out temperature scaling:** −0.092, CI [−0.208, +0.056]. But
  **46 of 54** images still improved (sign test p = 1.4 × 10⁻⁷), with median −0.042.
  Unlike v1, fine-tuning now ranks images better, not just more confidently.
  One image (`validation/amy-34`) is badly wrong under both models and dominates the mean.
- **Accuracy can't separate the models:** McNemar p = 0.69 (2 vs. 4 discordant images).
- **Per-class recall** (`finetune-v2`): adam 0.9, amy 0.9, barnyard 0.6, brett 0.9,
  graboid 1.0, rachel 0.9. Adding photos fixed amy.
- **Remaining errors** are mostly confusions among amy, barnyard and rachel.
  Barnyard is involved in 6 of the 8 hardest images, and 3 barnyard errors go to
  amy (now the largest class). Hair, sunglasses and setting still act as cues.

**Decisions:**
- `finetune-v2` is the primary model, used with T = 1.
- `frozen-v2` is kept as a comparison for Stage 6.
- Training longer was rejected: validation loss had plateaued and training loss was about 0.001.
- **Stage 7 queue**, one change at a time, judged on both classification and
  rejection of unknowns:
  1. crop to faces
  2. face-recognition embeddings
  3. a learning-rate schedule
  4. class weights
  5. blur augmentation

## Stage 6: rejecting unknown images (validation only)

**Unknown validation set** (`data/ood/validation`, 59 images; a separate 57-image
`ood/test` is untouched):

| Category | Images | Source |
|---|---|---|
| bystanders | 4 | strangers cropped from the friends' own photos |
| look-alikes | 25 | UTKFace: white, ages 28–40, blonde or brunette |
| monsters | 6 | fan-wiki stills, no graboids |
| animals | 12 | Oxford-IIIT Pets |
| scenes | 12 | Places365 |

Validation and test use different breeds, films and source photos. Provenance
is in `data/ood/provenance.json`.

**Baseline:** every unknown is forced into a known class. Look-alikes go to
adam (men) and rachel (women), and most monsters go to graboid. 17 of 59
unknowns get max-probability > 0.9.

**Rejection scores** (`uv run python -m src.ood evaluate finetune-v2 frozen-v2`),
`finetune-v2`:

| Score | AUROC [95% CI] | FPR@95 | Look-alikes | Monsters | Animals / scenes |
|---|---|---|---|---|---|
| max softmax | 0.67 [0.57, 0.77] | 0.75 | 0.52 | 0.49 | 0.93 / 0.88 |
| energy | 0.71 [0.61, 0.80] | 0.63 | 0.53 | 0.49 | 0.97 / 0.95 |
| kNN (k=5) | 0.67 [0.57, 0.77] | 0.53 | 0.33 | 0.73 | 1.00 / 1.00 |
| Mahalanobis (Ledoit–Wolf) | 0.63 [0.52, 0.73] | 0.53 | 0.21 | 0.86 | 1.00 / 0.97 |

- Easy negatives (animals, scenes) are rejected almost perfectly by every score.
- **No score rejects look-alike people.** The distance scores are even *below* 0.5:
  tightly framed dataset faces look more "typical" than the friends' own looser
  validation photos. That is a framing confound, and it shows that ImageNet
  features encode "a clear face," not identity.
- `frozen-v2` is similar.
- **Decision:** no rejection threshold is set at this stage, because none of these
  scores can reject people. That work moves to Stage 7: face cropping (to remove the
  framing confound) and face-recognition embeddings (rejection as face verification),
  likely as a two-path system:
  - **face found:** verify it against the five friends;
  - **no face:** graboid vs. unknown by embedding distance.

## Stage 7: experiments and the final system

Details per run are in `EXPERIMENTS.md`.

1. **Crop to faces (ConvNeXt):**
   - **Classification:** a tie with the original crops.
   - **Rejection:** look-alike AUROC moved only toward 0.5. Cropping removed a framing
     confound but added no identity information.
2. **FaceNet (VGGFace2), frozen, plus a linear head:**
   - **Classification:** 50/50 friend photos vs. 42/50 for ConvNeXt (McNemar p = 0.008);
     log-loss 0.003 vs. 0.41.
   - **Rejection:** face-path look-alike AUROC 0.997 (kNN).
   - **Lesson:** the right *pretraining task* (face identity rather than ImageNet objects)
     mattered far more than any fine-tuning on 134 images.

**Final system** (`src/system.py`):
- **face found:** FaceNet names the friend; kNN verification against the friends' training faces;
- **no face:** ConvNeXt kNN against the training graboids;
- otherwise **"unknown"**.

Thresholds were chosen on validation to keep 100% of genuine photos (a missed friend is the
costlier error): τ_face = 0.510, τ_noface = 0.325.

**Validation:**
- 54/54 known images correct, with no wrong names;
- 54/59 unknowns rejected. Accepted: 2 look-alikes and the 3 shriekers.

**Known limitation:** other *Tremors* creatures are accepted as graboids.

## Stage 8: final test (run once, thresholds frozen)

The analysis and predictions were pre-registered in `EXPERIMENTS.md` before scoring.

| | Test | Wilson 95% CI |
|---|---|---|
| Friends and graboids answered correctly | 30/30 | [88.6%, 100%] |
| Wrong names | 0/30 | [0%, 11.4%] |
| Unknown images rejected | 57/57 | [93.7%, 100%] |

- Every look-alike, monster (including a *Tremors* ass-blaster), animal and scene was rejected.
- The test set was easier than validation: there's no score overlap between knowns and unknowns
  on either path, while validation held two close look-alikes and three shriekers.
- The honest claim is the lower bounds: **≥ ~89% correct on knowns, ≥ ~94% of strangers rejected.**
- The shrieker limitation from validation still stands.

## Stage 9: inference

`src/predict.py` wraps the frozen two-path system from Stages 7–8; see Usage above. Nothing in it
is tuned. It applies the saved thresholds and explains every decision, including the score that
triggered an "unknown".

## Layout

```
src/        config, data pipeline, models (ConvNeXt, FaceNet), training, evaluation,
            OOD rejection, the two-path system, inference
scripts/    git hooks (private-data pre-commit guard)
notebooks/  exploration only
outputs/    checkpoints, logs, figures (gitignored)
```
