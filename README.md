# ReefWatch

Comparability-aware, abstaining change alerts for repeat coral-reef photo-surveys.

Given two photo-surveys of the same quadrat, ReefWatch returns one of:

| Output | Meaning |
|---|---|
| `LIKELY_CHANGE` | likely visible habitat change |
| `NO_CLEAR_CHANGE` | no clear visible change |
| `REVIEW` | evidence insufficient (image quality, registration, uncertainty) |

It is decision support for image review, not an ecological diagnosis. Out of scope: causes of change, reef health scores, bleaching or disease diagnosis, species-level ID.

**Project question.** Do image-comparability signals and calibrated abstention reduce false change
alerts compared with naively subtracting two cover estimates?

## Status

| Part | State |
|---|---|
| Patch classifier (ConvNeXt-T on ReefNet patches, calibrated) | trained; DINOv2 linear probe as baseline |
| Real repeat surveys (NOAA permanent sites, 2012-2025) | expert change labels and photos ready |
| Evaluation (frozen test set, NOAA cover, no-learning baselines) | done, see [Results](#results) |
| Comparability-aware pair model and abstaining decision rule | code ready (nested leave-one-site-out, conformal), results pending |
| Demo app and report | last |

Evaluation rules are written down in [`docs/DECISIONS.md`](docs/DECISIONS.md) and the locked
[`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) before results are produced. The Colab notebooks in `notebooks/` run each step on Google Drive data, in order.

## Results

### Patch classifier on ReefNet's held-out test set

Scored once, on 2026-12-25, under the locked [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md):
ReefNet's own test images (official split), 2,470 images and 62,320 expert points, the image
list frozen by [`data/splits/TEST_HASH.txt`](data/splits/TEST_HASH.txt). Both models were trained
on the same 4,637 training images (about 1.4% of ReefNet's images) and calibrated on the same
calibration split. Brackets: 95% intervals from 2,000 bootstrap resamples of test images.

| Metric | ConvNeXt-T, fine-tuned | DINOv2 ViT-B/14, linear probe | Difference |
|---|---|---|---|
| **Macro recall over coral genera** (main metric) | **0.456** [0.443, 0.472] | 0.344 [0.331, 0.357] | **+0.113** [0.100, 0.126] |
| Same, without logit adjustment | 0.448 [0.437, 0.464] | 0.317 [0.306, 0.329] | +0.131 [0.120, 0.145] |
| Macro recall over functional groups, without logit adjustment | 0.652 [0.639, 0.664] | 0.540 [0.529, 0.552] | +0.111 [0.102, 0.120] |
| Expected calibration error, raw -> calibrated | 0.010 -> 0.048 | 0.066 -> 0.015 | |
| Negative log-likelihood, raw -> calibrated | 1.361 -> 1.272 | 1.599 -> 1.543 | |

How to read it:

- **Main metric**: recall of each coral genus, averaged with equal weight per genus (rare genera
  count as much as common ones), predicting among coral genera only, with logit adjustment
  (strength chosen on validation). Fixed before the test run.
- **Validation was optimistic**: the same metric was 0.691 on validation, whose images were split
  image by image from the training pool. The test number is the one to quote.
- **Calibration** (sampler-prior correction, then temperature scaling, fitted on the calibration
  split) brought the probe's calibration error from 6.6% to 1.5%. The fine-tuned model was
  already well calibrated (1.0%); after calibration its log-likelihood improved but its
  calibration error rose to 4.8% on test.
- Not directly comparable with the ReefNet paper's benchmark, which uses 39 classes, labels
  filtered by expert agreement and far more training data.

### Hard-coral cover on NOAA permanent sites (surveys never used for training)

Every expert-labelled point of the fetched NOAA photoquadrats (41,625 points) was classified, and
each visit's hard-coral cover was taken as the average calibrated hard-coral probability over its
points. 25 NOAA photos that also appear in ReefNet's training, validation or calibration images
were found (same file name and same perceptual hash) and left out. Brackets: 95% intervals from
2,000 resamples of sites.

| Per visit (161 visits, 80 sites) | ConvNeXt-T | DINOv2 probe |
|---|---|---|
| Mean absolute error vs expert cover | **3.7 pp** [2.9, 4.6] | 5.2 pp [4.4, 6.1] |
| Bias (model minus expert) | +1.8 pp [0.7, 2.9] | +2.7 pp [1.6, 3.9] |
| Pearson r / concordance | 0.959 / 0.952 | 0.946 / 0.926 |
| Hard-coral recall / precision per point | 0.880 / 0.792 | 0.795 / 0.722 |

Change between consecutive visits, no-learning baselines on the ConvNeXt-T cover (81 site pairs
with enough photos and expert points; labels from the experts' own points):

| Baseline | Changed pairs caught (of 41) | Wrong direction | False alarms on stable pairs (of 40) |
|---|---|---|---|
| Count points, then subtract (abs change >= 10 pp) | 35 | 0 | 3 |
| Average probabilities, then subtract | 33 | 0 | 3 |
| Expert significance rule on model points | 33 | 0 | 2 |

The pair model with its conformal REVIEW rule is next; its settings and tests are fixed in the
test plan.

### Reproduce

No data is committed; the steps run on Google Drive data with the Colab notebooks in
`notebooks/`, in order (04 to 09). The test table is notebook 08 section 3; the NOAA tables are
sections 1 and 2.

```bash
python -m reefwatch.evaluation.test_eval --root "$ROOT" --patches /content/test_patches
```

Once scored, the command prints the stored result instead of scoring again.

## Setup

```bash
uv sync --extra dev          # core + test/lint tools
uv run pre-commit install    # ruff + large-file guard on every commit
uv run pytest -q
```

Training (Colab/Kaggle): `uv sync --extra train`. Demo app: `uv sync --extra app`.

## Data

No data is committed. See [`data/README.md`](data/README.md) for download steps and
[`docs/DATA_LICENSES.md`](docs/DATA_LICENSES.md) for licences.

## Layout

```
configs/        taxonomy.yaml (single label source), data.yaml
src/reefwatch/  data, models, comparability, change, perturb, decision, evaluation
tests/          pytest suite (fast tests run in CI)
docs/           DECISIONS, TEST_PLAN, DATA_LICENSES
reports/        figures and tables generated from results/
app/            Streamlit demo
```

## Licence

Code: MIT. Data keeps its own licence (ReefNet annotations are CC BY-NC-SA 4.0, so no commercial use
of models trained on them).
