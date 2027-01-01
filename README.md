# ReefWatch

Comparability-aware, abstaining change alerts for repeat coral-reef photo-surveys.

Given two photo-surveys of the same reef site, ReefWatch returns one of:

| Output | Meaning |
|---|---|
| `LIKELY_CHANGE` | likely visible habitat change |
| `NO_CLEAR_CHANGE` | no clear visible change |
| `REVIEW` | evidence insufficient (too few usable photos or points to decide) |

It is decision support for image review, not an ecological diagnosis. Out of scope: causes of change, reef health scores, bleaching or disease diagnosis, species-level ID.

**Project question.** Do image-comparability signals and calibrated abstention reduce false change
alerts compared with naively subtracting two cover estimates?

**Short answer so far (version 1):** on real NOAA survey pairs, no. A plain significance test on the
classifier's calibrated cover, with photo-clustered errors, raised the fewest false alarms (5%) and
answered every pair; the learned abstaining rule matched its false alarms but caught far fewer
changes. The write-up is [`docs/REPORT.md`](docs/REPORT.md), the model card
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Status

| Part | State |
|---|---|
| Patch classifier (ConvNeXt-T on ReefNet patches, calibrated) | trained; DINOv2 linear probe as baseline |
| Real repeat surveys (NOAA permanent sites, 2012-2025) | expert change labels and photos ready |
| Evaluation (frozen test set, NOAA cover, no-learning baselines) | done, see [Results](#results) |
| Comparability-aware pair model and abstaining decision rule | evaluated: no gain over a significance test on real pairs ([Results](#results)) |
| Version 2 classifier (about 23,000 training images, 3 seeds) | data built; seed 0 at 3 of 15 epochs, training continues on an AWS GPU |
| Synthetic stress test (degraded NOAA photos, reef unchanged) | code ready, not run yet |
| Demo app with PDF report | built, see [Demo app](#demo-app); not deployed yet |
| Write-up and model card | [`docs/REPORT.md`](docs/REPORT.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) (version 1) |

Evaluation rules are written down in [`docs/DECISIONS.md`](docs/DECISIONS.md) and the locked
[`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) before results are produced. The Colab notebooks in `notebooks/` run each step on Google Drive data, in order;
`scripts/aws_train_v2.sh` runs version 2 training on an AWS GPU machine (notebook 12) or a free Kaggle notebook (notebook 13) when Colab's free GPU time runs out.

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

### Change alerts: ReefWatch against the baselines (final run, once)

All methods on the same 81 site pairs (41 changed, 40 stable, 70 sites). Every pair was scored by
nested leave-one-site-out, so neither the pair model nor the conformal thresholds that judged a
pair had seen its site. Brackets: 95% intervals from 2,000 resamples of sites.

| Method | False alarms on stable pairs | Changes caught | Pairs answered |
|---|---|---|---|
| B0 plain subtraction (counted cover, abs change >= 10 pp) | 7.5% [0, 16] | 85.4% [74, 95] | 100% |
| B1 hard photo gates, then B0 | 7.5% [0, 16] | 82.9% [71, 94] | 98.8% |
| **B2 significance test on the model's cover** | **5.0% [0, 12]** | **80.5% [68, 93]** | 100% |
| P ReefWatch: gates, pair model, conformal REVIEW | 5.0% [0, 12] | 51.2% [36, 67] | 84.0% |
| P with gradient boosting | 5.0% [0, 12] | 19.5% [8, 32] | 66.7% |
| A1: P without photo-quality features | 5.0% [0, 12] | 56.1% [40, 72] | 85.2% |
| A2: P without registration features | 5.0% [0, 12] | 41.5% [26, 57] | 81.5% |
| A3: P without model-uncertainty features | 5.0% [0, 13] | 51.2% [36, 68] | 82.7% |
| A4: P's pair model with a plain 0.5 threshold | 10.0% [2, 21] | 82.9% [71, 93] | 98.8% |

Hypotheses from the test plan, Holm-corrected: H1 (P raises fewer false alarms than B0) p = 0.50,
H2 (P's recall within 10 points of B0's) p = 0.64 and H3 (P's REVIEW beats ranking by confidence)
p = 0.998 are **not supported**; H4 (ConvNeXt-T beats the probe) p < 0.001 is supported.

What this shows:

- **On real survey pairs, the learned abstaining rule did not improve on a plain significance
  test on the model's cover.** B2 had the fewest false alarms while answering every pair.
- NOAA photos are standardised surveys with few comparability problems, and registration carried
  no signal (next section). With about 80 pairs to learn from, the extra features mostly added
  noise.
- A 5% false-change guarantee with about 40 stable calibration pairs sets a high bar for a change
  call: P matched B2's false-alarm rate at a large cost in changes caught.
- Whether comparability signals help when photos are degraded is the next test (synthetic stress
  test on the NOAA photos).

### Repeat photos at NOAA permanent sites are not co-located

Photos with the same transect replicate and photo number at consecutive visits (1,440 pairs) were
registered (ORB features, MAGSAC homography) and compared with photos of different quadrats from
the same visit (1,610 pairs). They aligned no better: median 5 matched points, and 4% passed the
threshold that rejects 95% of the different-quadrat pairs. By eye, even the best-matched pairs show
different colonies: divers re-lay the transect tape each visit, and a photo of about 1 m² does not
land on the same patch years later. So change is compared per visit (about 30 photos of the same
habitat), never photo by photo.

### Reproduce

No data is committed; the steps run on Google Drive data with the Colab notebooks in
`notebooks/`, in order (04 to 09). The test table is notebook 08 section 3; the NOAA cover tables are
sections 1 and 2; the pair results are notebook 09.

```bash
python -m reefwatch.evaluation.test_eval --root "$ROOT" --patches /content/test_patches
```

Once scored, the command prints the stored result instead of scoring again.

## Demo app

[`app/streamlit_app.py`](app/streamlit_app.py) compares two surveys of one site (all photos of the
site at two times) with the rule that did best on real pairs: a 5 x 5 grid of scored points per
photo, the evaluation's photo gates, cover with photo-clustered errors, and the significance test.
It answers `REVIEW` when a survey has fewer usable photos or points than the tested pairs (10 and
100). Pages: **Compare** (uploads), **Result** (decision and reasons, points on the photos, cover per
group with 95% intervals, photo quality, PDF report), **Evidence** (this README's Results section)
and **About and limits** (model card, licences). Its logic is in `src/reefwatch/demo` and tested.

```bash
uv sync --extra app
# Pack a finished run into a small folder (summary, calibration, weights, checksums).
python -m reefwatch.demo.bundle --run "$ROOT/results/convnext_s_official_seed0" --out models/reefwatch_v1
uv run streamlit run app/streamlit_app.py
```

The app loads `model.run` from [`configs/app.yaml`](configs/app.yaml), or the folder named by
`REEFWATCH_MODEL_RUN`. Weights never go into Git. To deploy on Streamlit Community Cloud, upload the
bundle folder to a Hugging Face model repository, set `REEFWATCH_HF_REPO` (and `HF_TOKEN` if the
repository is private) in the app's secrets, and deploy `app/streamlit_app.py`;
[`app/requirements.txt`](app/requirements.txt) installs CPU-only PyTorch. The weights carry the
training labels' licence (CC BY-NC-SA 4.0: non-commercial, share-alike).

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
configs/        taxonomy.yaml (single label source), data.yaml, one file per step, app.yaml
src/reefwatch/  data, models, comparability, change, perturb, decision, evaluation, demo
tests/          pytest suite (fast tests run in CI)
docs/           REPORT, MODEL_CARD, DECISIONS, TEST_PLAN, DATA_LICENSES
reports/        figures and tables generated from results/
app/            Streamlit demo
notebooks/      Colab notebooks, one per step
scripts/        aws_train_v2.sh (version 2 training on an AWS GPU machine or Kaggle)
```

## Licence

Code: MIT. Data keeps its own licence (ReefNet annotations are CC BY-NC-SA 4.0, so no commercial use
of models trained on them).
