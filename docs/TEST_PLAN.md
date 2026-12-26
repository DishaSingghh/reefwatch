# Test plan (written before touching the test data)

Status: **LOCKED** on 2026-12-25, before the ReefNet test split was scored and before any model
output on NOAA site pairs was seen. The commit that set this status is the reference (`git log
docs/TEST_PLAN.md`). Any later change goes under *Deviations* with its date and reason.

Writing this down first keeps the final numbers honest: nothing gets tuned after seeing results.

## Test data

- **ReefNet test split** (official protocol), frozen by `data/splits/TEST_HASH.txt`. Used once,
  for the classifier comparison (H4).
- **NOAA permanent-site pairs**: consecutive visits to the same site, labelled from expert points
  only (`reefwatch.change.pairs`): 50 CHANGE, 46 NO_CHANGE, 115 AMBIGUOUS (excluded from alert
  metrics). The unit is the visit (about 30 photos, 10 points each). NOAA was never used for
  training, calibration or tuning of the classifier.

## Hypotheses

- **H1 (false alerts)**: on real NO_CHANGE pairs, the full system P raises fewer false change
  alerts than plain subtraction B0, compared on the pairs P accepts (matched coverage).
- **H2 (sensitivity)**: on real CHANGE pairs, P's recall among the pairs it accepts is not lower
  than B0's by more than 10 percentage points (non-inferiority margin).
- **H3 (abstention)**: at P's coverage, P's error among its accepted pairs is lower than the error
  of A4 (same pair model, plain 0.5 threshold) among the same number of its most confident pairs.
- **H4 (classifier)**: the fine-tuned ConvNeXt-T has higher macro recall over coral genera
  (within corals, logit-adjusted) than the DINOv2 linear probe on the ReefNet test split.

The four are tested with a Holm correction at family-wise alpha = 0.05.

## Primary metric

False-change rate = P(output = LIKELY_CHANGE | expert label = NO_CHANGE), on real NOAA pairs.

## Methods compared (real pairs)

| ID | Method |
|---|---|
| B0 | Plain subtraction: LIKELY_CHANGE if abs(hard-coral cover change) >= 10 pp, counted cover |
| B1 | Hard gates (below), then B0 |
| B2 | Statistical: abs(change) >= 10 pp and p < 0.05 with the cluster-robust SE, averaged cover |
| P | Hard gates, pair model, class-conditional (Mondrian) conformal decision |
| A1-A4 | P without quality features / without registration / without model-uncertainty features / without conformal (LIKELY_CHANGE if p >= 0.5, else NO_CLEAR_CHANGE) |

## Fixed settings

- **Classifier**: ConvNeXt-T, tier S, official protocol, seed 0 (`results/convnext_s_official_seed0`),
  prior correction + temperature (fitted on cal) for probabilities, logit adjustment tau (chosen on
  val) for per-point decisions. Comparison: DINOv2 ViT-B/14 linear probe, C chosen on val.
- **Change label**: CHANGE if abs(delta) >= 10 pp and p < 0.05 (cluster-robust SE, photos as
  clusters); NO_CHANGE if abs(delta) <= 3 pp; AMBIGUOUS otherwise or with fewer than 100 expert
  points or 10 photos per visit.
- **Model cover**: at the expert point locations only; averaged calibrated hard-coral probability
  (counted cover for B0).
- **Overlap check**: NOAA photos matching a ReefNet train, val or cal image (same file stem, or
  pHash within 8 bits) are left out.
- **Hard gates** (only ever add REVIEW): a photo is unusable if unreadable, if more than 25% of
  its pixels are clipped, or if its log Laplacian variance is below the 2nd percentile of all
  fetched NOAA photos (computed without labels). A pair goes to REVIEW if either visit keeps
  fewer than 10 usable photos or 100 usable expert points.
- **Pair features** (13): abs_z (abs(change) / SE), abs_delta, delta_algae (change in other algae);
  d_cast, d_haze, d_lapvar, d_lum (difference of the visits' median photo values); min_lapvar,
  max_clip (worse visit); inlier_ratio, n_inliers (median over same-quadrat photo pairs) and
  reg_ok_frac (share of them above the inlier-ratio threshold that rejects 95% of
  different-quadrat pairs); mean_entropy and ood_knn (visit means, larger of the two visits).
  Missing values: median of the training folds.
- **Pair model**: logistic regression on standardised features, L2, C = 1.0, no tuning.
  Comparison: HistGradientBoostingClassifier (max_depth 3, 200 iterations, learning rate 0.1,
  min_samples_leaf 10, increasing in abs_z and abs_delta), 5 seeds averaged.
- **Conformal**: alpha0 = 0.05 (false change), alpha1 = 0.20 (missed change). Scores p for
  NO_CHANGE and 1 - p for CHANGE; quantile at level ceil((n + 1)(1 - alpha)) / n per class.
  LIKELY_CHANGE only if the set is {CHANGE}, NO_CLEAR_CHANGE only if it is {NO_CHANGE}, else REVIEW.
- **Cross-fitting** (too few pairs for separate calibration and test sets): nested
  leave-one-site-out. For each held-out site, the pair model is cross-fitted by site on the other
  sites to get out-of-fold calibration scores, the conformal quantiles come from those, the final
  model is fitted on all other sites, and only then is the held-out site scored.

## Analysis

- Intervals: 2,000 bootstrap resamples (seed 0); sites for NOAA metrics, images for the ReefNet
  test split. Method comparisons use the same resamples (paired), plus an exact McNemar test for
  one binary metric on the same pairs.
- Every rate is reported with its n and the coverage (share not sent to REVIEW) next to it.
- Risk-coverage curve: alpha0 swept from 0.01 to 0.30 for the figure only; the claim is at 0.05.
- NOAA cover agreement: MAE, bias, RMSE, Pearson r, Lin's concordance per visit.

## Exclusions

AMBIGUOUS pairs (alert metrics only); pairs whose visits lack enough scored photos or expert
points; photos flagged by the overlap check. Every exclusion is counted in the output.

## What a good result looks like

- On real NOAA pairs, P raises fewer false change alerts than plain subtraction while catching
  about as many real changes, and its false-change rate among answered pairs stays near 5%.
- On the synthetic stress test (reported separately, labelled synthetic), plain subtraction gets
  worse as the degradation gets stronger; P degrades less or abstains.

## Deviations from the original guide

1. Real pairs come from NOAA permanent sites, not Moorea (MLC); H4 compares the two classifiers on
   the ReefNet test split instead of MLC transfer.
2. One classifier seed (seed 0), not a 3-seed ensemble, and tier S only: chosen on 2026-12-25 to
   score now; a later model may be scored on the same test split only under the rule in
   `docs/DECISIONS.md`, with both versions reported.
3. The visit, not the single quadrat photo, is the unit; the change SE is the cluster-robust
   analytic one instead of a point bootstrap.
4. The sharpness gate comes from the label-free distribution of NOAA photos (no full ReefNet
   images are kept); the "cannot align and conditions differ" gate is left to the pair model,
   which sees those features.
5. The synthetic part of H1 is tested in the stress test and reported on its own.
6. 2026-12-25, after the lock and before any NOAA-pair result: two wording fixes, no change of
   method. *Pair features (13)* was a miscount: the list names 14 and all 14 are used. The
   one-sided p-values that go into the Holm correction are: H1, the exact McNemar test on the
   stable pairs P accepts (pairs where only one of B0 and P raises a false alarm); H2, the share
   of site resamples where P's recall minus B0's is at or below -10 pp; H3, the share of site
   resamples where P's error is not below A4's; H4, the share of image resamples where the
   difference is not above 0.
7. 2026-12-25, before any NOAA-pair result: the boosted comparison model uses no randomness
   with the fixed settings (no early stopping, all features), so its 5 seeds give identical
   models. It is fitted once; the result equals the 5-seed average (checked by a test).
8. 2026-12-26, after version 1's results: the planned larger classifier is trained as version 2
   (tier M added, 3 seeds; rules in `docs/DECISIONS.md`, 2026-12-26), with every choice made on
   train / val / cal. The test split and the NOAA pairs are scored once more with it, every other
   setting here unchanged, and both versions are reported. Version 1 stays the scored result of
   deviation 2.

## What this project does not do

Explain why a reef changed, score reef health, or detect bleaching.
