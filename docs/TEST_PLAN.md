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

## Synthetic stress test (added 2026-12-26, before any stress-test output)

The question: if the repeat survey of a site is photographed in worse conditions, does plain
subtraction report change that is not there, and does P protect against that better than B0 and
B2? Synthetic, so reported apart from H1 to H4 and labelled as such.

- **Pairs**: the pairs of the final evaluation (`results/pair_eval/pairs.csv`). In each condition
  every photo of the later visit is degraded; the earlier visit stays as stored. The reef in the
  photos does not change, so the experts' label still holds. **Null pairs**: (later visit
  rendered without degradation, the same visit degraded), where the true change is zero.
- **Conditions** (`configs/stress.yaml`): level 0 (rendered, not degraded) and 10 families at
  levels 1, 3 and 5: clear water, turbid water, light spectrum, exposure, strobe falloff, defocus,
  motion blur, sensor noise, JPEG and combined. Viewpoint is left out: NOAA's repeat photos are
  not taken from the same spot (no real pair registers), so a shifted frame changes nothing the
  system relies on and would only move the expert points off their labels. B-null-2 pairs are
  left out: the real pairs already pair two different sets of photos.
- **Rendering**: each photo is read again at full resolution from NOAA's archive and must give
  back its stored patches (mean difference at most 1 grey level; otherwise it is left out and
  counted). It is shrunk to half resolution (the scale of the stored patches), degraded once per
  condition as a whole photo, and the patches (256 px, JPEG 90) and the 1024 px copy (JPEG 90)
  are cut from that one image. Random values of a single shot (motion direction, noise) are drawn
  per photo, those of a survey (exposure direction; water and blur type of the combined family)
  once per visit, with seeds from SHA-256 of the names.
- **Colour calibration** (before rendering, no labels): levels 1, 3 and 5 of clear water, turbid
  water and light spectrum move a visit's colour (median ln r_rg and ln r_bg of its photos) as
  far as the 60th, 80th and 95th percentile of how far real NOAA visit colours lie from the
  typical visit (`reefwatch.perturb.calibration`). The other families keep their configured
  levels. For every condition the share of real pairs with a smaller quality gap (cast, haze,
  sharpness, light, clipping) is reported, so levels beyond anything real are visible.
- **Scoring**: the locked classifier (deviation 2), exactly as for the NOAA predictions. Quality
  features and registration (against the earlier visit's photo of the same quadrat) are computed
  again on the degraded copy.
- **Methods**: B0, B1, B2, P, A1 and A4 as fixed above. For P, A1 and A4 each held-out site uses
  the pair model and conformal thresholds of the final evaluation, fitted on the other sites'
  real, undegraded pairs: the pair model never sees a degraded pair. The hard gates keep the final
  evaluation's thresholds. Null pairs get B0, B1 and B2 only, because P's registration and
  change-size features have no meaning for a set of photos paired with itself.
- **Metrics**, per condition: false-change rate on the stable pairs (LIKELY_CHANGE / stable
  pairs; REVIEW is not an alarm), changes caught on the changed pairs, wrong-way calls and
  coverage; on null pairs, the false-change rate and the fake cover change in pp. 95% intervals
  from the final evaluation's 2,000 site resamples.
- **Hypotheses** (own Holm correction, family-wise alpha 0.05), pooled over the 30 degraded
  conditions: **S1** (the synthetic part of H1, deviation 5): P's false-change rate on stable
  pairs is lower than B0's. **S2** (added after version 1's results, where B2 was the best method
  on clean pairs): the same against B2. One-sided p = share of site resamples where the
  difference is not above 0. Recall and coverage are reported next to both, because abstaining
  always lowers false alarms.
- **Checks**, printed before any result: the level-0 render must reproduce the stored hard-coral
  cover of every degraded visit within 1 pp, and P as refitted here must give the final
  evaluation's probabilities on the clean pairs. If either fails, no stress result is reported
  until the cause is fixed, and the fix may not depend on stress results.
- Run once per classifier version, into `results/stress` (version 1) and `results/stress_v2`.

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
9. 2026-12-26, before any stress-test output: the stress test's design is written down in its
   own section (*Synthetic stress test*). The original guide degraded single photos (B-null and
   B-null-2 pairs of one image); on NOAA the visit is the unit, so whole visits are degraded and
   the real pairs provide the labels.

## What this project does not do

Explain why a reef changed, score reef health, or detect bleaching.
