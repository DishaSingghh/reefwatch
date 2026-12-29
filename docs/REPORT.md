# ReefWatch: project write-up

Version 1 results, written 2026-12-29. Version 2 (a larger classifier) and the synthetic stress
test are still to run; their sections say so and hold no numbers yet.

## 1. Summary

ReefWatch compares two photo surveys of the same reef site and says whether hard-coral cover
changed visibly: `LIKELY_CHANGE`, `NO_CLEAR_CHANGE`, or `REVIEW` when the photos can't support a
decision. Underneath it is a point classifier trained on ReefNet and an explicit statistical
decision rule, all tested on NOAA survey sites the classifier never saw.

| Question | Answer (version 1) |
|---|---|
| Does the fine-tuned classifier beat a strong frozen baseline? | Yes. Macro recall over coral genera 0.456 vs 0.344 for a DINOv2 linear probe, difference +0.113 [0.100, 0.126] on ReefNet's test set |
| Does it measure hard-coral cover the way experts do, on new sites? | Close. On 161 NOAA visits, mean absolute error 3.7 points, r = 0.959, slight overestimate (+1.8 points) |
| Which change rule raises the fewest false alarms on real survey pairs? | A plain significance test on the model's cover: 5% false alarms, 80.5% of real changes caught, every pair answered |
| Did the learned, abstaining rule (the project's original idea) help? | No. Same 5% false alarms, but far fewer changes caught (51.2%) and 16% of pairs sent to review |

The main finding is the last row, and it is a negative one: on standardised real surveys, image
comparability signals and conformal abstention added nothing to a well-calibrated cover estimate
with honest standard errors. Section 7 explains why.

## 2. The problem

Reef monitoring teams photograph the same sites every few years and estimate the cover of each
bottom type (hard coral, algae, sand...) from points on the photos. A point classifier can do the
labelling, and the obvious way to detect change is to subtract the two cover estimates. That
raises false alarms for two reasons:

1. **Sampling noise.** A visit is about 30 photos of 10 points each. Points in one photo are not
   independent (they share one patch of reef), so cover from 300 points is much noisier than 300
   independent draws would suggest.
2. **Comparability.** The two surveys may differ in camera, water, light or sharpness, and the
   classifier may err differently on each.

The project question, fixed at the start: **do image-comparability signals and calibrated
abstention reduce false change alerts compared with naively subtracting two cover estimates?**

## 3. Data

| Role | Data | Size used |
|---|---|---|
| Train / validate / calibrate the classifier | ReefNet 1.0 expert point labels (CC BY-NC-SA 4.0), photos fetched from public CoralNet sources | Version 1: 4,637 training images (about 1.4% of ReefNet) |
| Classifier test | ReefNet's own test images, official split, frozen by hash | 2,470 images, 62,320 points |
| Real change test | NOAA PIFSC permanent sites, Pacific, 2012-2025: photos and expert points, never used for training or tuning | 161 visits at 80 sites for cover; 81 labelled site pairs at 70 sites for change |

**Change labels come from the experts' points only**, never from a model, so the evaluation is not
circular. For two consecutive visits to a site (`reefwatch.change.pairs`):

- `CHANGE`: hard-coral cover changed by at least 10 points and a two-sided test gives p < 0.05;
- `NO_CHANGE`: it changed by at most 3 points;
- `AMBIGUOUS` otherwise, or when a visit has fewer than 100 expert points or 10 photos (left out
  of the change metrics).

The test uses a cluster-robust standard error with photos as clusters (section 4.3). Of 211 site
pairs, 50 were `CHANGE` and 46 `NO_CHANGE`; 81 of those (41 and 40) had enough fetched photos and
scored points for the final evaluation.

## 4. Method

### 4.1 Point classifier

ConvNeXt-T (ImageNet-22k weights), fine-tuned on a 512 px square around each labelled point
(stored at 256 px, central 224 px read). It predicts 54 classes: 48 coral genera and 6 functional
groups. Rare classes are drawn more often (probability proportional to the square root of class
size), and only mild colour changes are used in training, so that robustness to water and light
is measured later instead of being trained in. Baseline: a linear probe on frozen DINOv2 ViT-B/14
features, on the same patches and splits.

### 4.2 Calibration

Probabilities matter here because cover is an average of probabilities. On a separate calibration
split: a correction for the training sampler's class prior, then one temperature fitted by
log-likelihood. Per-point decisions (for macro recall) use logit adjustment with a strength chosen
on validation.

### 4.3 Cover and its uncertainty

Cover of a group for a visit = mean calibrated probability of that group over the visit's points.
Averaging probabilities rather than counting top-1 labels keeps a model that is unsure between two
groups from rounding every such point the same way. The standard error is the ratio-estimator
(linearised) one with photos as clusters:

    p = sum(h_i) / sum(n_i),   Var(p) = m / (m - 1) * sum((h_i - p n_i)^2) / (sum n_i)^2

for m photos with summed probabilities h_i over n_i points. With photos that are all coral or all
sand, this is much larger than the binomial error, as it should be.

### 4.4 Change rules compared

| ID | Rule |
|---|---|
| B0 | Plain subtraction of counted cover: change if the difference is at least 10 points |
| B1 | Hard photo gates (clipped or blurred photos removed; too few left = REVIEW), then B0 |
| B2 | Significance test on averaged cover: at least 10 points and p < 0.05 (the label rule, applied to the model) |
| P | ReefWatch: gates, a logistic pair model on 14 features (cover change and its z-score, photo-quality gaps, registration, model uncertainty), then a class-conditional conformal decision with 5% target false-change rate; REVIEW when the conformal sets disagree |
| A1-A4 | P without quality features / registration / uncertainty / conformal step |

### 4.5 Evaluation design

- **Rules first.** Metrics, hypotheses, thresholds and every setting were written in
  [`TEST_PLAN.md`](TEST_PLAN.md) and locked before the test split or any NOAA pair was scored.
  Later changes are dated deviations.
- **One run.** The ReefNet test split was scored once; the pair evaluation was run once.
- **No site leakage.** With only 81 pairs there is no room for separate calibration and test sets,
  so every pair was scored by nested leave-one-site-out: the pair model and its conformal
  thresholds were fitted without the held-out site.
- **Overlap check.** 25 NOAA photos that also appear in ReefNet's training, validation or
  calibration images (same name and perceptual hash) were left out.
- **Hypotheses**, Holm-corrected: H1 P has fewer false alarms than B0; H2 P's recall is within 10
  points of B0's; H3 P's REVIEW beats ranking pairs by confidence; H4 ConvNeXt-T beats the probe.

## 5. Results (version 1)

Full tables with intervals: the README's Results section.

**Classifier (ReefNet test set).** Macro recall over coral genera 0.456 [0.443, 0.472] vs 0.344
[0.331, 0.357] for the probe; over functional groups 0.652 vs 0.540. Validation had shown 0.691,
because validation images come from the same sources as training images; the test number is the
one to quote. H4 supported (p < 0.001).

**Cover on NOAA sites.** Mean absolute error 3.7 points [2.9, 4.6] per visit against expert cover
(probe 5.2), bias +1.8 points, Pearson r 0.959, concordance 0.952.

**Change decisions on 81 NOAA site pairs** (41 changed, 40 stable, 70 sites):

| Rule | False alarms (stable pairs) | Changes caught | Pairs answered |
|---|---|---|---|
| B0 plain subtraction | 7.5% [0, 16] | 85.4% [74, 95] | 100% |
| B1 gates, then B0 | 7.5% [0, 16] | 82.9% [71, 94] | 98.8% |
| **B2 significance test** | **5.0% [0, 12]** | **80.5% [68, 93]** | **100%** |
| P ReefWatch pair model + conformal | 5.0% [0, 12] | 51.2% [36, 67] | 84.0% |
| A4 pair model, plain 0.5 threshold | 10.0% [2, 21] | 82.9% [71, 93] | 98.8% |

H1 (p = 0.50), H2 (p = 0.64) and H3 (p = 0.998) are not supported.

**Registration.** Photos with the same transect and photo number at consecutive visits (1,440
pairs) aligned no better than photos of different quadrats from one visit (1,610 pairs): median 5
matched points; 4% passed a threshold that rejects 95% of the different-quadrat pairs. Divers
re-lay the tape each visit, and a photo of about 1 m² does not land on the same patch years later.

## 6. What the app does with this

The demo app ([`app/streamlit_app.py`](../app/streamlit_app.py)) uses the rule that won, not the
one the project hoped for: per survey, a 5 x 5 grid of points on every photo, the same patch
cutting and calibrated scoring as the evaluation, the same photo gates, cover with photo-clustered
errors, and B2 for the decision. It answers `REVIEW` when a survey has fewer usable photos or
points than the tested pairs had (10 photos, 100 points), and still shows the estimates. Surveys
are compared as a whole, never photo by photo, because of the registration finding. Every page
draws its numbers from the repository (the Evidence page is the README's Results section), and the
PDF report records the code commit, model checksum and every photo's SHA-1.

## 7. Why the learned rule did not help

1. **Clean data.** NOAA photos are standardised surveys: same protocol, similar cameras, few badly
   exposed or blurred photos (one pair of 81 failed the gates). Comparability features have little
   to explain when photos are comparable.
2. **Registration carried no signal.** Repeat photos are not of the same spot, so the three
   registration features were noise.
3. **Too few pairs to learn from.** About 80 labelled pairs for a 14-feature model: the extra
   features mostly added variance. The significance test needs no fitting at all.
4. **Conformal guarantees are expensive with few calibration pairs.** A 5% false-change guarantee
   from about 40 stable calibration pairs per fold sets a high bar for a change call, so P matched
   B2's false-alarm rate by answering fewer pairs and missing more changes.

What did work is the less glamorous part: calibrated probabilities, averaging them instead of
counting labels, and an error estimate that respects how photos cluster points. That alone took
plain subtraction's 7.5% false alarms to 5% while answering every pair.

## 8. Limitations

- Version 1 trained on about 1.4% of ReefNet; one training seed.
- Change was tested on one region and one survey protocol (NOAA Pacific permanent sites), on 81
  pairs: intervals are wide (false alarms 0-12%).
- Only hard-coral change is decided; other groups are reported, not tested.
- The classifier slightly overestimates hard coral on NOAA photos (+1.8 points).
- Whether comparability signals help on degraded photos is not known yet (next section).
- The app's grid points are not the experts' points the evaluation used.

## 9. Next

- **Version 2** (rules fixed on 2026-12-26, before training): about 23,000 training images, three
  seeds averaged, probe refitted, all choices on train / validation / calibration only; scored
  once on the same test sets, with every result reported next to version 1, which stays as it is.
  The pair rules are not changed after version 2's results.
- **Synthetic stress test** ([`TEST_PLAN.md`](TEST_PLAN.md), *Synthetic stress test*): NOAA photos
  re-rendered under murkier water, other light, blur, noise and compression, where the reef is
  unchanged by construction, so any change call is a false alarm. This is where comparability
  signals and abstention could still earn their place.
- **Deployment** of the app on Streamlit Community Cloud with the model hosted outside Git.

## Reproduce

No data or weights are committed. The Colab notebooks in `notebooks/` run each step on Google
Drive data in order (04 to 09 for version 1, 10 for the stress test, 11 for version 2). Results
land in versioned folders, and a scored result prints instead of being scored again.
