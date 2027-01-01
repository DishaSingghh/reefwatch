# Decisions log

One dated entry per decision. Never edit an old entry; add a new one that supersedes it.

## 2026-10-29 — Repository lives in project files until GitHub is connected
- **Decision:** scaffold built as a local git repo at `/mnt/project-files/reefwatch`.
- **Why:** no GitHub repository is connected to the project yet.
- **Next:** create `reefwatch` on GitHub, `git remote add origin ...`, push `main`.

## 2026-10-29 — Repository moved to GitHub
- **Decision:** remote `origin` = https://github.com/DishaSingghh/reefwatch; supersedes the entry above.

## 2026-10-29 — Python and tooling
- **Decision:** `requires-python >=3.11`, uv, ruff (lint + format), pytest, pre-commit, GitHub Actions.
- **Why:** Colab runs 3.11+; one tool each for env, lint and test keeps setup small.

## 2026-10-29 — Active path
- **Decision:** Path A (real MLC same-quadrat pairs), pending the quadrat-link check.
- **Quadrat-link check:** PASS if at least 100 quadrats appear in 2+ years with explicit IDs. Otherwise switch
  to Path B and record it here.

## 2026-11-12 — Moorea photos are for testing only
- **Decision:** the 2008–2010 Moorea photos are used only as real before/after test pairs. The point
  classifier trains on ReefNet alone; nothing is trained, tuned or calibrated on Moorea.
- **Why:** the photos are old, so they are not used to teach the model; they remain a valid record of
  what each quadrat looked like in its survey year, which is what a change test needs.

## 2026-11-12 — NOAA permanent sites become the main before/after test set
- **Decision:** test pairs come mainly from NOAA NCRMP permanent-site photos (2012–2025). Moorea stays
  as an optional extra check. Both are test only.
- **Why:** newer data; per-point labels with x/y positions; fixed sites revisited across years.
- **Caveat:** divers re-lay the tape from a permanent stake each visit, so photo N in two years shows
  roughly the same patch. Site-level cover change is the reliable comparison; photo pairs are approximate.

## 2026-11-24 — ReefNet labels mapped to the six functional groups
- **Data:** the full CSV has 5,935,899 points, 0 rejected at ingest. Broad categories: Algae 3,177,343;
  Hard corals 1,220,741; Abiotic background 1,132,663; Other biota 302,024; Unsorted 103,128.
  Official split: train 4,762,555, test 1,173,344. (The paper's 924,626 points are the coral
  benchmark subset.)
- **Decision:** the 50 most common labels (99.4% of points) are mapped one by one in
  `configs/taxonomy.yaml`; rarer labels use their broad category. Hard substrate joins sand and
  rubble as bare substrate; Millepora counts as hard coral; Octocorallia is soft coral; Zoantharia,
  Corallimorpharia, sponges, seagrass and other animals are `other`; Unsorted, Unknown, Shadow and
  Human objects are excluded.
- **Check on the full list (128 labels):** 0 unmapped. Water (1,825 points, under Abiotic background)
  was falling back to bare substrate; it is now excluded. Resulting shares: other_algae 47.3%,
  hard_coral 22.5%, sand_rubble 15.0%, cca 10.1%, other 3.3%, soft_coral 1.8%.

## 2026-11-24 — Coral classes and dead coral
- **Coral classes (L2):** the label workbook has no list of the paper's 39 classes, so the paper's
  stated count rules were applied to the full CSV (>= 100 points; >= 3 sources with >= 10 points
  each; genus level, Fungiidae as "Fungia"; generic "Hard coral" left out). 48 labels pass; the
  paper's further expert-review removals can't be reproduced. Classes are in `l2_classes`.
- **Dead coral:** the workbook sorts labels such as "Acropora Dead" under the genus. In the CSV this is
  177,442 points (14.5% of hard-coral points; 171,724 of them under the generic "Hard coral").
  Dead coral now counts as bare substrate (`sand_rubble`), not live hard coral, and is not used as a
  coral-class example. Bleached coral (13,890 points) stays live hard coral with its genus.

## 2026-11-24 — Training subsets

- Images are picked class by class, rarest class first, taking one image per source in turn
  (seeded shuffle), until each class has `quota_cap` points or the image budget runs out. No source
  may supply more than 25% of a tier's images.
- Tier S uses a cap of 500 points per class, not 1000. At 1000 the 6,000-image budget ran out
  after 30 of the 54 classes, leaving 20 common genera short (Diploastrea had 27 points). At 500
  every class reaches its target with 5,884 images.
- Tier M keeps a cap of 4000 and reaches every target with 29,673 images.
- The test tier (from ReefNet's own test split) uses a cap of 300: 2,728 images, every class but
  one at target. Some classes are tiny in the test split (Seriatopora has 3 points).

## 2026-12-19 — Fetching CoralNet images and cutting patches

- Images are found on CoralNet by name inside their source (CoralNet's "image name contains"
  search, then an exact match on the name without extension: ReefNet lists `P8280226.png` where
  CoralNet has `P8280226.JPG`). The full-size file comes from the image's page.
- Source IDs are fixed in `configs/coralnet_sources.yaml` (68 sources across S, M and test).
  Five sources were renamed on CoralNet since ReefNet was built; three are now private and can't be
  downloaded: Maunalua Bay Nearshore (official) (4 images in S), CREP-REA NWHI 2017 Tiny Photos
  (2 in S) and Southern Arabian Gulf Biodiversity Assessment 2019 (192 in the test subset). Those
  images stay in the fetch log with status `source_private`.
- ReefNet `Row`/`Column` are full-resolution pixels (y, x) and `Resolution` is width x height
  (checked on one image: 4608 x 3456 = 15,925,248). A downloaded image whose size differs is logged
  as `size_mismatch` and not cut.
- Patches: 512 px square centred on the point, mirrored at the image edge (flag `padded`), shrunk to
  256 px, JPEG quality 90. Points outside the image are kept with `patch_status = outside_image`.
- At least 1.5 s between CoralNet page requests. Originals are not kept by default (disk space);
  a perceptual hash of each image is logged for de-duplication.

## 2026-12-20 — Manifests and duplicate images

- `data/manifests/images.parquet` lists every image of the S and test subsets, with a `status`;
  failed and removed images stay in it. `points.parquet` lists every point of every image that has
  a patch file; `usable` marks the ones to train or test on.
- Duplicates are found from the 64-bit pHash of each full image (computed before patches are cut).
  Two images are linked when their hashes differ in at most 8 bits, or when two ReefNet names point
  to the same CoralNet image. Linked images form groups, and each group keeps one image: a test
  image before a training image (so no training copy of a test photo survives), then the one with
  more patches. Removed images get `status = duplicate` and `dup_of`.
- Threshold checked on the real data (2026-12-21, tiers S + test, 8,354 fetched images): 87 pairs
  at distance 0 (60 of them across two sources), none at 1 to 7, one at 8, then 5, 57, 574 and 4,560
  pairs at 10, 12, 14 and 16 (pHash bits are set against the median, so every hash has 32 ones and
  distances are always even). The pair at 8 was opened by eye and is two different photos; the
  steep rise from 12 up is the normal spread of different, similar-looking reef photos.
  The threshold stays at 8: 86 of its 87 flagged pairs are true copies (99%), and the one false
  match only costs a training image (both images were in the training pool, so it is no leak).
  The train/test pair at distance 10 was also checked by eye: different photos (a framed quadrat
  of encrusting coral vs a table coral without a frame), so no near-copy crosses train and test
  just above the threshold.
  87 images removed: 60 from S, 27 from the test tier.

## 2026-12-20 — Splits

- Two protocols, both written to `data/manifests/splits.parquet` and `data/splits/<protocol>_<split>.txt`
  (image ids `<source_id>/<image_id>`):
  - `official`: ReefNet's `Train_or_Test = Test` images (the test tier) are test. The training tier
    is divided image by image into train / val / cal (80 / 10 / 10), stratified by each image's most
    common class. Comparable with ReefNet's within-source setup on a subset ("same protocol, not
    identical data").
  - `group`: whole sources go to one split. Sources linked by a duplicate group count as one.
    About 1/7 of the groups are test, 1/5 of the rest are divided into val and cal, the rest is
    train (StratifiedGroupKFold on each group's most common class, seed 42).
- `cal` is kept apart for temperature scaling and conformal thresholds.
- `data/splits/TEST_HASH.txt` holds the SHA-256 of each protocol's sorted test ids. The split script
  refuses to write a different test set unless run with `--force`, which needs an entry here.

## 2026-12-20 — Patch classifier training setup

- One classifier head over 54 classes: the 48 coral genera (`L2:<genus>`) and the 6 functional
  groups (`L1:<group>`) for points without a genus, in `configs/taxonomy.yaml` order. L1 comes from
  the class (every genus is hard coral), so one model serves both levels.
- Reported after every epoch on val: macro recall (balanced accuracy) over the coral genera, and
  over the L1 groups without `other`, each with its class count. The best epoch is chosen on the
  genus macro recall.
- Default recipe from the guide: ConvNeXt-T (`convnext_tiny.fb_in22k_ft_in1k`), 224 px input
  cropped from the 256 px patch with the centre moved at most 16 px, flips and 90° turns, mild
  colour jitter and blur; square-root class sampler; label smoothing 0.1; drop-path 0.1; AdamW
  (backbone 1e-4, head 1e-3, weight decay 0.05), 1 epoch warm-up then cosine; fp16 on GPU;
  gradient clip 1.0; 5 epochs for tier S, early stop after 4 epochs without improvement.
- Training reads train and val only; the best model's logits on val and cal are saved for
  calibration. Test patches are not exported by default.
- Patches are exported once per Colab session from the per-image Parquet files on Drive to local
  JPEG files, because Drive is too slow for random access.
- Calibration (`reefwatch.models.calibrate`): logits are first corrected for the square-root
  sampler (add log(pi/pi_s)), then one temperature is fitted on cal (NLL). For the macro-recall
  report, logit adjustment z - tau·log(pi) with tau picked on val from -0.5 to 2 in steps of 0.25.
  ECE uses 15 equal-width bins.
- Fast baseline (`reefwatch.models.probe`): frozen DINOv2 ViT-B/14 at 224 px, feature = class token
  + mean patch token (1,536 values), standardised, multinomial logistic regression with C from
  {0.01, 0.1, 1, 10} picked on val macro recall over the genera. No class weighting.
  (2026-12-23) The regression is fitted with full-batch L-BFGS in PyTorch on the GPU instead of
  scikit-learn: same objective (C x summed cross-entropy + 0.5 ||W||^2, bias not penalised, checked
  against scikit-learn in the tests), but scikit-learn's CPU solver took 27 minutes for one C.

## 2026-12-22 — Genus metric and first calibration result

- Two genus scores are reported. `macro_recall_l2`: coral points, best of all 54 classes (a coral
  point called algae is wrong). `macro_recall_l2_within`: coral points, best coral genus only,
  which is ReefNet's genus task. Benchmark comparisons use `_within`; the stricter one shows how the
  full pipeline behaves.
- First tier S run (ConvNeXt-T, official split, seed 0): temperature 1.025 after the sampler prior
  correction (NLL on cal 0.988 -> 0.877, ECE 0.024 -> 0.015). Logit adjustment with tau = 1 raised
  genus macro recall on val from 0.646 to 0.685 but dropped L1 macro recall from 0.747 to 0.515:
  adjusting all 54 classes pushes algae and sand points towards rare genera. So adjusted logits are
  used only for the genus benchmark, never for cover.

## 2026-12-23 — First probe result and probe tuning fixes

- DINOv2 probe (tier S, official split, val): best C = 0.01 of {0.01, 0.1, 1, 10}. Genus macro
  recall within corals 0.475 raw, 0.529 with logit adjustment (tau 1.0); L1 0.591; ECE after
  temperature 0.015. The fine-tuned ConvNeXt-T scored 0.685 / 0.691 and L1 0.747 on the same split.
- Two gaps in that run: the best C sat at the end of the grid, and the float32 fit stopped on float
  precision (gradient ~5e-5; the C = 10 fit stopped after one iteration and repeated the C = 1
  result). Fixes: the fit runs in float64 and continues until the max gradient is at most 1e-6,
  every C reports whether it converged, the grid is now 0.0003 to 1, and a warning appears when the
  best C is at the grid's edge. The probe numbers above are provisional until the refit.
- (2026-12-24) The float64 fit was too slow on a CPU runtime (about 25 L-BFGS steps a minute; the
  smallest C was still at gradient 6e-5 after 700 steps). L-BFGS now works in whitened
  coordinates (W = P V, P = (X'X / n + I / (n C))^(-1/2)): same loss, same penalty on W, same
  solution, convergence still judged on the gradient with respect to W, but 4 to 6 times fewer
  steps on correlated test features. Each finished C is saved, so a disconnect loses at most one.
- (2026-12-24) Refit result, replacing the provisional numbers above. All 7 values of C converged
  (max gradient under 1e-6; 1 to 8 minutes each on a T4). Val strict genus macro recall by C:
  0.274 / 0.323 / 0.352 / 0.369 / 0.376 / 0.364 / 0.354 for C = 0.0003 ... 1, so the peak is
  inside the grid. Best C = 0.03 (chosen on the strict genus score, as for the fine-tune; the
  within-coral score peaks at C = 0.01, 0.473 against 0.465). At C = 0.03: within corals 0.465
  raw, 0.501 adjusted (tau 1.25); strict 0.376 raw, 0.492 adjusted; L1 0.595; temperature 1.184,
  ECE on val 0.055 -> 0.016. The float32 run had been close (0.475 within at C = 0.01). The
  fine-tuned ConvNeXt-T stays well ahead (within 0.685 / 0.691, strict 0.646, L1 0.747).

## 2026-12-23 — Image quality and registration

- Quality features (`reefwatch.comparability.quality`) are computed at 1024 px on the long side:
  clipped share, mean grey level, red/green and blue/green ratios of linear light, mean CIELab
  a*/b* and their length, log Laplacian variance, green-blue dark channel (haze), UCIQE and UIQM.
  The pair model sees absolute pair differences plus the worse image's sharpness and clipping.
- UCIQE and UIQM are kept for comparison only; published versions of UIQM disagree on its
  weights, so ours follows the commonly used form and is marked unverified in the code.
- Registration (`reefwatch.comparability.registration`): ORB (5,000 keypoints), Lowe ratio 0.75,
  MAGSAC++ homography (5 px). OK = 50+ inliers, inlier ratio 0.25+, scale 0.8 to 1.25 and 60%+
  overlap; WEAK = 20+ inliers and ratio 0.10+ with a plausible homography; FAIL otherwise.
  A FAIL does not force REVIEW (real change also breaks registration). Thresholds are starting
  values until checked on negative-control pairs of different quadrats.

## 2026-12-23 — Synthetic stress test

- `reefwatch.perturb.formation` re-renders one photo under different conditions, so the reef is
  unchanged by construction and any "likely change" answer on such a pair is a false alarm. These
  pairs always carry `is_synthetic = True` and are reported apart from real pairs.
- Water follows the revised underwater image formation model (Akkaynak and Treibitz, 2018): an
  extra slab of dz metres gives `I * exp(-beta_D * dz) + B_inf * (1 - exp(-beta_B * dz))` per
  colour channel, in linear RGB. Light-based families (water, light spectrum, exposure, strobe
  falloff) all work in linear RGB; blur, noise and JPEG work on the stored 8-bit image.
- Eleven families, five severity levels each (configs/perturb.yaml): clear and turbid water,
  light spectrum, exposure, strobe falloff, defocus, motion blur, sensor noise, JPEG, viewpoint,
  and a combined family (one water, light, one blur and JPEG at the same level). Blur sizes are
  set at 1024 px and scale with the image.
- The whole photo is perturbed before patches are cut, because strobe falloff and viewpoint depend
  on where a point sits in the frame. Viewpoint moves the points with the same affine transform and
  marks points that leave the frame (`in_frame = False`) instead of dropping them; the reflected
  border it creates is never scored.
- Every call records all parameters, random ones included, and seeds come from SHA-256 of the
  image id, family and level, so any image can be re-rendered exactly on another machine.
- Water presets are illustrative design values, not measurements. Before the stress test is
  reported, levels 1, 3 and 5 are calibrated against the real spread of colour ratios between
  sources.
- Pair types: B-null (original, perturbed) for every family and level, and B-null-2 (two different
  perturbations of one photo), 10 per photo.

## 2026-12-24 — NOAA labels downloaded and checked

- File: `NCRMP_BENTHIC_COVER_FIXED_PACIFIC_2012-2025.csv` (51,628,242 bytes, NCEI accession
  0317416 v1.1, dated 2026-08-25), downloaded 2026-12-24 with its 2026 data dictionary. The
  columns match the ingest code; dates are all YYYY-MM-DD; every row has PERM_SITE = -1.
- Content: 173,730 points, 17,373 photos with exactly 10 points each, 367 sites, 578 visits,
  years 2012 to 2025. 157 sites were visited in 2 or 3 different years; 211 site pairs and 3,945
  photo pairs (same site, replicate and photo number) come out of the ingest.
- X_POS / Y_POS run from about 75 to 5,346, so they are pixels, not fractions.
- About a quarter of the points (43,280 after cleaning) were annotated by ALLEVIATE, the CoralNet
  robot, not a person (over half in 2024 and 2025). They stay in `noaa_points.parquet` with
  `expert = False` but are left out of cover change: change labels come from expert points only.
  This leaves a median of 194 expert points in the smaller visit of a site pair (54 of 211 pairs
  under 100), so the change test must account for the reduced and uneven point counts.
- 10 points per photo is too few for a photo-level cover estimate; photo pairs serve for image
  comparisons, and cover change is judged per site visit.

## 2026-12-24 — Expert change labels for NOAA site pairs

- `reefwatch.change.pairs` labels each pair of consecutive visits to a NOAA site from expert
  points only, with the pre-registered rule (hard-coral cover: CHANGE if |delta| >= 10 pp and
  p < 0.05; NO_CHANGE if |delta| <= 3 pp; AMBIGUOUS otherwise). No model output is read, and a
  test shows the labels do not move when model columns are added or shuffled.
- The unit is the visit (about 30 photos of 10 points), not the photo: 10 points cannot give a
  photo-level label, and photos are re-taken from a stake, so they only roughly line up.
- The standard error treats photos as clusters (ratio estimator, linearised variance), because
  points in one photo are correlated. On the real pairs the median SE of delta is 5.0 pp, against
  3.8 pp if every point were independent: the plain two-proportion test would call too many
  changes real.
- New guard: a visit needs at least 100 expert points and 10 photos, otherwise the pair is
  AMBIGUOUS. The guide's rule assumes about 200 points per quadrat; many 2022-2025 visits keep far
  fewer after robot points are removed. Set from the point counts alone, before any model output.
- Result: 211 site pairs -> 50 CHANGE, 46 NO_CHANGE, 115 AMBIGUOUS (57 with 3 to 10 pp, 54 with
  too few expert points, 4 large but not significant). Labelled pairs cover 80 sites. 5 of the
  46 NO_CHANGE pairs have under 1% coral at both visits. This is below the guide's "50+ NO_CHANGE
  and 30+ CHANGE" check for calibration plus testing, so calibration pairs must come from
  elsewhere or be pooled; to be decided before the decision policy is fitted.

## 2026-12-24 — NOAA photos: read only what the pairs need

- NOAA ships the permanent-site photos per region and year as one NCEI accession, recent years
  as single zips of 3 to 24 GB (InPort 71813). The labelled site pairs need about 5,300 photos
  from 18 region-year sets, far more than fits on Drive if the archives were copied.
- `reefwatch.data.noaa_photos` reads each zip's table of contents and then only the needed
  members, through HTTP range requests, and keeps a 1024 px copy plus the point patches (same
  512 -> 256 px crop as training) per photo. Every photo gets a log line, failures included.
- Patches are cut at every point, robot-labelled ones too (`expert` is carried along): the model
  scores every point, while change labels use expert points only.
- No image accession is listed for American Samoa 2012, PRIA 2012 or PRIA 2023, so those photos
  log `no_accession` until one is found.
- (2026-12-24) NCEI's accession download links answered 503, while the plain archive folders
  (`data/oceans/archive/arcXXXX/<accession>/`) worked. The fetcher now finds each accession's
  arc folder by scanning the arc pages once and caches the result.

## 2026-12-25 — Evaluation rules, fixed before any test or NOAA-pair result

Written down before the test split was scored and before any model output on NOAA pairs was
seen. Settings live in `configs/results.yaml`.

- NOAA photo fetch (list run): all 13 accessions found; 4,837 of the 5,295 photos the labelled
  pairs need are in the archives (Hawaii 2016 has 370 of 490, Marianas 2017 395 of 399; American
  Samoa 2012 and PRIA 2012 and 2023 have no accession).
- **Classifier test score** (`reefwatch.evaluation.test_eval`): official protocol, the frozen
  test images (hash checked against `data/splits/TEST_HASH.txt`), scored once. The claim is about
  ConvNeXt-T; the DINOv2 probe is the comparison. Headline metrics: macro recall over coral genera
  (within corals and strict) and over functional groups, with the logit adjustment chosen on val;
  raw values reported next to them; NLL and ECE before and after calibration. 95% intervals from
  2,000 bootstrap resamples of test images (seed 0); the model difference is paired.
- **Overlap check** (`reefwatch.evaluation.overlap`): ReefNet contains NOAA's CREP-REA CoralNet
  collections. Every NOAA photo is compared with every fetched ReefNet image by file stem and by
  pHash (at most 8 bits, the duplicate threshold checked by eye). Photos matching a train, val or
  cal image are left out of all NOAA results; matches with test images are only reported.
- **NOAA cover** (`reefwatch.change.cover`): scored on exactly the expert points the labels come
  from (robot points skipped). Main estimate: mean calibrated hard-coral probability per visit;
  counted cover reported next to it. Agreement with expert cover: MAE, bias, RMSE, Pearson r,
  Lin's concordance, 95% intervals from 2,000 bootstrap resamples of sites.
- A pair gets a decision only if both visits keep at least 10 scored photos and 100 scored expert
  points (the label rule's guard); the rest are reported as not scored.
- Per-point uncertainty, stored with the NOAA predictions for the pair model: `entropy` of the
  calibrated functional-group probabilities (nats), and `ood_knn`, the mean cosine distance from
  the patch's embedding (the features the classifier's last layer reads) to its 10 nearest
  neighbours among a fixed sample of about 30,000 training patches (whole training images,
  seed 0).
- **No-learning baselines** (`reefwatch.decision.baselines`), all deciding every pair:
  plain subtraction of counted cover (CHANGE if |delta| >= 10 pp), the same on averaged cover,
  and the expert label rule on the model's points (|delta| >= 10 pp and p < 0.05 with the
  cluster-robust SE). Scored on CHANGE pairs as caught (right direction), wrong direction, missed
  or sent to review; on NO_CHANGE pairs as false alarm, correct or sent to review. Wilson 95%
  intervals; exact McNemar test for false alarms of counted subtraction against the label rule.
- **Final classifier**: the tier S ConvNeXt-T (`results/convnext_s_official_seed0`) with its
  calibration, as trained; tier M is not fetched for this version. The test split is scored once
  with it. A later, improved model may be scored on the same test split only if every choice for
  it is made on train / val / cal, and both versions' results are then reported side by side.
- **Too few stable pairs for separate calibration and test sets** (46 NO_CHANGE): the ReefWatch
  pair model and its conformal thresholds will be fitted with nested leave-one-site-out
  cross-fitting, so each site is scored by a model and thresholds fitted on the other sites only.
  No label rule is loosened to make more pairs.

## 2026-12-26 — Version 2: the planned larger classifier, fixed before it is trained or scored

Version 1 (tier S, one seed) was scored early on purpose (2026-12-25). Its results stay as
recorded and are always reported next to version 2. Version 2 resumes the original plan:

- **Data**: tier M (29,673 images from ReefNet's training pool, cap 4,000 points per class) is
  added to tier S. The manifest, duplicate check (pHash at most 8 bits, across all tiers) and
  splits are rebuilt. The official test set must not change: `reefwatch.data.splits` now freezes
  each protocol's test set on its own and refuses any change to the official one. The group test
  set, never scored, takes in tier M's images from its held-out sources and is re-frozen once
  (`--refreeze group`); the new hash is recorded here when it exists.
- **Classifier**: ConvNeXt-T with the version 1 recipe (`configs/train_convnext.yaml`) except up
  to 15 epochs with early stopping on validation macro recall (patience 4), seeds 0, 1 and 2. The
  ensemble averages the seeds' logits and is calibrated as one model on the calibration split
  (prior correction, then temperature); the logit-adjustment strength is chosen on validation.
  Out-of-distribution distances use seed 0's embeddings. If fewer than three seeds can be
  trained, the ensemble is the seeds that finished, decided and recorded before any scoring.
- **Comparison**: the DINOv2 linear probe refitted on the version 2 training split, C chosen on
  validation, calibrated on the calibration split.
- **No version 2 choice uses the test split or any NOAA data.** Epochs, logit adjustment, C and
  temperature come from train / val / cal only.
- **Scoring, once**: with `version: v2` every output goes to its own `*_v2` folder and overlap file
  (`reefwatch.evaluation.versions`), so version 1 is never overwritten. Test split: same metrics
  and bootstrap. NOAA: overlap check against version 2's train / val / cal images, cover agreement,
  baselines, and the pair evaluation with every setting in `docs/TEST_PLAN.md` unchanged. H1-H4
  are tested again and reported next to version 1.
- Version 2's NOAA-pair results do not lead to a version 3 of the pair rule: a changed rule would
  need pairs it has never seen.

## 2026-12-26 — Stress test on the NOAA photos: how it is rendered

The design is in `docs/TEST_PLAN.md` (*Synthetic stress test*), written before any run. Choices
made while building it, none of them informed by a stress-test result:

- **Photos are read again from NOAA's archive.** Only the 1024 px copies and the patches were
  kept. Degrading those two separately would not give one consistent image (blur, noise and JPEG
  act differently at the two scales), so each photo of a degraded visit is read once more at full
  resolution (the file named in the photo log) and must reproduce its stored patches first.
- **Degraded at half resolution.** The patches are 512 px crops stored at 256 px, so half
  resolution is exactly the scale the classifier sees; degrading the full 20-megapixel photo would
  cost four times as much for the same patches. Blur sizes keep their definition at 1024 px and
  scale with the image; noise and JPEG act at half resolution.
- **Speed, same results.** Water, light spectrum and exposure change each colour channel by a
  fixed tone curve, now computed once on the 256 possible values and looked up (identical output,
  tested). Strobe falloff encodes linear light through a 65,536-step table (at most 1 grey level
  from the formula). Quality features are computed without UCIQE and UIQM, which the pair model
  does not use; the other values are identical (tested) and now three times faster.
  Registration reuses the keypoints of each earlier-visit photo (identical result, tested).
- **Sensor noise model.** The shot-noise part now uses the heteroscedastic Gaussian approximation
  of the Poisson distribution (Foi et al., IEEE Transactions on Image Processing, 2008), one
  normal draw of variance `x * sigma^2 / 128 + sigma^2`, which has the same mean and variance as
  before and is about ten times faster. No result had been computed with the Poisson version.
- **The pair model scores degraded rows without seeing them.** `nested_loso(..., extra=...)`
  scores extra rows with their own site's fold; the clean fits are unchanged (tested bit for bit).
- **Storage and time.** The rendered patches take about 10 GB on Drive and can be deleted after
  scoring. Rendering is the long step (hours of Colab CPU, resumable per visit); a one-visit
  trial times it before the full run.

## 2026-12-26 — Version 2: how it is built

Choices made while writing the version 2 code, before tier M was fetched, trained on or scored:

- **Its own data folders.** Version 2's manifests and split lists go to `data/manifests_v2` and
  `data/splits_v2` (`--version v2`), not over version 1's. Version 1's files stay exactly as they
  were scored, and the stress test, which uses version 1's classifier, keeps reading them.
- **Version 1's test images are always kept.** The duplicate check links look-alike images in
  chains, so a new training image within 8 bits of two different test images would join them into
  one group and remove one of them, changing the scored test set. With `--version v2` the check
  keeps every image of version 1's official test list (`data/splits/official_test.txt`) and still
  removes every training look-alike of one. The splits step then compares both test sets with
  version 1's hashes: the official one must match, and only the never-scored group set may be
  re-frozen (`--refreeze group`). `test_eval` checks the same official hash before scoring.
- **The seed ensemble is a run folder of its own** (`reefwatch.models.ensemble`): the members'
  validation and calibration logits are averaged and calibrated with the same code as a single
  run, and scoring averages the members' logits patch by patch (checked by a test to reproduce
  the stored validation logits). The members must share the class list, training class counts,
  sampler, split type, manifests, input size and architecture, and have different seeds.
- **Settings file**: `configs/results_v2.yaml` is `configs/results.yaml` with only the version and
  the two runs changed; a test checks that nothing else differs.
- **Patches on the Colab disk**: the first export of version 2's patches is also saved on Drive
  as one `.tar` file, since Colab clears its disk every session and reading one file per patch
  from Drive is the slow part.

## 2026-12-28 — Version 2 data built

Recorded from the Colab runs (notebook 11, sections 1 and 2), before any version 2 training:

- **Tier M fetch**: 29,458 of 29,673 images fetched (99.3%); 183 not found on CoralNet, 23 in
  sources that are now private, 9 with a size mismatch. They are left out, as in tier S.
- **Manifest** (`data/manifests_v2`): 32,440 images across tiers S, M and test (tier M contains
  5,845 of tier S's images). Usable: 29,053 training-pool images and the 2,470 test images. The
  duplicate check (pHash within 8 bits) found 502 look-alike pairs, 22 of them between a training
  and a test image, whose training copies were removed. Its distance table still has a gap between
  8 and 10 bits, as in version 1. All 2,470 of version 1's official test images are kept.
- **Official split** (`data/splits_v2`): train 23,243 images (460,871 points), val 2,905
  (57,026), cal 2,905 (58,450), test 2,470 (62,320). The test hash is identical to version 1's:
  `08797d8f04053a8ac68570604bc85e4ef9802e9f5577ef111d2f191560fc3d69`.
- **Group split**: re-frozen once (`--refreeze group`), never scored. New test hash
  `07293c97370cdb5f40c682c387935794fc5763f6ecb9604ffeaf028f109dc62a`. With whole sources (merged
  through duplicates) kept together, its val and cal are lopsided (505 and 16 images). Version 2,
  like version 1, uses only the official split, so this changes nothing here; a cross-source
  result would need a better-balanced group split first.

## 2026-12-29 — Faster training augmentation, same output

The version 2 training trial on Colab ran at the speed version 1 reached (about 117 patches a
second), which would make each seed take about 17 hours. Colab's two CPU cores, not the GPU, set
that speed: the augmentation took about 5.5 ms per patch, half of it in torchvision's PIL hue
shift and its blur. `FastTrainTransform` (`reefwatch.data.transforms`) now does the same work in
about 2.5 ms:

- the hue shift reads PIL's own RGB/HSV conversions from two tables built once over every 24-bit
  colour, instead of converting each patch;
- the blur runs on the uint8 tensor, as torchvision does internally after a PIL-to-tensor step;
- scaling and normalisation move to the GPU, with the same torchvision functions.

It makes the same random draws in the same order, so with the same seeds it produces the same
images as `train_transform`, value for value (tested over 40 seeds, both blur branches). The
augmentation is therefore unchanged; only its speed differs. `data.fast_augment: true` turns it
on (default from version 2; version 1 was trained with the original implementation).

## 2027-01-01 — Version 2 training moves to an AWS GPU machine

Colab's free GPU time has an unpublished usage limit. Seed 0 of version 2 reached it after 3 of
15 epochs (best validation genus macro recall, the selection metric, .7274 at epoch 2), and the
remaining work (12 epochs of seed 0, seeds 1 and 2, the probe) needs about 35 more GPU hours. It moves to an
AWS g4dn.xlarge: the same GPU (NVIDIA T4), 4 CPU cores instead of 2, 16 GB of memory.
`scripts/aws_train_v2.sh` runs notebook 11's sections 4 to 6 there, with the same commands;
`notebooks/12_aws_training.ipynb` copies the data to an S3 bucket and the results back to Drive.

What stays the same: code, configs, data (`manifests_v2`, the same patch archive, the frozen
splits), epochs, early stopping, the validation metric that picks the best epoch, and the run
folder names in `configs/results_v2.yaml`.

What differs, and why it does not change what is measured:

- **Data loader processes: 4 instead of 2** (`workers=4`), because the machine has 4 cores and
  Colab's speed was set by its 2. Which patches are drawn, and in what order, is seeded by
  (seed, epoch) and does not depend on it. Only the random draws of the augmentation (crop
  offset, flips, colour jitter, blur) differ, and those already differ after any resume, because the
  checkpoint does not store each loader process's random state.
- **Seed 0 resumes after epoch 3** from the checkpoint saved on Colab (weights, optimiser,
  learning-rate schedule, early-stopping state), as it would have after a Colab disconnect.
- **PyTorch and timm versions** may differ from Colab's; the script prints both and
  `summary.json` of each run records the full config.

No test patch goes to the machine: the patch archive holds the train, val and cal patches only,
as on Colab. The manifest tables list every split, as on Colab; training, the probe and
calibration read only train, val and cal. Nothing of the NOAA surveys or the change pairs goes there. Scoring
(notebook 11, section 7) still runs once, on Colab, after all three seeds, the ensemble and the
probe are on Drive.

New AWS accounts can be refused GPU quota. In that case `notebooks/13_kaggle_training.ipynb`
runs the same script, with the same bucket, on a free Kaggle notebook: also a T4 with 4 CPU
cores, runs of up to 12 hours that resume from the last finished epoch. Everything above applies
unchanged.
