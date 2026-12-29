# Model card: ReefWatch patch classifier, version 1

## What it is

- **Network**: ConvNeXt-T (`convnext_tiny.fb_in22k_ft_in1k` in timm, pretrained on ImageNet-22k),
  fine-tuned on reef photo patches.
- **Input**: a 512 px square of a survey photo centred on one point, stored at 256 px; the
  classifier reads the central 224 px.
- **Output**: one of 54 classes for the point at the centre: 48 hard-coral genera and 6
  functional groups (hard coral without a genus, soft coral, crustose coralline algae, other algae,
  sand / rubble / rock, other). Probabilities are calibrated (correction for the training sampler,
  then temperature scaling on a held-out calibration split) and summed per functional group for
  cover.

## Training data and recipe

- ReefNet 1.0 expert point labels (CC BY-NC-SA 4.0), on photos from public CoralNet sources.
- Version 1 used a small subset: 4,637 training images (about 1.4% of ReefNet's images), ReefNet's
  official split. Validation and calibration images came from the same pool.
- 5 epochs; rare classes drawn more often (probability proportional to the square root of the
  class size); label smoothing 0.1; flips, 90 degree turns and mild colour and blur changes only
  (robustness to water and light is tested separately, so it was not trained in).
- Settings: [`configs/train_convnext.yaml`](../configs/train_convnext.yaml); choices and their
  reasons: [`docs/DECISIONS.md`](DECISIONS.md).

## Results (scored once, rules fixed beforehand)

| Test | Result |
|---|---|
| ReefNet test set (2,470 images, 62,320 points): macro recall over coral genera | 0.456 [0.443, 0.472]; DINOv2 linear probe 0.344 |
| Same, over functional groups | 0.652 [0.639, 0.664] |
| NOAA permanent sites, never used for training (161 visits, 80 sites): hard-coral cover | mean absolute error 3.7 points, r = 0.959, bias +1.8 points |
| Change calls on 81 NOAA site pairs with the significance rule on its cover | false alarms 5% [0, 12] of stable pairs, changes caught 80.5% [68, 93] |

Brackets are 95% intervals. Full tables: the README's Results section (the app's Evidence page).

## Intended use

Help when reviewing repeat photo surveys of a reef: an estimate of each bottom type's cover per
survey, and whether hard-coral cover changed visibly between two surveys of one site. A
non-commercial personal project.

## Not for

- Causes of change, reef health scores, bleaching or disease diagnosis, species identification.
- Commercial use: the training labels are CC BY-NC-SA 4.0, and so are the weights.
- Comparing two single photos: repeat survey photos are rarely of exactly the same spot (at NOAA
  permanent sites they aligned no better than photos of different spots), so the app compares
  surveys as a whole.

## Known limits

- **Small training set.** Validation (0.691) was far more optimistic than the test set (0.456),
  because validation images come from the same CoralNet sources as training images.
- **Calibration.** On the test set, calibration error rose from 1.0% to 4.8% after calibration
  (log-likelihood improved); the probe's fell from 6.6% to 1.5%.
- **Slight overestimate of hard coral** on NOAA photos (+1.8 points on average).
- **Tested on one kind of photo.** NOAA Pacific permanent-site photo-quadrats: standardised,
  downward, about 1 m² each. Other cameras, regions, depths or murky water may behave differently;
  the stress test on degraded photos has not been run yet.
- **Points.** The app scores a regular grid of points on each photo; the NOAA evaluation scored the
  experts' own points (about 10 per photo). Both sample the photo evenly, but they are not the
  same points.
- **No "not a reef" check in the app.** Any photo gets classes, even one of a boat deck.
- **Few test pairs.** The decision rule was tested on 81 pairs from 70 sites, so the intervals are
  wide.

## Versions

Version 2 (about 23,000 training images, three training seeds averaged) is being trained with the
same recipe and will be scored once on the same test sets; its results will be reported next to
these, which stay as they are.
