"""Combine several training runs of one recipe (different seeds) into one classifier.

Version 2 trains ConvNeXt-T with seeds 0, 1 and 2 (docs/DECISIONS.md, 2026-12-26). The ensemble
is a run folder of its own, so every later step (calibration, test scoring, NOAA scoring) treats
it as one model:

- ``summary.json`` names the member runs, seed 0 first, and copies what calibration needs from
  them (class list, training class counts, sampler);
- ``logits_val.npz`` and ``logits_cal.npz`` hold the mean of the members' logits;
- ``calibration.json`` is then fitted on those means exactly as for a single run
  (``reefwatch.models.calibrate``): prior correction and temperature on cal, logit adjustment on
  val.

Why the mean of logits: the members share data, recipe and class list, so their logits live on
the same scale. Averaging logits multiplies the members' probabilities (a geometric mean), which
rewards classes every member finds likely. Whatever over- or under-confidence that leaves is fixed
afterwards by the temperature, which is fitted on the combined logits, not on any member's.

Out-of-distribution distances use the first member's embeddings (seed 0), so the reference bank
and the scored patches are in one model's feature space.

Run:  python -m reefwatch.models.ensemble --out results/convnext_m_official_ensemble \\
          --members results/convnext_m_official_seed0 results/convnext_m_official_seed1 ...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np

from reefwatch.models.calibrate import calibrate_run

log = logging.getLogger(__name__)

KIND = "ensemble"
# Settings that must be equal in every member: otherwise the logits do not mean the same thing.
SAME = [
    ("data", "protocol"),
    ("data", "manifests"),
    ("data", "img_size"),
    ("model", "name"),
]


def read_summary(run: Path) -> dict:
    return json.loads((Path(run) / "summary.json").read_text())


def is_ensemble(run: str | Path) -> bool:
    f = Path(run) / "summary.json"
    return f.exists() and read_summary(Path(run)).get("kind") == KIND


def member_runs(run: str | Path) -> list[Path]:
    """The member run folders of an ensemble, seed 0 first. Stored relative to the ensemble
    folder's parent, so the results folder can be moved as a whole; a relative path that exists
    inside the ensemble folder itself is used from there (how ``reefwatch.demo.bundle`` packs an
    ensemble into one folder)."""
    run = Path(run)
    out = []
    for m in read_summary(run)["members"]:
        p = Path(m)
        if not p.is_absolute():
            p = run / m if (run / m).is_dir() else run.parent / m
        out.append(p)
    return out


def _get(cfg: dict, keys: tuple[str, ...]):
    for k in keys:
        cfg = (cfg or {}).get(k)
    return cfg


def check_members(summaries: dict[str, dict]) -> list[str]:
    """Reasons the runs cannot be averaged (empty list = fine)."""
    problems = []
    names = list(summaries)
    first = summaries[names[0]]
    for name in names[1:]:
        s = summaries[name]
        for key in ("classes", "train_class_counts", "sampler"):
            if s.get(key) != first.get(key):
                problems.append(f"{name}: {key} differs from {names[0]}")
        for keys in SAME:
            if _get(s.get("config"), keys) != _get(first.get("config"), keys):
                problems.append(f"{name}: {'.'.join(keys)} differs from {names[0]}")
    seeds = [_get(s.get("config"), ("seed",)) for s in summaries.values()]
    if len(set(map(str, seeds))) < len(seeds):
        problems.append(f"two members have the same seed: {seeds}")
    return problems


def average_logits(files: list[Path]) -> dict[str, np.ndarray]:
    """Mean logits over the members' saved logits of one split. The members must list the same
    patches in the same order with the same labels."""
    first = np.load(files[0])
    total = first["logits"].astype(np.float64)
    for f in files[1:]:
        d = np.load(f)
        if not np.array_equal(d["patch_id"], first["patch_id"]):
            raise ValueError(f"{f}: patches differ from {files[0]}")
        if not np.array_equal(d["labels"], first["labels"]):
            raise ValueError(f"{f}: labels differ from {files[0]}")
        total += d["logits"]
    return {
        "logits": (total / len(files)).astype(np.float32),
        "labels": first["labels"],
        "patch_id": first["patch_id"],
    }


def make_ensemble(members: list[str | Path], out: str | Path) -> dict:
    """Write the ensemble run folder ``out`` and calibrate it. Returns its calibration."""
    members = [Path(m) for m in members]
    out = Path(out)
    if len(members) < 2:
        raise ValueError("an ensemble needs at least two runs")
    if out.resolve() in {m.resolve() for m in members}:
        raise ValueError("the ensemble folder must be a new folder, not one of the members")
    summaries = {m.name: read_summary(m) for m in members}
    problems = check_members(summaries)
    if problems:
        raise ValueError("cannot combine these runs: " + "; ".join(problems))
    out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "cal"):
        avg = average_logits([m / f"logits_{split}.npz" for m in members])
        np.savez_compressed(out / f"logits_{split}.npz", **avg)
    first = summaries[members[0].name]
    summary = {
        "kind": KIND,
        "members": [os.path.relpath(m.resolve(), out.resolve().parent) for m in members],
        "seeds": [_get(s["config"], ("seed",)) for s in summaries.values()],
        "ood_member": members[0].name,
        "member_best": {
            name: {k: v for k, v in s.items() if k.startswith("best_")}
            for name, s in summaries.items()
        },  # fmt: skip
        "classes": first["classes"],
        "train_class_counts": first["train_class_counts"],
        "sampler": first.get("sampler", "sqrt"),
        "config": first["config"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return calibrate_run(out)


def main(argv: list[str] | None = None) -> None:
    from reefwatch.models.train import macro_recalls

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--members", nargs="+", required=True, help="run folders, seed 0 first")
    parser.add_argument("--out", required=True, help="new folder for the ensemble")
    args = parser.parse_args(argv)
    cal = make_ensemble(args.members, args.out)
    out = Path(args.out)
    names = read_summary(out)["classes"]
    log.info("ensemble of %d runs in %s", len(args.members), out)
    log.info("temperature %.3f, tau %.2f", cal["temperature"], cal["logit_adjustment"]["tau"])

    # Validation macro recall of each member and of the ensemble before logit adjustment, so the
    # gain from averaging shows on its own; then the ensemble with the adjustment chosen on val.
    def line(name: str, r: dict) -> None:
        log.info("val %-34s genus within corals %.4f | genera %.4f | groups %.4f", name,
                 r.get("macro_recall_l2_within", np.nan), r.get("macro_recall_l2", np.nan),
                 r.get("macro_recall_l1", np.nan))  # fmt: skip

    for m in args.members:
        d = np.load(Path(m) / "logits_val.npz")
        line(Path(m).name, macro_recalls(d["labels"], d["logits"].argmax(1), names, d["logits"]))
    line(out.name, cal["logit_adjustment"]["val_metrics_raw"])
    line(out.name + " (adjusted)", cal["logit_adjustment"]["val_metrics_adjusted"])


if __name__ == "__main__":
    main()
