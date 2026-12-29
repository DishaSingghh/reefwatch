"""Fine-tune a patch classifier (default ConvNeXt-T) on the exported patches.

What happens:

1. The training table comes from points.parquet + splits.parquet (one protocol). Only train and
   val are used here; cal is kept for calibration later, test is never touched.
2. Rare classes are seen more often through a square-root sampler: class k is drawn with
   probability proportional to sqrt(n_k) instead of n_k. Cross-entropy with label smoothing.
3. AdamW (backbone and head get different learning rates), one epoch of linear warm-up, then
   cosine decay; fp16 autocast on GPU; gradient clipping.
4. After every epoch: validation macro recall (= balanced accuracy) over the coral classes (L2)
   and over the functional groups (L1, without "other"). The best epoch is kept; training stops
   early when it has not improved for ``patience`` epochs.
5. ``last.pt`` is written atomically after every epoch, so a run that is cut off (Colab
   disconnect) resumes from the last finished epoch when started again with the same folder.
6. At the end the best model's logits for val and cal are saved (``logits_val.npz``,
   ``logits_cal.npz``) for calibration and logit adjustment later.

Run:  python -m reefwatch.models.train --config configs/train_convnext.yaml \
          --set data.root=/content/drive/MyDrive/reefwatch data.patches=/content/patches \
          out_dir=/content/drive/MyDrive/reefwatch/results/convnext_s_official_seed0
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from omegaconf import OmegaConf
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from reefwatch.data.datasets import PatchDataset, class_names, class_to_l1, training_table
from reefwatch.data.taxonomy import load_taxonomy
from reefwatch.data.transforms import (
    FastTrainTransform,
    ToModelInput,
    eval_transform,
    train_transform,
)

log = logging.getLogger(__name__)


def sqrt_sampler_weights(labels: np.ndarray) -> np.ndarray:
    """Per-sample weights so that class k is drawn with probability proportional to sqrt(n_k).

    Each sample of class k gets weight n_k^(-1/2); summed over the class that is sqrt(n_k).
    """
    counts = np.bincount(labels)
    return 1.0 / np.sqrt(counts[labels])


def lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate factor: linear warm-up from ~0 to 1, then cosine down to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def macro_recalls(
    y: np.ndarray, pred: np.ndarray, names: list[str], logits: np.ndarray | None = None
) -> dict:
    """Macro recall over L2 classes and over L1 groups (without "other"), with class counts.

    - ``macro_recall_l2``: coral points, prediction = best of all classes (a coral point
      called "algae" counts as wrong). Stricter than ReefNet's task.
    - ``macro_recall_l2_within`` (needs ``logits``): coral points, prediction = best coral
      genus only. This is ReefNet's genus task: "which genus is this coral?".
    - ``macro_recall_l1``: functional groups, "other" left out.

    balanced_accuracy_score averages only over classes present in ``y``, so the number of
    classes is reported next to each value.
    """
    names_arr = np.array(names)
    l1 = np.array(class_to_l1(names))
    out = {"accuracy": float((y == pred).mean()) if len(y) else float("nan")}
    is_l2 = np.char.startswith(names_arr[y].astype(str), "L2:")
    with warnings.catch_warnings():
        # "y_pred contains classes not in y_true" is expected with many rare classes.
        warnings.simplefilter("ignore", UserWarning)
        if is_l2.any():
            out["macro_recall_l2"] = float(balanced_accuracy_score(y[is_l2], pred[is_l2]))
            if logits is not None:
                genus_cols = np.flatnonzero(np.char.startswith(names_arr.astype(str), "L2:"))
                within = genus_cols[logits[is_l2][:, genus_cols].argmax(1)]
                out["macro_recall_l2_within"] = float(balanced_accuracy_score(y[is_l2], within))
            out["n_classes_l2"] = int(len(np.unique(y[is_l2])))
        keep = l1[y] != "other"
        if keep.any():
            out["macro_recall_l1"] = float(balanced_accuracy_score(l1[y][keep], l1[pred][keep]))
            out["n_classes_l1"] = int(len(np.unique(l1[y][keep])))
    return out


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_model(cfg, n_classes: int) -> torch.nn.Module:
    return timm.create_model(
        cfg.model.name,
        pretrained=cfg.model.pretrained,
        num_classes=n_classes,
        drop_path_rate=cfg.model.drop_path,
    )


def param_groups(model: torch.nn.Module, cfg) -> list[dict]:
    """Backbone and head with their own learning rates (a fresh head learns faster)."""
    head = {id(p) for p in model.get_classifier().parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head]
    return [
        {"params": backbone, "lr": cfg.optim.lr_backbone},
        {"params": list(model.get_classifier().parameters()), "lr": cfg.optim.lr_head},
    ]


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """Logits (float32) and labels for every batch of ``loader``."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def train(cfg) -> dict:
    """Train, evaluate on val each epoch, resume if possible. Returns the best val metrics."""
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device != "cpu" else "cpu")
    amp = bool(cfg.amp) and device.type == "cuda"

    taxonomy = load_taxonomy(cfg.data.taxonomy)
    names = class_names(taxonomy)
    if cfg.data.table:  # a prepared table (tests); otherwise built from the manifests
        table = pd.read_parquet(cfg.data.table)
    else:
        man = Path(cfg.data.root) / cfg.data.manifests
        table = training_table(
            pd.read_parquet(man / "points.parquet"),
            pd.read_parquet(man / "splits.parquet"),
            cfg.data.protocol,
            names,
        )
    tr, va, ca = (table[table["split"] == s] for s in ("train", "val", "cal"))
    log.info("patches: train %d, val %d, cal %d (test not loaded)", len(tr), len(va), len(ca))

    model = build_model(cfg, len(names)).to(device)
    data_cfg = model.pretrained_cfg
    mean, std = (
        data_cfg.get("mean", (0.485, 0.456, 0.406)),
        data_cfg.get("std", (0.229, 0.224, 0.225)),
    )
    # Same augmentation either way; the fast one returns uint8 and is normalised on the GPU.
    if cfg.data.get("fast_augment", False):
        t_train = FastTrainTransform(cfg.data.img_size, cfg.data.max_shift)
    else:
        t_train = train_transform(cfg.data.img_size, cfg.data.max_shift, mean, std)
    to_input = ToModelInput(mean, std)
    t_eval = eval_transform(cfg.data.img_size, mean, std)
    root = cfg.data.patches

    def loader(df, transform, sampler=None):
        return DataLoader(
            PatchDataset(df, root, transform),
            batch_size=cfg.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=cfg.workers,
            pin_memory=device.type == "cuda",
            drop_last=sampler is not None,
        )

    weights = sqrt_sampler_weights(tr["label"].to_numpy())
    steps_per_epoch = len(tr) // cfg.batch_size
    if cfg.max_train_batches:
        steps_per_epoch = min(steps_per_epoch, cfg.max_train_batches)
    total = steps_per_epoch * cfg.epochs
    warmup = steps_per_epoch * cfg.optim.warmup_epochs

    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg.optim.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, warmup, total))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg.optim.label_smoothing)

    start_epoch, best, bad_epochs, history = 0, -1.0, 0, []
    last = out_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad_epochs, history = (
            ck["epoch"],
            ck["best"],
            ck["bad_epochs"],
            ck["history"],
        )
        log.info("resumed after epoch %d (best val %.4f)", start_epoch, best)

    val_loader = loader(va, t_eval)
    for epoch in range(start_epoch, cfg.epochs):
        if bad_epochs >= cfg.patience:
            log.info("early stop: no improvement for %d epochs", bad_epochs)
            break
        # Seeded by (seed, epoch): the same batches in the same order after a resume.
        gen = torch.Generator().manual_seed(cfg.seed * 1000 + epoch)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights), steps_per_epoch * cfg.batch_size, generator=gen
        )
        model.train()
        t0, seen, loss_sum = time.monotonic(), 0, 0.0
        for step, (x, y) in enumerate(loader(tr, t_train, sampler)):
            if step >= steps_per_epoch:
                break
            x, y = to_input(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen += len(y)
            loss_sum += float(loss.detach()) * len(y)
            if (step + 1) % cfg.log_every == 0:
                log.info("epoch %d step %d/%d loss %.4f %.0f img/s scale %.0f", epoch + 1,
                         step + 1, steps_per_epoch, loss_sum / seen,
                         seen / (time.monotonic() - t0), scaler.get_scale())  # fmt: skip
        logits, labels = predict(model, val_loader, device, amp)
        metrics = macro_recalls(labels, logits.argmax(1), names, logits)
        metrics |= {"epoch": epoch + 1, "train_loss": loss_sum / max(1, seen),
                    "img_per_s": seen / (time.monotonic() - t0)}  # fmt: skip
        score = metrics.get(cfg.select_metric, float("nan"))
        if score > best or not (out_dir / "best.pt").exists():
            best, bad_epochs = score, 0
            save_atomic(model.state_dict(), out_dir / "best.pt")
        else:
            bad_epochs += 1
        history.append(metrics)
        log.info("epoch %d: %s", epoch + 1, {k: round(v, 4) for k, v in metrics.items()})
        save_atomic(
            {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best,
             "bad_epochs": bad_epochs, "history": history},
            last,
        )  # fmt: skip
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # Logits of the best model on val and cal, for temperature scaling / logit adjustment.
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    for name, df in (("val", va), ("cal", ca)):
        if len(df):
            logits, labels = predict(model, loader(df, t_eval), device, amp)
            np.savez_compressed(out_dir / f"logits_{name}.npz", logits=logits, labels=labels,
                                patch_id=df["patch_id"].to_numpy().astype(str))  # fmt: skip
    summary = {
        "best_" + cfg.select_metric: best,
        "classes": names,
        "train_class_counts": np.bincount(tr["label"], minlength=len(names)).tolist(),
        "sampler": "sqrt",
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/train_convnext.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="overrides, e.g. epochs=1 seed=2")
    args = parser.parse_args(argv)
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.set))
    train(cfg)


if __name__ == "__main__":
    main()
