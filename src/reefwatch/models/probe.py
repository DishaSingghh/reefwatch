"""Fast baseline: frozen DINOv2 features + logistic regression ("linear probe").

Why a probe: it needs no fine-tuning, runs in minutes, and shows how much of the job a strong
general-purpose image model already does. The fine-tuned ConvNeXt-T must beat it to be worth
its training time.

1. ``embed``: every train / val / cal patch goes through a frozen DINOv2 ViT-B/14 (224 px
   centre crop). Feature = class token concatenated with the mean of the patch tokens
   (2 x 768 = 1,536 numbers). Saved as ``features_<split>.npz``.
2. ``fit``: standardise the features (mean/std from train), fit a multinomial logistic
   regression for each C in ``probe.c_grid``, keep the C with the best val macro recall over
   the coral genera. Writes ``logits_val.npz``, ``logits_cal.npz`` and ``summary.json`` in the
   same format as the fine-tune, so ``reefwatch.models.calibrate`` works on it too.

The test split is never embedded.

Run:  python -m reefwatch.models.probe --config configs/probe_dinov2.yaml --set data.root=...
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from reefwatch.data.datasets import class_names, training_table
from reefwatch.data.taxonomy import load_taxonomy
from reefwatch.models.train import macro_recalls

log = logging.getLogger(__name__)
SPLITS = ("train", "val", "cal")


def load_table(cfg, names: list[str]) -> pd.DataFrame:
    if cfg.data.table:
        return pd.read_parquet(cfg.data.table)
    man = Path(cfg.data.root) / cfg.data.manifests
    return training_table(
        pd.read_parquet(man / "points.parquet"),
        pd.read_parquet(man / "splits.parquet"),
        cfg.data.protocol,
        names,
    )


def pooled_features(model, x):
    """Class token + mean of patch tokens (register tokens, if any, are skipped)."""
    import torch

    tokens = model.forward_features(x)
    cls = tokens[:, 0]
    patches = tokens[:, model.num_prefix_tokens :].mean(1)
    return torch.cat([cls, patches], dim=1)


def embed(cfg, table: pd.DataFrame, out_dir: Path) -> None:
    """Write features_<split>.npz (features, labels, patch_id) for train, val and cal.
    A split whose file already exists is skipped (resume after a disconnect)."""
    import timm
    import torch
    from torch.utils.data import DataLoader

    from reefwatch.data.datasets import PatchDataset
    from reefwatch.data.transforms import eval_transform

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device != "cpu" else "cpu")
    amp = bool(cfg.amp) and device.type == "cuda"
    model = timm.create_model(
        cfg.model.name, pretrained=cfg.model.pretrained, num_classes=0, img_size=cfg.data.img_size
    )
    model.eval().to(device)
    pc = model.pretrained_cfg
    t = eval_transform(cfg.data.img_size, pc.get("mean"), pc.get("std"))
    for split in SPLITS:
        path = out_dir / f"features_{split}.npz"
        df = table[table["split"] == split]
        if path.exists() or df.empty:
            continue
        loader = DataLoader(PatchDataset(df, cfg.data.patches, t), batch_size=cfg.batch_size,
                            num_workers=cfg.workers, pin_memory=device.type == "cuda")  # fmt: skip
        feats = []
        with torch.no_grad():
            for k, (x, _) in enumerate(loader):
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    feats.append(pooled_features(model, x.to(device)).float().cpu().numpy())
                if (k + 1) % cfg.log_every == 0:
                    log.info("%s: %d/%d batches", split, k + 1, len(loader))
        tmp = out_dir / f"features_{split}.tmp.npz"
        np.savez(tmp, features=np.concatenate(feats), labels=df["label"].to_numpy(),
                 patch_id=df["patch_id"].to_numpy().astype(str))  # fmt: skip
        tmp.replace(path)
        log.info("embedded %s: %d patches", split, len(df))


def full_logits(clf: LogisticRegression, x: np.ndarray, n_classes: int) -> np.ndarray:
    """Log-probabilities as logits for every class, also ones absent from training (very low)."""
    logits = np.full((len(x), n_classes), -1e4, dtype=np.float32)
    logits[:, clf.classes_] = np.maximum(clf.predict_log_proba(x), -1e4)
    return logits


def fit(cfg, names: list[str], out_dir: Path) -> dict:
    """Pick C on val; save val/cal logits and summary.json like a fine-tune run."""
    d = {s: np.load(out_dir / f"features_{s}.npz") for s in SPLITS}
    scaler = StandardScaler().fit(d["train"]["features"])
    x = {s: scaler.transform(d[s]["features"]) for s in SPLITS}
    y = {s: d[s]["labels"] for s in SPLITS}
    results, best = [], None
    for c in cfg.probe.c_grid:
        clf = LogisticRegression(C=float(c), max_iter=cfg.probe.max_iter)
        clf.fit(x["train"], y["train"])
        logits = full_logits(clf, x["val"], len(names))
        m = macro_recalls(y["val"], logits.argmax(1), names, logits) | {"C": float(c)}
        results.append(m)
        log.info("C=%g: %s", c, {k: round(v, 4) for k, v in m.items()})
        if best is None or m.get(cfg.select_metric, -1) > best[0].get(cfg.select_metric, -1):
            best = (m, clf)
    m, clf = best
    for s in ("val", "cal"):
        logits = full_logits(clf, x[s], len(names))
        np.savez_compressed(out_dir / f"logits_{s}.npz", logits=logits, labels=y[s],
                            patch_id=d[s]["patch_id"])  # fmt: skip
    pd.DataFrame(results).to_csv(out_dir / "history.csv", index=False)
    summary = {
        "best_" + cfg.select_metric: m.get(cfg.select_metric),
        "best_C": m["C"],
        "classes": names,
        "train_class_counts": np.bincount(y["train"], minlength=len(names)).tolist(),
        # The probe trains on the real class shares, so there is no sampler prior to undo.
        "sampler": "none",
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/probe_dinov2.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="overrides, e.g. data.root=...")
    parser.add_argument("--step", choices=["embed", "fit", "all"], default="all")
    args = parser.parse_args(argv)
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.set))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = class_names(load_taxonomy(cfg.data.taxonomy))
    if args.step in ("embed", "all"):
        embed(cfg, load_table(cfg, names), out_dir)
    if args.step in ("fit", "all"):
        fit(cfg, names, out_dir)


if __name__ == "__main__":
    main()
