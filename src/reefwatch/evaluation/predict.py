"""Load a finished run (fine-tune or probe) and turn patches into calibrated probabilities.

Both kinds of run leave the same two files behind, written by training and by
``reefwatch.models.calibrate``:

- ``summary.json``: class list, training class counts, sampler, the config used;
- ``calibration.json``: temperature T (fitted on cal) and logit-adjustment tau (chosen on val).

A run is an ensemble of fine-tunes if its ``summary.json`` says ``"kind": "ensemble"``
(``reefwatch.models.ensemble``), a fine-tune if it holds ``best.pt`` and a DINOv2 probe if it
holds ``fit_C<best C>.npz``.

What a prediction is made of:

- ``Calibrator.probs``: prior-corrected, temperature-scaled class probabilities. Used for cover,
  where probabilities are averaged over points.
- ``Calibrator.adjusted``: logit-adjusted scores. Used for one decision per point (macro recall),
  exactly as chosen on val.
- ``Calibrator.group_probs``: class probabilities summed within each functional group (L1).
- ``logits_and_embeddings``: the logits plus the feature vector the classifier's last layer
  reads (fine-tune: pooled penultimate features; probe: standardised DINOv2 features), for the
  out-of-distribution distance (``knn_distance``).

Nothing here is fitted: every number comes from the run's files.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from reefwatch.data.datasets import class_to_l1
from reefwatch.models.calibrate import prior_correct, priors


@dataclass
class Calibrator:
    names: list[str]
    pi: np.ndarray
    pi_s: np.ndarray
    temperature: float
    tau: float

    @classmethod
    def from_run(cls, run: str | Path) -> Calibrator:
        run = Path(run)
        summary = json.loads((run / "summary.json").read_text())
        cal = json.loads((run / "calibration.json").read_text())
        pi, pi_s = priors(np.array(summary["train_class_counts"]))
        if summary.get("sampler") == "none":  # trained on the real class shares
            pi_s = pi
        return cls(summary["classes"], pi, pi_s, float(cal["temperature"]),
                   float(cal["logit_adjustment"]["tau"]))  # fmt: skip

    @property
    def groups(self) -> list[str]:
        """Functional groups in taxonomy order (the L1 classes close the class list)."""
        return [n.removeprefix("L1:") for n in self.names if n.startswith("L1:")]

    def probs(self, logits: np.ndarray) -> np.ndarray:
        return softmax(prior_correct(logits, self.pi, self.pi_s) / self.temperature, axis=1)

    def adjusted(self, logits: np.ndarray) -> np.ndarray:
        return logits - self.tau * np.log(self.pi)

    def group_probs(self, logits: np.ndarray) -> np.ndarray:
        """(n, n_groups) probabilities per functional group; rows sum to 1."""
        p = self.probs(logits)
        l1 = np.array(class_to_l1(self.names))
        return np.stack([p[:, l1 == g].sum(1) for g in self.groups], axis=1)


class ImageList:
    """Dataset over JPEG bytes or file paths (no labels)."""

    def __init__(self, items: list, transform):
        self.items = list(items)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from PIL import Image

        item = self.items[i]
        data = item if isinstance(item, bytes) else Path(item).read_bytes()
        return self.transform(Image.open(io.BytesIO(data)).convert("RGB"))


def _loader(items, transform, batch_size: int, workers: int, device):
    from torch.utils.data import DataLoader

    return DataLoader(ImageList(items, transform), batch_size=batch_size, shuffle=False,
                      num_workers=workers, pin_memory=device.type == "cuda")  # fmt: skip


def _device(name: str):
    import torch

    return torch.device("cuda" if torch.cuda.is_available() and name != "cpu" else "cpu")


class FinetunePredictor:
    """The fine-tuned classifier of a run folder (``best.pt``)."""

    kind = "finetune"

    def __init__(self, run: str | Path, device: str = "auto"):
        import timm
        import torch
        from omegaconf import OmegaConf

        from reefwatch.data.transforms import eval_transform

        run = Path(run)
        summary = json.loads((run / "summary.json").read_text())
        cfg = OmegaConf.create(summary["config"])
        self.device = _device(device)
        self.amp = bool(cfg.amp) and self.device.type == "cuda"
        model = timm.create_model(cfg.model.name, pretrained=False,
                                  num_classes=len(summary["classes"]))  # fmt: skip
        self.n_classes = len(summary["classes"])
        state = torch.load(run / "best.pt", map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        self.model = model.eval().to(self.device)
        pc = model.pretrained_cfg
        self.transform = eval_transform(cfg.data.img_size, pc.get("mean", (0.485, 0.456, 0.406)),
                                        pc.get("std", (0.229, 0.224, 0.225)))  # fmt: skip

    def logits(self, items: list, batch_size: int = 256, workers: int = 2) -> np.ndarray:
        return self.logits_and_embeddings(items, batch_size, workers)[0]

    def logits_and_embeddings(self, items: list, batch_size: int = 256,
                              workers: int = 2) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Logits and the pooled penultimate features (what the classification layer reads)."""
        import torch

        logits, embs = [], []
        with torch.no_grad():
            for x in _loader(items, self.transform, batch_size, workers, self.device):
                z, pre = self.batch(x)
                logits.append(z)
                embs.append(pre)
        if not logits:
            return np.zeros((0, self.n_classes), np.float32), np.zeros((0, 0), np.float32)
        return np.concatenate(logits), np.concatenate(embs)

    def batch(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(logits, pooled penultimate features) of one batch of transformed images."""
        import torch

        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            feats = self.model.forward_features(x.to(self.device))
            pre = self.model.forward_head(feats, pre_logits=True)
            z = self.model.get_classifier()(pre)
        return z.float().cpu().numpy(), pre.float().cpu().numpy()


class EnsemblePredictor:
    """Several fine-tuned runs of one recipe (``reefwatch.models.ensemble``): the mean of their
    logits, and the first member's (seed 0) features for the out-of-distribution distance.

    Each batch is read and transformed once and passed through every member."""

    kind = "ensemble"

    def __init__(self, run: str | Path, device: str = "auto"):
        from reefwatch.models.ensemble import member_runs

        self.members = [FinetunePredictor(m, device) for m in member_runs(run)]
        first = self.members[0]
        self.device, self.transform, self.n_classes = first.device, first.transform, first.n_classes

    def logits(self, items: list, batch_size: int = 256, workers: int = 2) -> np.ndarray:
        return self.logits_and_embeddings(items, batch_size, workers)[0]

    def logits_and_embeddings(self, items: list, batch_size: int = 256,
                              workers: int = 2) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        import torch

        logits, embs = [], []
        with torch.no_grad():
            for x in _loader(items, self.transform, batch_size, workers, self.device):
                outs = [m.batch(x) for m in self.members]
                total = np.zeros_like(outs[0][0], dtype=np.float64)
                for z, _ in outs:
                    total += z
                logits.append((total / len(outs)).astype(np.float32))
                embs.append(outs[0][1])
        if not logits:
            return np.zeros((0, self.n_classes), np.float32), np.zeros((0, 0), np.float32)
        return np.concatenate(logits), np.concatenate(embs)


class ProbePredictor:
    """Frozen DINOv2 features + the probe of a run folder (best C)."""

    kind = "probe"

    def __init__(self, run: str | Path, device: str = "auto"):
        import timm
        from omegaconf import OmegaConf
        from sklearn.preprocessing import StandardScaler

        from reefwatch.data.transforms import eval_transform

        run = Path(run)
        summary = json.loads((run / "summary.json").read_text())
        cfg = OmegaConf.create(summary["config"])
        self.device = _device(device)
        self.amp = bool(cfg.amp) and self.device.type == "cuda"
        model = timm.create_model(cfg.model.name, pretrained=cfg.model.pretrained, num_classes=0,
                                  img_size=cfg.data.img_size)  # fmt: skip
        self.model = model.eval().to(self.device)
        pc = model.pretrained_cfg
        self.transform = eval_transform(cfg.data.img_size, pc.get("mean"), pc.get("std"))
        # The probe was fitted on standardised features, mean/std from train (as in probe.fit).
        with np.load(run / "features_train.npz") as f:
            self.scaler = StandardScaler().fit(f["features"])
        with np.load(run / f"fit_C{float(summary['best_C']):g}.npz") as f:
            self.w, self.b = f["w"].astype(np.float64), f["b"].astype(np.float64)

    def features(self, items: list, batch_size: int = 256, workers: int = 2) -> np.ndarray:
        import torch

        from reefwatch.models.probe import pooled_features

        out = []
        with torch.no_grad():
            for x in _loader(items, self.transform, batch_size, workers, self.device):
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    out.append(pooled_features(self.model, x.to(self.device)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.w.shape[0]), dtype=np.float32)

    def logits_from_features(self, feats: np.ndarray) -> np.ndarray:
        return (self.scaler.transform(feats) @ self.w + self.b).astype(np.float32)

    def logits(self, items: list, batch_size: int = 256, workers: int = 2) -> np.ndarray:
        return self.logits_from_features(self.features(items, batch_size, workers))

    def logits_and_embeddings(self, items: list, batch_size: int = 256,
                              workers: int = 2) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        f = self.features(items, batch_size, workers)
        return self.logits_from_features(f), self.scaler.transform(f).astype(np.float32)


def load_predictor(run: str | Path, device: str = "auto"):
    from reefwatch.models.ensemble import is_ensemble

    run = Path(run)
    if is_ensemble(run):
        return EnsemblePredictor(run, device)
    if (run / "best.pt").exists():
        return FinetunePredictor(run, device)
    if (run / "features_train.npz").exists():
        return ProbePredictor(run, device)
    raise FileNotFoundError(
        f"{run}: no ensemble summary, best.pt (fine-tune) or features_train.npz (probe)"
    )


def normalise(emb: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length (cosine geometry), as float32."""
    emb = np.asarray(emb, dtype=np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def knn_distance(query: np.ndarray, bank: np.ndarray, k: int = 10, device: str = "auto",
                 chunk: int = 4096) -> np.ndarray:  # fmt: skip
    """Mean cosine distance from each query row to its ``k`` nearest rows of ``bank``.

    Both inputs are normalised here. 0 = identical direction; larger = less like anything the
    classifier was trained on.
    """
    import torch

    dev = _device(device)
    b = torch.as_tensor(normalise(bank), device=dev)
    q_all = normalise(query)
    k = min(k, len(bank))
    out = np.empty(len(q_all), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(q_all), chunk):
            q = torch.as_tensor(q_all[s : s + chunk], device=dev)
            top = (q @ b.T).topk(k, dim=1).values
            out[s : s + chunk] = (1.0 - top.mean(1)).cpu().numpy()
    return out
