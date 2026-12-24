"""Fast baseline: frozen DINOv2 features + logistic regression ("linear probe").

Why a probe: it needs no fine-tuning, runs in minutes, and shows how much of the job a strong
general-purpose image model already does. The fine-tuned ConvNeXt-T must beat it to be worth
its training time.

1. ``embed``: every train / val / cal patch goes through a frozen DINOv2 ViT-B/14 (224 px
   centre crop). Feature = class token concatenated with the mean of the patch tokens
   (2 x 768 = 1,536 numbers). Saved as ``features_<split>.npz``.
2. ``fit``: standardise the features (mean/std from train), fit a multinomial logistic
   regression (PyTorch L-BFGS, GPU when available) for each C in ``probe.c_grid``, keep the
   C with the best val macro recall over the coral genera. Writes ``logits_val.npz``,
   ``logits_cal.npz`` and ``summary.json`` in the same format as the fine-tune, so
   ``reefwatch.models.calibrate`` works on it too.

The test split is never embedded.

Run:  python -m reefwatch.models.probe --config configs/probe_dinov2.yaml --set data.root=...
      (``--step fit`` refits from saved features without embedding again)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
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


class SoftmaxProbe:
    """Multinomial logistic regression fitted with full-batch L-BFGS in PyTorch (GPU if any).

    Same objective as scikit-learn's ``LogisticRegression(C=C)``: C x (sum of cross-entropy)
    + 0.5 x ||W||^2, bias not penalised. Written in PyTorch because scikit-learn's CPU solver
    needed about half an hour per C on 120,000 x 1,536 features; a T4 does it in seconds.
    Every class in ``n_classes`` gets a column, also classes with no training points.

    Computed in float64: in float32 the loss changes fall below float precision long before the
    gradient is small, so L-BFGS stops early (seen on the real features: max gradient stuck near
    5e-5, and a warm-started fit that stopped after one iteration).

    Preconditioning (``precondition=True``): DINOv2 features are strongly correlated, which makes
    the problem badly conditioned; on the real features plain L-BFGS needed 700+ iterations to
    bring the gradient to 6e-5 at the smallest C. So L-BFGS works on V with W = P V, where
    P = (X'X / n + I / (n C))^(-1/2). This is only a change of variables: the loss, the penalty
    on W and therefore the solution are exactly the same, and convergence is still judged on
    the gradient with respect to W. It just makes the problem round, so far fewer steps are
    needed (2 to 6 times fewer on synthetic correlated features, more for larger C).
    """

    def __init__(self, n_features: int, n_classes: int, device: str = "cpu",
                 progress_seconds: float = 60.0, precondition: bool = True):  # fmt: skip
        import torch

        self.device = torch.device(device)
        kw = {"device": self.device, "dtype": torch.float64, "requires_grad": True}
        self.w = torch.zeros(n_features, n_classes, **kw)
        self.b = torch.zeros(n_classes, **kw)
        self.grad_tol = 1e-6  # max |gradient| with respect to W and b that counts as converged
        self.progress_seconds = progress_seconds  # a progress line at most this often
        self.precondition = precondition
        self.converged = False
        self.n_iter = 0
        self._cache = None  # (x, x as float64 tensor, eigenvalues, eigenvectors of X'X / n)

    def set_weights(self, w: np.ndarray, b: np.ndarray) -> None:
        import torch

        with torch.no_grad():
            self.w.copy_(torch.as_tensor(w, dtype=torch.float64))
            self.b.copy_(torch.as_tensor(b, dtype=torch.float64))

    def _prepare(self, x: np.ndarray):
        """float64 copy of x on the device, and the eigen-decomposition of X'X / n (once per x)."""
        import torch

        if self._cache is None or self._cache[0] is not x:
            xt = torch.as_tensor(x, dtype=torch.float64, device=self.device)
            ev, u = (None, None)
            if self.precondition:
                ev, u = torch.linalg.eigh(xt.T @ xt / len(xt))
                ev = ev.clamp_min(0)
            self._cache = (x, xt, ev, u)
        return self._cache[1:]

    def fit(self, x: np.ndarray, y: np.ndarray, c: float, max_iter: int = 2000,
            chunk: int = 25) -> SoftmaxProbe:  # fmt: skip
        """Fit (warm-starts from the current weights, so a rising C grid converges faster).
        L-BFGS runs in chunks of ``chunk`` iterations, keeping its memory between chunks; after
        each chunk the true gradient (with respect to W) is checked."""
        import torch
        import torch.nn.functional as F

        xt, ev, u = self._prepare(x)
        yt = torch.as_tensor(y, dtype=torch.long, device=self.device)
        n = len(yt)
        mu = 1.0 / (n * c)
        if self.precondition:
            p = u @ torch.diag((ev + mu) ** -0.5) @ u.T  # P, symmetric
            p_inv = u @ torch.diag((ev + mu) ** 0.5) @ u.T
            xp = xt @ p
        else:
            p = p_inv = torch.eye(xt.shape[1], dtype=torch.float64, device=self.device)
            xp = xt
        v = (p_inv @ self.w.detach()).requires_grad_(True)
        opt = torch.optim.LBFGS([v, self.b], lr=1, max_iter=chunk, history_size=20,
                                tolerance_grad=0.0, tolerance_change=1e-15,
                                line_search_fn="strong_wolfe")  # fmt: skip

        def grad_w() -> float:
            """Max |gradient| with respect to the real parameters W and b (dL/dW = P^-1 dL/dV)."""
            return float(max((p_inv @ v.grad).abs().max(), self.b.grad.abs().max()))

        start = last = time.monotonic()
        evals = 0

        def closure():
            nonlocal evals, last
            opt.zero_grad()
            # Divided by n * C: same minimum as sklearn's objective, nicer scale.
            loss = F.cross_entropy(xp @ v + self.b, yt) + ((p @ v) ** 2).sum() / (2 * n * c)
            loss.backward()
            evals += 1
            now = time.monotonic()
            if now - last >= self.progress_seconds:  # show that a long fit is moving
                last = now
                log.info("  C=%g: %d iterations, %d evaluations, loss %.8f, max gradient %.2e "
                         "(target %.0e), %.0f min so far", c,
                         opt.state[opt._params[0]].get("n_iter", 0), evals, float(loss.detach()),
                         grad_w(), self.grad_tol, (now - start) / 60)  # fmt: skip
            return loss

        steps, prev = 0, None
        while True:
            opt.step(closure)
            steps = opt.state[opt._params[0]]["n_iter"]
            loss = float(closure().detach())
            grad = grad_w()
            if grad <= self.grad_tol or steps >= max_iter:
                break
            if prev is not None and abs(prev - loss) <= 1e-14:  # truly stuck
                break
            prev = loss
        with torch.no_grad():
            self.w.copy_(p @ v)
        self.converged = grad <= self.grad_tol
        self.n_iter = steps
        status = "converged" if self.converged else "NOT converged (raise probe.max_iter)"
        log.info("C=%g fitted in %.1f min: %d L-BFGS iterations, loss %.8f, max gradient %.2e, %s",
                 c, (time.monotonic() - start) / 60, steps, loss, grad, status)  # fmt: skip
        return self

    def logits(self, x: np.ndarray, batch: int = 65536) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                xt = torch.as_tensor(x[i : i + batch], dtype=torch.float64, device=self.device)
                out.append((xt @ self.w + self.b).float().cpu().numpy())
        return np.concatenate(out)


def _fingerprint(d: dict) -> str:
    """Hash of the saved features and labels, so a saved fit is reused only for the same data."""
    h = hashlib.sha256()
    for s in SPLITS:
        h.update(np.ascontiguousarray(d[s]["features"]).tobytes())
        h.update(np.ascontiguousarray(d[s]["labels"]).tobytes())
    return h.hexdigest()


def fit(cfg, names: list[str], out_dir: Path) -> dict:
    """Pick C on val; save val/cal logits and summary.json like a fine-tune run.

    Each finished C is saved as ``fit_C<C>.npz`` (weights, val scores). A rerun after a
    disconnect reuses the saved ones, then continues the warm-started chain from the last one,
    so the result is the same as an uninterrupted run. A saved fit counts only if the features,
    labels, C values before it and solver settings are all unchanged.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() and cfg.device != "cpu" else "cpu"
    d = {}
    for s in SPLITS:
        with np.load(out_dir / f"features_{s}.npz") as f:
            d[s] = {k: f[k] for k in ("features", "labels", "patch_id")}
    data_key = _fingerprint(d)
    scaler = StandardScaler().fit(d["train"]["features"])
    x = {s: scaler.transform(d[s]["features"]) for s in SPLITS}
    y = {s: d[s]["labels"] for s in SPLITS}
    grid = sorted(float(c) for c in cfg.probe.c_grid)  # small C first, then warm-start upwards
    sizes = ", ".join(f"{s} {x[s].shape[0]:,} x {x[s].shape[1]}" for s in SPLITS)
    log.info("features: %s; fitting %d values of C on %s in float64 (small C is fastest)",
             sizes, len(grid), device)  # fmt: skip
    probe = SoftmaxProbe(x["train"].shape[1], len(names), device,
                         float(cfg.probe.get("progress_seconds", 60)),
                         bool(cfg.probe.get("precondition", True)))  # fmt: skip
    results, weights = [], {}
    for k, c in enumerate(grid):
        solver = "lbfgs-whitened" if probe.precondition else "lbfgs"
        settings = {"data": data_key, "grid_so_far": grid[: k + 1], "classes": names,
                    "max_iter": int(cfg.probe.max_iter), "grad_tol": probe.grad_tol,
                    "solver": solver}  # fmt: skip
        key = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
        path = out_dir / f"fit_C{c:g}.npz"
        saved = None
        if path.exists():
            with np.load(path) as f:
                saved = {k: f[k] for k in f.files} if str(f["key"]) == key else None
        if saved is not None:
            probe.set_weights(saved["w"], saved["b"])
            m = json.loads(str(saved["metrics"]))
            log.info("C=%g: reusing the saved fit (%s)", c, path.name)
        else:
            log.info("C=%g: fitting (%d of %d)", c, k + 1, len(grid))
            probe.fit(x["train"], y["train"], c, cfg.probe.max_iter)
            logits = probe.logits(x["val"])
            m = macro_recalls(y["val"], logits.argmax(1), names, logits)
            m |= {"C": c, "converged": probe.converged, "iterations": probe.n_iter}
            tmp = out_dir / f"fit_C{c:g}.tmp.npz"
            np.savez(tmp, w=probe.w.detach().cpu().numpy(), b=probe.b.detach().cpu().numpy(),
                     key=key, metrics=json.dumps(m))  # fmt: skip
            tmp.replace(path)
        weights[c] = (probe.w.detach().cpu().numpy().copy(), probe.b.detach().cpu().numpy().copy())
        results.append(m)
        log.info("C=%g: %s", c, {k_: round(v, 4) if isinstance(v, float) else v
                                 for k_, v in m.items()})  # fmt: skip
    m = max(results, key=lambda r: r.get(cfg.select_metric, -1))  # first one wins a tie
    if m["C"] in (grid[0], grid[-1]):
        log.warning("best C=%g is at the edge of c_grid: extend the grid and refit", m["C"])
    probe.set_weights(*weights[m["C"]])
    for s in ("val", "cal"):
        np.savez_compressed(out_dir / f"logits_{s}.npz", logits=probe.logits(x[s]), labels=y[s],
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
